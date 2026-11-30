import argparse
import gc
import glob
import json
import os
import math
import random
import numpy as np
from functools import partial
import time
from cluster_profile import cluster

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import wandb
from tqdm import tqdm
from accelerate import Accelerator

# Assuming train.py is in src/models/, so data_loaders and models are siblings
from data_loaders import AlchemyDataset, collate_fn
import re
from models import create_transformer_model, create_classifier_model, create_decoder_classifier_model, create_linear_model


class FloatDict(float):
    def __new__(cls, val, *args, **kwargs):
        return super().__new__(cls, val)
    
    def __init__(self, val, metrics_dict=None):
        super().__init__()
        self._dict = metrics_dict or {}
        
    def keys(self):
        return self._dict.keys()
        
    def values(self):
        return self._dict.values()
        
    def items(self):
        return self._dict.items()
        
    def __getitem__(self, key):
        return self._dict[key]
        
    def get(self, key, default=None):
        return self._dict.get(key, default)
        
    def __contains__(self, key):
        return key in self._dict


def log_continual_metrics_csv(csv_path, run_id, task_idx, hop_length, global_epoch, epoch_within_task, P_A, P_B_given_A, P_C_given_AB, cycle_idx=1):
    import csv
    file_exists = os.path.exists(csv_path)
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['run_id', 'cycle_idx', 'task_idx', 'hop_length', 'global_epoch', 'epoch_within_task', 'P_A', 'P_B_given_A', 'P_C_given_AB'])
        writer.writerow([
            run_id,
            cycle_idx,
            task_idx if task_idx is not None else "",
            hop_length if hop_length is not None else "",
            global_epoch,
            epoch_within_task,
            f"{P_A:.6f}" if isinstance(P_A, (int, float)) else P_A,
            f"{P_B_given_A:.6f}" if isinstance(P_B_given_A, (int, float)) else P_B_given_A,
            f"{P_C_given_AB:.6f}" if isinstance(P_C_given_AB, (int, float)) else P_C_given_AB
        ])



def _normalize_freeze_layers(freeze_layers: str | None) -> str:
    if freeze_layers is None:
        return ""
    return ",".join([x.strip() for x in str(freeze_layers).split(",") if x.strip()])


def _chunk_mode(args) -> str | None:
    """Which chunked-resume mode is active.
    'frozen': original behaviour (resume from a baseline checkpoint with frozen layers).
    'fresh':  normal run split into chunks, state kept in --chunk_state_dir.
    None:     chunking off."""
    if not getattr(args, "enable_chunked_resume", False):
        return None
    if args.resume_from_checkpoint and _normalize_freeze_layers(args.freeze_layers):
        return "frozen"
    if getattr(args, "chunk_state_dir", None) and not args.resume_from_checkpoint:
        return "fresh"
    return None


def _rng_state_path(chunk_state_dir: str, rank: int, epoch: int) -> str:
    return os.path.join(chunk_state_dir, f"chunk_rng_rank{rank}_epoch_{epoch}.pt")


def _save_rng_state(chunk_state_dir: str, rank: int, epoch: int, train_generator, keep_last_n: int) -> None:
    """Save this process's RNG states (python, numpy, torch, cuda, train dataloader generator) so a resumed chunk
    continues with the same data order and dropout masks as an uninterrupted run. Called on every rank."""
    os.makedirs(chunk_state_dir, exist_ok=True)
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "train_generator": train_generator.get_state() if train_generator is not None else None,
    }
    path = _rng_state_path(chunk_state_dir, rank, epoch)
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)
    # Keep the same number of RNG files as chunk checkpoints (this rank's files only).
    own = []
    for p in glob.glob(os.path.join(chunk_state_dir, f"chunk_rng_rank{rank}_epoch_*.pt")):
        m = re.search(r"_epoch_(\d+)\.pt$", p)
        if m:
            own.append((int(m.group(1)), p))
    for _, p in sorted(own)[:-max(1, keep_last_n)]:
        try:
            os.remove(p)
        except OSError as e:
            print(f"WARNING: Failed to remove old RNG state {p}: {e}")


def _load_rng_state(chunk_state_dir: str, rank: int, epoch: int, train_generator) -> bool:
    path = _rng_state_path(chunk_state_dir, rank, epoch)
    if not os.path.exists(path):
        print(f"WARNING: RNG state not found ({path}); resumed run will NOT be bit-identical to an uninterrupted run.")
        return False
    state = torch.load(path, map_location="cpu", weights_only=False)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])
    if state["train_generator"] is not None and train_generator is not None:
        train_generator.set_state(state["train_generator"])
    print(f"Restored RNG states (rank {rank}) from {path}")
    return True


def _build_resume_subdir_name(resume_checkpoint_epoch: str | int, freeze_layers: str | None) -> str:
    freeze_layers_str = (_normalize_freeze_layers(freeze_layers) or "none")
    freeze_layers_str = freeze_layers_str.replace("/", "_").replace("\\", "_")
    return f"resume_from_epoch_{resume_checkpoint_epoch}__freeze_{freeze_layers_str}"


def _extract_epoch_from_chunk_checkpoint(path: str) -> int | None:
    m = re.search(r"chunk_checkpoint_epoch_(\d+)\.pt$", os.path.basename(path))
    if not m:
        return None
    return int(m.group(1))


def _find_latest_chunk_checkpoint(chunk_state_dir: str) -> tuple[str | None, int | None]:
    candidates = glob.glob(os.path.join(chunk_state_dir, "chunk_checkpoint_epoch_*.pt"))
    if not candidates:
        return None, None

    parsed = []
    for p in candidates:
        ep = _extract_epoch_from_chunk_checkpoint(p)
        if ep is not None:
            parsed.append((ep, p))

    if not parsed:
        return None, None

    latest_epoch, latest_path = max(parsed, key=lambda x: x[0])
    return latest_path, latest_epoch


def _prune_old_chunk_checkpoints(chunk_state_dir: str, keep_last_n: int) -> None:
    if keep_last_n <= 0:
        return

    candidates = glob.glob(os.path.join(chunk_state_dir, "chunk_checkpoint_epoch_*.pt"))
    parsed = []
    for p in candidates:
        ep = _extract_epoch_from_chunk_checkpoint(p)
        if ep is not None:
            parsed.append((ep, p))

    if len(parsed) <= keep_last_n:
        return

    parsed.sort(key=lambda x: x[0])
    to_delete = parsed[:-keep_last_n]
    for _, path in to_delete:
        try:
            os.remove(path)
        except OSError as e:
            print(f"WARNING: Failed to remove old chunk checkpoint {path}: {e}")


def _write_run_state(
    chunk_state_dir: str,
    resume_checkpoint_epoch: str,
    freeze_layers: str | None,
    val_acc_ge_threshold_streak: int = 0,
    auto_stop_val_acc_threshold: float = 0.99,
    auto_stop_val_acc_patience: int = 10,
) -> None:
    os.makedirs(chunk_state_dir, exist_ok=True)
    state_path = os.path.join(chunk_state_dir, "run_state.json")
    payload = {
        "original_resume_checkpoint_epoch": str(resume_checkpoint_epoch),
        "freeze_layers": _normalize_freeze_layers(freeze_layers),
        "val_acc_ge_threshold_streak": int(val_acc_ge_threshold_streak),
        "auto_stop_val_acc_threshold": float(auto_stop_val_acc_threshold),
        "auto_stop_val_acc_patience": int(auto_stop_val_acc_patience),
    }
    with open(state_path, "w") as f:
        json.dump(payload, f, indent=2)


def _read_run_state(chunk_state_dir: str) -> dict | None:
    state_path = os.path.join(chunk_state_dir, "run_state.json")
    if not os.path.exists(state_path):
        return None
    try:
        with open(state_path, "r") as f:
            return json.load(f)
    except Exception as e:
        print(f"WARNING: Could not parse run state file {state_path}: {e}")
        return None


def _write_autochain_stop_marker(
    chunk_state_dir: str,
    reason: str,
    epoch: int,
    val_acc: float,
    threshold: float,
    patience: int,
) -> None:
    os.makedirs(chunk_state_dir, exist_ok=True)
    marker_path = os.path.join(chunk_state_dir, "autochain_stop.json")
    payload = {
        "reason": reason,
        "epoch": int(epoch),
        "val_accuracy": float(val_acc),
        "threshold": float(threshold),
        "patience": int(patience),
    }
    with open(marker_path, "w") as f:
        json.dump(payload, f, indent=2)


def _prefer_aip_output_root(path: str) -> str:
    """Normalize output paths to the preferred aip-afyshe project root."""
    return path.replace('/home/rsaha/projects/def-afyshe-ab/rsaha/', '/home/rsaha/projects/aip-afyshe/rsaha/')

def set_seed(seed_value):
    print("Setting seed:", seed_value)
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
        
    # Add these for full determinism
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    os.environ['PYTHONHASHSEED'] = str(seed_value)
        

def worker_init_fn(worker_id):
    """Initialize each DataLoader worker with a different but deterministic seed"""
    worker_seed = 42 + worker_id
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)

def build_parser():
    parser = argparse.ArgumentParser(description="Train Alchemy Transformer Model")
    parser.add_argument("--multi_label_reduction", type=str, default="mean", choices=["mean", "sum", 'none'],
                        help="Reduction method for multi-label classification: 'mean' or 'sum'. Default is 'mean'.")
    parser.add_argument("--task_type", type=str, default="classification", choices=["seq2seq", "classification", "classification_multi_label", "seq2seq_stone_state"],
                        help="Type of task: 'seq2seq' for feature-wise prediction, 'classification' for whole state prediction, or 'classification_multi_label' for multi-label feature prediction.")
    parser.add_argument("--train_data_path", type=str, default="src/data/held_out_exps_generated_data/compositional_chemistry_samples_167424_80_unique_stones_train_shop_1_qhop_1_single_held_out_color_1_edges_exp.json",
                        help="Path to the training JSON data file.")
    parser.add_argument("--val_data_path", type=str, default="src/data/held_out_exps_generated_data/compositional_chemistry_samples_167424_80_unique_stones_val_shop_1_qhop_1_single_held_out_color_1_edges_exp.json",
                        help="Path to the validation JSON data file (optional).")
    parser.add_argument("--val_split", type=float, default=None,
                        help="Validation split ratio (e.g., 0.1 for 10%%). If provided, validation set will be created from training data instead of loading separate file. Default is None.")
    parser.add_argument("--val_split_seed", type=int, default=42,
                        help="Seed for reproducible train/val splits.")
    parser.add_argument("--data_split_seed", type=int, default=0,
                        help="Seed value that gets appended to the data path to load the approapriate training / validation.")
    parser.add_argument("--reference_order_json", type=str, required=False, default=None,
                        help="Path to a JSON file containing the exact sequence of episode IDs to enforce matching order.")

    parser.add_argument("--model_size", type=str, default="xsmall", choices=["tiny", "xsmall", "xsmall_modified", "xsmall_wide", "xsmall_deep", "small", "medium", "large"],
                        help="Size of the transformer model.")
    parser.add_argument("--model_architecture", type=str, default="encoder", choices=["encoder", "decoder", "linear"],
                        help="Model architecture: 'encoder' for encoder-only classifier, 'decoder' for decoder-only classifier.")
    parser.add_argument("--max_seq_len", type=int, default=2048, # Max length for support + query + separators
                        help="Maximum sequence length for the model.")
    parser.add_argument("--epochs", type=int, default=60,
                        help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=256,
                        help="Batch size for training and validation.")

    parser.add_argument("--learning_rate", type=float, default=1e-4,
                        help="Initial learning rate for AdamW optimizer.")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="Weight decay for the optimizer.")
    parser.add_argument("--optimizer", type=str, 
                        default='adamw', choices=['adam', 'adamw', 'rmsprop', 'adagrad'],
                        help="Optimizer to use: 'adam', 'adamw', 'rmsprop', or 'adafactor'. Default is 'adamw'.")

    parser.add_argument("--seed", type=int, default=1,
                        help="Random seed for reproducibility.")
    parser.add_argument("--save_dir", type=str, default="src/saved_models/",
                        help="Directory to save model checkpoints.")
    parser.add_argument(
        "--continual",
        type=str,
        default="False",
        choices=["True", "False"],
        help="Enables continual learning mode."
    )
    parser.add_argument(
        "--task_sequence",
        type=int,
        nargs="+",
        default=[2, 3, 4, 5],
        help="The ordered list of hop lengths to train on sequentially."
    )
    parser.add_argument(
        "--epochs_per_task",
        type=int,
        default=None,
        help="If set, overrides --epochs and applies this budget per task in the sequence."
    )
    parser.add_argument(
        "--reset_optimizer",
        type=str,
        default="True",
        choices=["True", "False"],
        help="Whether to reset the optimizer state at each task boundary."
    )
    parser.add_argument(
        "--continual_mode",
        type=str,
        choices=["composition", "decomposition", "reward_structure", "potion_pairing"],
        default="composition",
        help="Which experiment type to use in continual mode."
    )
    parser.add_argument(
        "--save_continual_run_id",
        type=str,
        default=None,
        help="Optional string ID for naming continual run output directories."
    )
    parser.add_argument(
        "--log_continual_csv",
        type=str,
        default="True",
        choices=["True", "False"],
        help="Whether to log continual metrics to a flat CSV file."
    )
    parser.add_argument(
        "--num_cycles",
        type=int,
        default=1,
        help="Number of cycles to repeat the task sequence in continual mode."
    )
    parser.add_argument("--filter_query_from_support", type=str, choices=["True", "False"],
                        help="Filter out query examples from support sets to prevent data leakage when support_steps=query_steps=1. Default=True", default=True)
    parser.add_argument("--wandb_project", type=str, default="alchemy-meta-learning",
                        help="Weights & Biases project name.")
    parser.add_argument("--use_scheduler", type=str, default="True", choices=["True", "False"],
                        help="Use learning rate scheduler. Default is True.")

    parser.add_argument("--scheduler_type", type=str, default="cosine", 
                        choices=["cosine", "exponential", "cosine_restarts", "none", 'reduce_on_plateau', 'sequential_lr', 'step_lr', 'multi_step_lr'],
                        help="Type of learning rate scheduler: 'cosine', 'exponential', or 'none'.")
    parser.add_argument("--reduce_factor", type=float, default=0.1,
                        help="Factor by which to reduce learning rate for ReduceLROnPlateau scheduler.")
    parser.add_argument("--step_size", type=str, default=240,
                        help="Step size (in epochs) for StepLR scheduler.")
    parser.add_argument("--reduce_patience", type=int, default=5,
                        help="Number of epochs with no improvement after which learning rate will be reduced for ReduceLROnPlateau scheduler.")
    parser.add_argument("--gamma", type=float, default=0.99,
                        help="Multiplicative factor for ExponentialLR scheduler.")
    parser.add_argument("--scheduler_call_location", type=str, default="after_epoch", choices=["after_epoch", "after_batch"],
                        help="Where to call the scheduler: 'after_epoch' for per-epoch scheduling, 'after_batch' for per-batch.")
    parser.add_argument("--t0", type=int, default=20,
                        help="Number of epochs for the first restart in CosineAnnealingWarmRestarts scheduler.")
    parser.add_argument("--eta_min", type=float, default=1e-5,
                        help="Minimum learning rate for CosineAnnealingLR scheduler.")
    
    parser.add_argument("--wandb_entity", type=str, default=None, # Replace with your W&B entity
                        help="Weights & Biases entity name.")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                        help="Weights & Biases run name (optional). Defaults to a generated name.")
    parser.add_argument("--log_interval", type=int, default=50,
                        help="Log training batch metrics every N batches.")
    parser.add_argument("--num_workers", type=int, default=15,
                        help="Number of workers for data preprocessing parallelization.")
    parser.add_argument("--wandb_mode", type=str, default="offline", choices=["online", "offline"],
                        help="Weights & Biases mode: 'online' for live logging, 'offline' for local logging.")
    parser.add_argument("--use_autoregressive_training", type=str, default="False", choices=["True", "False"],
                        help="Use autoregressive generation during training instead of teacher forcing. This makes training consistent with validation but may be slower. Default is False.")
    parser.add_argument("--store_predictions", type=str, default="True", choices=["True", "False"],
                        help="Store predictions during training and validation. Default is True.")
    
    # Add new preprocessing arguments
    parser.add_argument("--preprocessed_dir", type=str, default="src/data/preprocessed_separate_held_out_exps",
                        help="Directory to look for/store preprocessed data files.")
    parser.add_argument("--use_preprocessed", type=str, default="True", choices=["True", "False"],
                        help="Whether to use preprocessed data if available. Default is True.")
    
    parser.add_argument("--input_format", type=str, default='features', choices=["stone_states", "features"],
                        help="Input format: 'stone_states' for complete states as tokens, 'features' for individual features as tokens. Default inferred from task_type.")
    parser.add_argument("--output_format", type=str, default='stone_states', choices=["stone_states", "features"],
                        help="Output format: 'stone_states' for classification targets, 'features' for multi-hot vectors. Default inferred from task_type.")
    
    parser.add_argument("--save_checkpoints", type=str, default="False", choices=["True", "False"],
                        help="Whether to save model checkpoints during training. Default is True.")
    parser.add_argument("--predictions_dir_name", type=str, default="predictions",
                        help="Subfolder under save_dir where predictions will be stored. Default is 'predictions'.")
    parser.add_argument("--predictions_fallback_subdir", type=str, default="",
                        help="If set and the predictions folder already holds epoch files from an earlier run, "
                             "write predictions to <predictions_dir_name>/<this subdir>/ instead of overwriting. "
                             "Stops with an error if that subfolder is also occupied. Ignored for resumed runs. "
                             "Default '' keeps the old behaviour.")
    parser.add_argument("--is_held_out_color_exp", type=str, default="False", choices=["True", "False"],
                        help="Whether the dataset is a held-out color experiment. Default is True.")
    parser.add_argument("--prediction_type", type=str, default="default", choices=["default", "feature", "autoregressive"],
                        help="Type of prediction: 'default' for standard full stone state classification, 'feature' for feature-wise classification, 'autoregressive' for autoregressive generation.")

    parser.add_argument('--padding_side', type=str, default='right', choices=['left', 'right'],
                        help="Padding side for sequences: 'left' or 'right'. Default is 'right' for both encoder and decoder.")
    
    
    parser.add_argument("--override_num_classes", type=int, default=108,
                        help="Override the number of classes for classification tasks. If None, will use dataset's class count.")
    
    parser.add_argument("--pooling_strategy", type=str, default="global", choices=["global", "query_only", "last_token"],
                        help="Pooling strategy for encoder-only models: 'global' for global average pooling, 'query_only' for pooling only over query tokens. Default is 'global'.")

    parser.add_argument("--use_truncation", type=str, default="False", choices=["True", "False"],
                        help="Whether to truncate sequences longer than max_seq_len. Default is True.")
    
    parser.add_argument("--fp16", type=str, default="False", choices=["True", "False"])

    # Add resume arguments
    parser.add_argument("--resume_from_checkpoint", type=str, default='False',
                        help="Path to checkpoint file to resume training from.")
    parser.add_argument("--resume_checkpoint_epoch", type=str, default=None)
    parser.add_argument("--resume_checkpoint_path", type=str, default=None)
    parser.add_argument("--enable_chunked_resume", type=str, default="False", choices=["True", "False"],
                        help="If True, for frozen resume runs, auto-continue from latest chunk checkpoint in the same run root.")
    parser.add_argument("--chunk_epochs", type=int, default=200,
                        help="Max number of epochs to execute per chunked run invocation.")
    parser.add_argument("--chunk_checkpoint_every", type=int, default=5,
                        help="Save chunk checkpoint every N epochs.")
    parser.add_argument("--chunk_keep_last_n", type=int, default=5,
                        help="Number of recent chunk checkpoints to keep.")
    parser.add_argument("--chunk_state_dir", type=str, default=None,
                        help="Chunked resume for normal (non-frozen) runs: folder for this run's chunk checkpoints, "
                             "RNG states, wandb run id and predictions folder. Requires --enable_chunked_resume True "
                             "and --resume_from_checkpoint False. Must be unique per run.")
    parser.add_argument("--auto_stop_val_acc_threshold", type=float, default=0.975,
                        help="Stop auto-chaining when validation accuracy stays >= this threshold for a patience window.")
    parser.add_argument("--auto_stop_val_acc_patience", type=int, default=10,
                        help="Patience window (epochs) for --auto_stop_val_acc_threshold before stopping auto-chaining.")
    parser.add_argument("--enable_auto_stop", type=str, default="False", choices=["True", "False"],
                        help="Enable convergence-based early stopping / auto-chaining termination.")
    
    parser.add_argument("--freeze_layers", type=str, default=None,
                        help="Comma-separated list of layer names to freeze (e.g., 'transformer_layer_0,transformer_layer_1').")
    


    parser.add_argument("--resume_wandb_run_id", type=str, default=None,
                        help="wandb run ID to resume. If provided, will continue the same wandb run.")
    parser.add_argument("--allow_data_path_mismatch", type=str, default="False", choices=["True", "False"],
                        help="Allow resuming even if data paths don't match checkpoint.")

    parser.add_argument("--use_flash_attention", type=str, default="True", choices=["True", "False"], 
                        help="Whether to use flash attention in transformer layers (if supported). Default is False.")
    
    parser.add_argument("--custom_checkpoint_dir", type=str, default=None)
    parser.add_argument("--include_nonlinearity", type=str, default="True", choices=["True", "False"], 
                        help="Whether to include non-linearity in transformer feed-forward layers. Default is True.")
    
    parser.add_argument("--flatten_linear_model_input", type=str, default="False", choices=["True", "False"],
                        help="Whether to flatten the input for linear models. Default is False.")

    parser.add_argument('--store_in_scratch', type=str, default='False', choices=['True', 'False'],
                        help="Whether to store model checkpoints and logs in /scratch/ directory. Default is False.")

    parser.add_argument(
        "--multi_gpu_validation",
        type=str,
        default="False",
        choices=["True", "False"],
        help="If True, shard validation across GPUs (prepare val_dataloader) and reduce metrics across ranks."
    )
    
    parser.add_argument("--use_pre_norm", type=str, default="False", choices=["True", "False"],
                        help="Whether to use pre-layer normalization in transformer layers. Default is False (i.e., post-norm).")
    return parser

def parse_args():
    parser = build_parser()
    return parser.parse_args()

def calculate_accuracy_seq2seq(predictions, targets, pad_token_id, eos_token_id=None):
    """
    Calculates accuracy for seq2seq task, ignoring both padding and EOS tokens.
    """
    predicted_tokens = predictions.argmax(dim=-1)
    
    # Create mask for tokens we want to evaluate
    if eos_token_id is not None:
        # Ignore both padding and EOS tokens
        valid_token_mask = (targets != pad_token_id) & (targets != eos_token_id)
    else:
        # Only ignore padding tokens
        valid_token_mask = (targets != pad_token_id)
    
    token_correct = (predicted_tokens == targets)
    
    # For each sequence, check if all valid tokens are correct
    correct_sequences = (token_correct | ~valid_token_mask).all(dim=1)
    
    num_correct_sequences = correct_sequences.sum().item()
    num_sequences_in_batch = targets.size(0)
    
    accuracy = num_correct_sequences / num_sequences_in_batch if num_sequences_in_batch > 0 else 0.0
    # Need to check the generated accuracy as well.
    # The function now returns sequence-level accuracy, count of correct sequences, and total sequences in batch.
    return accuracy, num_correct_sequences, num_sequences_in_batch

def calculate_accuracy_multilabel(predictions, targets, threshold=0.5):
    """
    Calculates accuracy for multi-label classification.
    predictions: (batch_size, num_features) - model logits (before sigmoid)
    targets: (batch_size, num_features) - multi-hot encoded ground truth
    threshold: threshold for converting probabilities to binary predictions
    """
    # Apply sigmoid and threshold to get binary predictions
    preds_binary = (torch.sigmoid(predictions) > threshold).float()
    
    # Exact match accuracy: (number of samples where all labels are correct) / batch_size
    correct_samples = (preds_binary == targets).all(dim=1).sum().item()
    total_samples = targets.size(0)
    
    exact_match_accuracy = correct_samples / total_samples if total_samples > 0 else 0.0
    
    return exact_match_accuracy, correct_samples, total_samples


def calculate_accuracy_classification(predictions, targets):
    """
    Calculates accuracy for classification task.
    predictions: (batch_size, num_classes) - model logits
    targets: (batch_size) - ground truth class ids
    """
    predicted_classes = predictions.argmax(dim=-1) # (batch_size)
    correct_predictions = (predicted_classes == targets).sum().item()
    num_samples = targets.size(0)
    accuracy = correct_predictions / num_samples if num_samples > 0 else 0.0
    return accuracy, correct_predictions, num_samples

def calculate_accuracy_generated_seq2seq(generated_ids, targets, pad_token_id):
    """
    Calculates accuracy for seq2seq task by comparing generated sequences with targets.
    
    Args:
        generated_ids: Generated token sequences, shape (batch_size, generated_seq_len)
        targets: Target token sequences, shape (batch_size, target_seq_len)
        pad_token_id: Token ID for padding, to be ignored in comparison
        
    Returns:
        accuracy: Sequence-level accuracy (fraction of exactly matching sequences)
        correct: Number of correctly generated sequences
        considered: Total number of sequences in batch
    """
    batch_size = targets.size(0)
    
    # Find the maximum length between generated and target sequences
    max_gen_len = generated_ids.size(1)
    max_tgt_len = targets.size(1)
    max_len = max(max_gen_len, max_tgt_len)
    
    # Pad both sequences to the same length
    if max_gen_len < max_len:
        # Pad generated sequences
        padding = torch.full((batch_size, max_len - max_gen_len), pad_token_id, 
                           dtype=generated_ids.dtype, device=generated_ids.device)
        generated_ids_padded = torch.cat([generated_ids, padding], dim=1)
    else:
        generated_ids_padded = generated_ids
    
    if max_tgt_len < max_len:
        # Pad target sequences
        padding = torch.full((batch_size, max_len - max_tgt_len), pad_token_id, 
                           dtype=targets.dtype, device=targets.device)
        targets_padded = torch.cat([targets, padding], dim=1)
    else:
        targets_padded = targets
    
    # Create mask for non-padding tokens in targets
    non_padding_mask = (targets_padded != pad_token_id)
    
    # Compare tokens element-wise
    token_matches = (generated_ids_padded == targets_padded)
    
    # For sequence to be correct, all non-padding positions must match
    # (token_matches | ~non_padding_mask) will be True for:
    # 1. Positions where tokens match, OR
    # 2. Positions where target is padding (we don't care about these)
    correct_sequences = (token_matches | ~non_padding_mask).all(dim=1)
    
    num_correct = correct_sequences.sum().item()
    accuracy = num_correct / batch_size if batch_size > 0 else 0.0
    
    return accuracy, num_correct, batch_size

def _apply_freeze_layers_in_place(model, freeze_layers: str):
    """
    Freeze selected layers by setting requires_grad=False in-place.
    Expects layer names like: 'transformer_layer_0,transformer_layer_1,classification_layer'
    """
    if not freeze_layers:
        return

    layers_to_freeze = [x.strip() for x in freeze_layers.split(",") if x.strip()]
    if not layers_to_freeze:
        return

    # model here is the *raw* (unwrapped) model (before accelerator.prepare)
    unwrapped_model = model
    if hasattr(unwrapped_model, "module"):
        unwrapped_model = unwrapped_model.module

    print(f"Manual Freezing Enabled for: {layers_to_freeze}")

    found_any = False

    # Encoder-style naming in your current code path
    if hasattr(unwrapped_model, "transformer_encoder"):
        for layer_name in layers_to_freeze:
            found = False
            if layer_name.startswith("transformer_layer_"):
                try:
                    idx = int(layer_name.split("_")[-1])
                    target_layer = unwrapped_model.transformer_encoder.layers[idx]
                    for p in target_layer.parameters():
                        p.requires_grad = False
                    print(f"Froze {layer_name} (Encoder Layer {idx})")
                    found = True
                except (IndexError, ValueError) as e:
                    print(f"ERROR: Could not parse or find {layer_name}: {e}")

            elif layer_name == "classification_layer":
                try:
                    for p in unwrapped_model.classification_head.parameters():
                        p.requires_grad = False
                    print("Froze classification_layer")
                    found = True
                except AttributeError as e:
                    print(f"ERROR: Could not find classification_layer: {e}")
            elif layer_name == 'embedding_layer':
                try:
                    for p in unwrapped_model.src_tok_emb.parameters():
                        p.requires_grad = False
                    print("Froze embedding_layer")
                    found = True
                except AttributeError as e:
                    print(f"ERROR: Could not find embedding_layer: {e}")


            if not found:
                print(f"WARNING: Layer {layer_name} not found in model structure.")
            found_any = found_any or found

    else:
        print("WARNING: Model architecture does not match expected structure for freezing.")

    # Convenience summary
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Freezing complete. Trainable params: {trainable:,} / {total:,}")

def _get_checkpoint_lr(checkpoint: dict) -> float | None:
    opt_state = checkpoint.get("optimizer_state_dict")
    if not opt_state:
        return None
    try:
        return float(opt_state["param_groups"][0]["lr"])
    except Exception:
        return None

def load_checkpoint(
    checkpoint_path,
    model,
    optimizer,
    scheduler,
    accelerator,
    checkpoint_epoch,
    model_size,
    *,
    load_optimizer_state: bool = True,
    load_scheduler_state: bool = True,
    restore_lr_if_skipping_optimizer: bool = True,
):
    """Load checkpoint and return starting epoch and best validation loss."""
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    unwrapped_model = accelerator.unwrap_model(model)
    unwrapped_model.load_state_dict(checkpoint["model_state_dict"])

    ckpt_lr = _get_checkpoint_lr(checkpoint)

    if load_optimizer_state:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    else:
        print("Skipping optimizer state load (branch training / freezing changes trainable params).")
        if restore_lr_if_skipping_optimizer and ckpt_lr is not None:
            for pg in optimizer.param_groups:
                pg["lr"] = ckpt_lr
            print(f"Restored optimizer LR from checkpoint: {ckpt_lr:.6e}")

    if scheduler is not None and "scheduler_state_dict" in checkpoint and load_scheduler_state:
        try:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            print("Loaded scheduler state from checkpoint")
        except Exception as e:
            print(f"WARNING: Failed to load scheduler state_dict ({type(e).__name__}: {e})")
            if ckpt_lr is not None:
                for pg in optimizer.param_groups:
                    pg["lr"] = ckpt_lr
                print(f"Fallback: set optimizer LR from checkpoint: {ckpt_lr:.6e}")

    start_epoch = checkpoint["epoch"] + 1
    best_val_loss = checkpoint.get("best_val_loss", checkpoint.get("loss", float("inf")))

    print(f"Resumed from epoch {checkpoint['epoch']}, starting epoch {start_epoch}")
    print(f"Previous best validation loss: {best_val_loss}")

    return start_epoch, best_val_loss, checkpoint.get("args", None)

def train_epoch(model, dataloader, optimizer, criterion, scheduler, accelerator, epoch_num, pad_token_id, args, is_new_task=False):
    model.train()
    total_loss = 0
    total_correct_preds = 0
    total_considered_items = 0 # Can be tokens (seq2seq) or samples (classification)
    start_time = time.time()

    pbar = tqdm(dataloader, disable=not accelerator.is_local_main_process)
    iters = len(dataloader)
    for batch_idx, batch in enumerate(pbar):
        # No need to move to device explicitly - Accelerate handles this
        encoder_input_ids = batch["encoder_input_ids"]
        
        optimizer.zero_grad(set_to_none=True)
        
        if args.task_type == "seq2seq":
            decoder_input_ids = batch["decoder_input_ids"]
            decoder_target_ids = batch["decoder_target_ids"]
            
            # Convert string arguments to boolean
            use_autoregressive = args.use_autoregressive_training == "True"
            
            if use_autoregressive:
                # Use autoregressive training (consistent with validation)
                # Get necessary token IDs
                sos_token_id = dataloader.dataset.sos_token_id if hasattr(dataloader.dataset, 'sos_token_id') else None
                eos_token_id = dataloader.dataset.eos_token_id if hasattr(dataloader.dataset, 'eos_token_id') else None
                
                # Get the unwrapped model to access the generate method
                unwrapped_model = accelerator.unwrap_model(model)
                
                # Generate sequences autoregressively
                max_target_len = decoder_target_ids.size(1) + 4
                generated_ids = unwrapped_model.generate(
                    src=encoder_input_ids,
                    start_symbol_id=sos_token_id,
                    end_symbol_id=eos_token_id,
                    max_len=max_target_len,
                    device=encoder_input_ids.device,
                    pad_token_id=pad_token_id
                )
                
                # Remove SOS token for comparison
                generated_ids = generated_ids[:, 1:]
                
                # Calculate loss based on token error rate (same as validation)
                batch_size = decoder_target_ids.size(0)
                min_len = min(generated_ids.size(1), decoder_target_ids.size(1))
                max_len = max(generated_ids.size(1), decoder_target_ids.size(1))

                # Pad both to the same length
                if generated_ids.size(1) < max_len:
                    padding = torch.full((batch_size, max_len - generated_ids.size(1)), pad_token_id, 
                                       dtype=generated_ids.dtype, device=generated_ids.device)
                    generated_padded = torch.cat([generated_ids, padding], dim=1)
                else:
                    generated_padded = generated_ids

                if decoder_target_ids.size(1) < max_len:
                    padding = torch.full((batch_size, max_len - decoder_target_ids.size(1)), pad_token_id, 
                                       dtype=decoder_target_ids.dtype, device=decoder_target_ids.device)
                    target_padded = torch.cat([decoder_target_ids, padding], dim=1)
                else:
                    target_padded = decoder_target_ids

                # Calculate token error rate
                valid_mask = (target_padded != pad_token_id)
                mismatches = (generated_padded != target_padded) & valid_mask
                total_valid_tokens = valid_mask.sum().float()

                if total_valid_tokens > 0:
                    token_error_rate = mismatches.sum().float() / total_valid_tokens
                else:
                    token_error_rate = torch.tensor(0.0, device=encoder_input_ids.device)

                # Convert to log scale for training stability
                epsilon = 1e-8
                loss = -torch.log(1.0 - token_error_rate + epsilon)
                
                # NOTE: Need to use the criterion for calculating loss so that backward pass works correctly.
                # And accelerator.backward(loss) will work correctly.
                
                # Calculate accuracy using generated sequences
                acc, correct, considered = calculate_accuracy_generated_seq2seq(generated_ids, decoder_target_ids, pad_token_id)
                
            else:
                # Use teacher forcing (original behavior)
                output_logits = model(encoder_input_ids, decoder_input_ids)
                
                # The criterion will automatically ignore pad_token_id because it was initialized with ignore_index.
                # Also, for the matrix shapes, look at Karpahty's video on implementing GPT from scratch.
                loss = criterion(output_logits.view(-1, output_logits.shape[-1]), decoder_target_ids.view(-1)) # Reshaping such that the output_logits is a 2d tensor of shape (batch_size * seq_len, vocab_size) and decoder_target_ids is a 1d tensor of shape (batch_size * seq_len).
                
                acc, correct, considered = calculate_accuracy_seq2seq(output_logits, decoder_target_ids, pad_token_id, eos_token_id=None)
            
        elif args.task_type == "classification":
            target_class_ids = batch["target_class_id"]
               
            # This is a design decision and is generally how it is done in the literature.
            src_padding_mask = (encoder_input_ids == pad_token_id) 
            
            # For decoder only model, the model will only take the last token to predict the class.
            output_logits = model(encoder_input_ids, src_padding_mask=src_padding_mask) # (batch_size, num_classes)
            
            # For decoder-only architecture, we need to use the encoder_input_ids as input
            # and treat the target_class_ids as the output.
            # The model is designed to handle both cases - encoder and decoder.
            # For both encoder and decoder, the loss is calculated on the prediction.
            # This is unlike how generally we would train a decoder-only model to do next token prediction (which is shifting the logits by 1).
            loss = criterion(output_logits, target_class_ids) # CrossEntropyLoss expects (N, C) and (N)
            acc, correct, considered = calculate_accuracy_classification(output_logits, target_class_ids)
            
            
            
        elif args.task_type == "classification_multi_label":
            
            if args.prediction_type == "autoregressive":
                # TODO: Needs testing.
                # We need to concatenate the encoder input ids and decoder input ids
                # But we will only calculate the loss on the output of the query example.
                # There will be some masking that's going to happen.
                decoder_input_ids = batch["decoder_input_ids"]
                encoder_input_ids = torch.cat([encoder_input_ids, decoder_input_ids], dim=1) 
            else:
                target_feature_vector = batch["target_feature_vector"] # (batch_size, num_output_features)
                src_padding_mask = (encoder_input_ids == pad_token_id)
            
            output_logits = model(encoder_input_ids, src_padding_mask=src_padding_mask) # (batch_size, num_output_features)
            
            
            # 1. Define the feature gorups.
            feature_groups = [(0, 3), (3, 6), (6, 9), (9, 13)]
            
            
            # 2. Initialize CrossEntropyLoss with ignore_index for group level multi-class classification.
            loss_criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id) # Default reduction is 'mean'.
            
            total_loss = 0.0
            num_losses = 0
            
            all_groups_correct = torch.ones(target_feature_vector.size(0), dtype=torch.bool, device=target_feature_vector.device)  # Start with all samples considered correct, and then set 0 where they are not correct.

            for start_idx, end_idx in feature_groups:
                logits_group = output_logits[:, start_idx:end_idx]  # Get logits for the current group
                target_group_one_hot = target_feature_vector[:, start_idx:end_idx]  # Get corresponding target features for that group.
                
                # Convert one-hot to class indices
                target_group_indices = target_group_one_hot.argmax(dim=-1) 
                
                # Calculate loss for this group
                group_loss = loss_criterion(logits_group, target_group_indices)
                
                total_loss += group_loss
                num_losses += 1
               
                # --- Accuracy Calculation ---
                # Get predicted class index for this group
                predicted_indices_group = logits_group.argmax(dim=-1)
                # Check which samples are correct for this group
                correct_in_group = (predicted_indices_group == target_group_indices)
                # Update the overall correctness. A sample is only correct if it has been
                # correct for all previous groups AND is correct for the current one.
                all_groups_correct &= correct_in_group
            
            
                
            # Average the loss across all groups
            loss = total_loss # / num_losses
                
            # acc, correct, considered = calculate_accuracy_multilabel(output_logits, target_feature_vector)
            
            # Calculate accuracy based on the overall correctness across all groups
            correct = all_groups_correct.sum().item()
            considered = target_feature_vector.size(0)
            acc = correct / considered if considered > 0 else 0.0
            
           
            
        elif args.task_type == "seq2seq_stone_state":
            decoder_input_ids = batch["decoder_input_ids"]
            decoder_target_ids = batch["decoder_target_ids"]
            
            output_logits = model(encoder_input_ids, decoder_input_ids)
            
            # The criterion will automatically ignore pad_token_id because it was initialized with ignore_index.
            loss = criterion(output_logits.view(-1, output_logits.shape[-1]), decoder_target_ids.view(-1))
            
            acc, correct, considered = calculate_accuracy_seq2seq(output_logits, decoder_target_ids, pad_token_id, eos_token_id=None)
        else:
            raise ValueError(f"Unknown task_type: {args.task_type}")

        accelerator.backward(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


        if scheduler and args.scheduler_call_location == 'after_batch':
            # But for later versions of python, it might be possible to call scheduler.step() after the 
            # epoch and still have no cycles. NOTE: If you use a different pytorch version, please verify this behavior
            # as it may not hold.
            if args.scheduler_type == 'cosine':
                scheduler.step() # For python 2.4.x (which is the one being used here) this is where you call the scheduler. 
            elif args.scheduler_type == 'cosine_restarts':
                scheduler.step(epoch_num + batch_idx / iters) # For python 2.4.x (which is the one being used here) this is where you call the scheduler.

        total_loss += loss.item()
        total_correct_preds += correct
        total_considered_items += considered

        if batch_idx % args.log_interval == 0 and accelerator.is_local_main_process:
            current_lr = scheduler.get_last_lr()[0] if scheduler else optimizer.param_groups[0]['lr']
            elapsed_time = time.time() - start_time
            # Update tqdm description instead of printing
            pbar.set_description(f"Epoch {epoch_num+1} | Batch {batch_idx}/{len(dataloader)} | Loss: {loss.item():.4f} | Train Acc: {acc:.4f} | LR: {current_lr:.2e} | Time: {elapsed_time:.2f}s")
            prefix = "continual/" if getattr(args, "continual", False) else "baseline/"
            log_dict = {
                f"{prefix}train_batch_loss": loss.item(),
                f"{prefix}train_batch_accuracy": acc,
                f"{prefix}learning_rate": current_lr,
                f"{prefix}epoch": epoch_num,
                f"{prefix}batch_idx": batch_idx
            }
            if getattr(args, "continual", False):
                log_dict[f"{prefix}task_transition"] = 1.0 if (is_new_task and epoch_num == 0 and batch_idx == 0) else 0.0
            wandb.log(log_dict)
            start_time = time.time()
        
    
    # if scheduler and args.scheduler_call_location == 'after_epoch':
    #     scheduler.step()
    # Call scheduler after each epoch for ExponentialLR
    # if scheduler and args.scheduler_type == "exponential":
    #     scheduler.step()

    avg_epoch_loss = total_loss / len(dataloader)
    avg_epoch_accuracy = total_correct_preds / total_considered_items if total_considered_items > 0 else 0.0
    return avg_epoch_loss, avg_epoch_accuracy


def pad_and_cat_tensors(tensors, pad_value=0):
    """
    Concatenates a list of tensors along dim=0. If the tensors are 2D (e.g. sequence data)
    and have different sequence lengths (dim 1), pads them to the maximum sequence length on the RIGHT first.
    """
    if not tensors:
        return torch.tensor([])
        
    # Check if tensors have a sequence dimension (are 2D)
    if tensors[0].dim() > 1:
        max_len = max(t.size(1) for t in tensors)
        padded_tensors = []
        for t in tensors:
            if t.size(1) < max_len:
                # F.pad expects padding as (padding_left, padding_right) for 2D tensors
                # Right padding means padding_left = 0, padding_right = max_len - t.size(1)
                padding = (0, max_len - t.size(1))
                padded_tensors.append(torch.nn.functional.pad(t, padding, value=pad_value))
            else:
                padded_tensors.append(t)
        return torch.cat(padded_tensors, dim=0)
    else:
        # 1D tensors (e.g., classification labels) can be directly concatenated
        return torch.cat(tensors, dim=0)


def validate_epoch(model, dataloader, criterion, accelerator, epoch_num, pad_token_id, args, ablation_type=None, task_idx=None, hop_length=None):
    if dataloader is None:
        return None, None, None if args.task_type == "seq2seq" else None

    model.eval()
    total_loss = 0
    total_correct_preds = 0
    total_considered_items = 0
    all_accs = [] if args.task_type == "seq2seq" else None
    
    # Cache these lookups outside the loop
    dataset = dataloader.dataset
    sos_token_id = dataset.sos_token_id if hasattr(dataset, 'sos_token_id') else None
    eos_token_id = dataset.eos_token_id if hasattr(dataset, 'eos_token_id') else None
    
    # Only initialize prediction storage if needed
    store_predictions = args.store_predictions or (args.task_type == "classification" and getattr(dataset, "stone_state_to_id", None) is not None)
    all_predictions = [] if store_predictions else None
    all_targets = [] if store_predictions else None
    all_encoder_inputs = [] if store_predictions else None
    
    if args.task_type in ["seq2seq", "seq2seq_stone_state"]:
        assert sos_token_id is not None, "SOS token ID must be defined for seq2seq tasks."
        assert eos_token_id is not None, "EOS token ID must be defined for seq2seq tasks."
    
    unwrapped_model = accelerator.unwrap_model(model)
    
    # Pre-define feature groups for multi-label (avoid recreating each batch)
    feature_groups = [(0, 3), (3, 6), (6, 9), (9, 13)] if args.task_type == "classification_multi_label" else None
    
    with torch.no_grad():
        pbar = tqdm(dataloader, disable=not accelerator.is_local_main_process)
        for _, batch in enumerate(pbar):

            # Move batch to device manually since dataloader is not prepared with accelerator
            batch = {k: v.to(accelerator.device) if torch.is_tensor(v) else v for k, v in batch.items()}
            encoder_input_ids = batch["encoder_input_ids"]
            
            if args.task_type == "seq2seq":
                decoder_target_ids = batch["decoder_target_ids"].to(accelerator.device)
                
                # Use autoregressive generation
                max_target_len = decoder_target_ids.size(1) + 4
                generated_ids = unwrapped_model.generate(
                    src=encoder_input_ids,
                    start_symbol_id=sos_token_id,
                    end_symbol_id=eos_token_id,
                    max_len=max_target_len,
                    device=accelerator.device,
                    pad_token_id=pad_token_id
                )
                
                # Remove the SOS token from the generated sequences
                generated_ids = generated_ids[:, 1:]
                
                # Store predictions immediately to CPU if needed
                if store_predictions:
                    all_predictions.append(generated_ids.cpu())
                    all_targets.append(decoder_target_ids.cpu())
                    all_encoder_inputs.append(encoder_input_ids.cpu())
                
                # Calculate loss and accuracy
                batch_size = decoder_target_ids.size(0)
                gen_len, tgt_len = generated_ids.size(1), decoder_target_ids.size(1)
                max_len = max(gen_len, tgt_len)
                
                # Pad sequences efficiently using F.pad
                if gen_len < max_len:
                    generated_padded = torch.nn.functional.pad(
                        generated_ids, (0, max_len - gen_len), value=pad_token_id
                    )
                else:
                    generated_padded = generated_ids
                
                if tgt_len < max_len:
                    target_padded = torch.nn.functional.pad(
                        decoder_target_ids, (0, max_len - tgt_len), value=pad_token_id
                    )
                else:
                    target_padded = decoder_target_ids
                
                # Calculate error rate on all non-padding tokens
                valid_mask = (target_padded != pad_token_id)
                mismatches = (generated_padded != target_padded) & valid_mask
                total_valid_tokens = valid_mask.sum().float()
                
                if total_valid_tokens > 0:
                    token_error_rate = mismatches.sum().float() / total_valid_tokens
                else:
                    token_error_rate = torch.tensor(0.0, device=accelerator.device)
                
                loss = -torch.log(1.0 - token_error_rate + 1e-8)
                acc, correct, considered = calculate_accuracy_generated_seq2seq(
                    generated_ids, decoder_target_ids, pad_token_id
                )
                if all_accs is not None:
                    all_accs.append(acc)
                
                # Clean up intermediate tensors
                # del generated_padded, target_padded, valid_mask, mismatches
                
            elif args.task_type == "classification":
                target_class_ids = batch["target_class_id"]
                src_padding_mask = (encoder_input_ids == pad_token_id)
                # print("Ablation type in validation:", ablation_type)
                
                output_logits = unwrapped_model(encoder_input_ids, src_padding_mask=src_padding_mask, ablation_type=ablation_type)
                loss = criterion(output_logits, target_class_ids)
                acc, correct, considered = calculate_accuracy_classification(output_logits, target_class_ids)
                
                # Store predictions immediately to CPU if needed
                if store_predictions:
                    all_predictions.append(output_logits.argmax(dim=-1).cpu())
                    all_targets.append(target_class_ids.cpu())
                    all_encoder_inputs.append(encoder_input_ids.cpu())
                
                # Clean up
                # del output_logits, src_padding_mask
                
            elif args.task_type == "classification_multi_label":
                target_feature_vector = batch["target_feature_vector"].to(accelerator.device)
                src_padding_mask = (encoder_input_ids == pad_token_id)
                output_logits = model(encoder_input_ids, src_padding_mask=src_padding_mask)
                
                output_logits = unwrapped_model(encoder_input_ids, src_padding_mask=src_padding_mask)
                
                # Use pre-defined loss criterion
                loss_criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)
                
                total_group_loss = 0.0
                all_groups_correct = torch.ones(
                    target_feature_vector.size(0), dtype=torch.bool, device=accelerator.device
                )
                
                for start_idx, end_idx in feature_groups:
                    logits_group = output_logits[:, start_idx:end_idx]
                    target_group_indices = target_feature_vector[:, start_idx:end_idx].argmax(dim=-1)
                    
                    total_group_loss += loss_criterion(logits_group, target_group_indices)
                    all_groups_correct &= (logits_group.argmax(dim=-1) == target_group_indices)
                
                loss = total_group_loss / len(feature_groups)
                correct = all_groups_correct.sum().item()
                considered = target_feature_vector.size(0)
                acc = correct / considered if considered > 0 else 0.0
                
                # Store predictions immediately to CPU if needed
                if store_predictions:
                    predicted_multi_hot = torch.zeros_like(target_feature_vector)
                    for start_idx, end_idx in feature_groups:
                        predicted_indices = output_logits[:, start_idx:end_idx].argmax(dim=-1)
                        predicted_multi_hot.scatter_(1, (start_idx + predicted_indices).unsqueeze(1), 1)
                    all_predictions.append(predicted_multi_hot.cpu())
                    all_targets.append(target_feature_vector.cpu())
                    all_encoder_inputs.append(encoder_input_ids.cpu())
                
                # Clean up
                # del output_logits, src_padding_mask, all_groups_correct
                
            elif args.task_type == "seq2seq_stone_state":
                decoder_input_ids = batch["decoder_input_ids"].to(accelerator.device, non_blocking=True)
                decoder_target_ids = batch["decoder_target_ids"].to(accelerator.device, non_blocking=True)
                
                output_logits = unwrapped_model(encoder_input_ids, decoder_input_ids)
                loss = criterion(
                    output_logits.view(-1, output_logits.shape[-1]),
                    decoder_target_ids.view(-1)
                )
                acc, correct, considered = calculate_accuracy_seq2seq(
                    output_logits, decoder_target_ids, pad_token_id, eos_token_id=None
                )
                
                # Store predictions immediately to CPU if needed
                if store_predictions:
                    all_predictions.append(output_logits.argmax(dim=-1).cpu())
                    all_targets.append(decoder_target_ids.cpu())
                    all_encoder_inputs.append(encoder_input_ids.cpu())
                
                # Clean up
                # del output_logits
                
            else:
                raise ValueError(f"Unknown task_type: {args.task_type}")
            
            total_loss += loss.item()
            total_correct_preds += correct
            total_considered_items += considered
            
            # Clean up batch tensors
            # del encoder_input_ids, loss
    
    avg_epoch_loss = total_loss / len(dataloader)
    avg_epoch_accuracy = total_correct_preds / total_considered_items if total_considered_items > 0 else 0.0
    
    val_metrics = {
        "accuracy": avg_epoch_accuracy,
    }

    if args.task_type == "classification" and getattr(dataset, "stone_state_to_id", None) is not None:
        try:
            # Gather all predictions, targets, and inputs across ranks if sharded
            if getattr(args, "multi_gpu_validation", False) and accelerator.num_processes > 1:
                all_predictions_tensor = pad_and_cat_tensors(all_predictions, pad_value=pad_token_id).to(accelerator.device)
                all_targets_tensor = pad_and_cat_tensors(all_targets, pad_value=pad_token_id).to(accelerator.device)
                all_encoder_inputs_tensor = pad_and_cat_tensors(all_encoder_inputs, pad_value=pad_token_id).to(accelerator.device)
                
                gathered_predictions = accelerator.gather(all_predictions_tensor).cpu().numpy()
                gathered_targets = accelerator.gather(all_targets_tensor).cpu().numpy()
                gathered_encoder_inputs = accelerator.gather(all_encoder_inputs_tensor).cpu().numpy()
            else:
                gathered_predictions = pad_and_cat_tensors(all_predictions, pad_value=pad_token_id).cpu().numpy()
                gathered_targets = pad_and_cat_tensors(all_targets, pad_value=pad_token_id).cpu().numpy()
                gathered_encoder_inputs = pad_and_cat_tensors(all_encoder_inputs, pad_value=pad_token_id).cpu().numpy()
                
            dataset_len = len(dataset)
            predictions_array = gathered_predictions[:dataset_len]
            targets_array = gathered_targets[:dataset_len]
            encoder_inputs_array = gathered_encoder_inputs[:dataset_len]
            
            # Now compute stage metrics on the main process (or all processes if sharded)
            if accelerator.is_local_main_process or not getattr(args, "multi_gpu_validation", False):
                # 1. Setup constants and vocabulary lookups
                input_vocab = dataset.input_word2idx
                feature_to_id_vocab = {v: k for k, v in input_vocab.items()}
                
                # Determine experiment type
                exp_typ = args.continual_mode if getattr(args, "continual", False) else getattr(args, "way", "composition")
                
                input_format = getattr(args, "input_format", "features")
                stone_token_count = 4 if input_format == "features" else 1
                item_sep_id = dataset.item_sep_token_id
                
                # 2. Build support_to_query_mappings dynamically
                support_to_query_mappings = {}
                support_to_query_stone_mappings = {}
                support_to_all_targets = {}
                
                for i, sample in enumerate(dataset.data):
                    enc_inps = sample['encoder_input_ids']
                    tgt_cls_id = sample['target_class_id']
                    
                    # Dynamically find where query begins (after the last item_sep_token_id)
                    # Convert to list if it is a numpy array or torch tensor
                    enc_inps_list = enc_inps.tolist() if hasattr(enc_inps, "tolist") else list(enc_inps)
                    try:
                        # Find index of last item_sep_id in sequence
                        last_sep_idx = len(enc_inps_list) - 1 - enc_inps_list[::-1].index(item_sep_id)
                        query = enc_inps_list[last_sep_idx + 1:]
                        support = enc_inps_list[:last_sep_idx]
                    except ValueError:
                        # No separator found (empty support set)
                        query = enc_inps_list
                        support = []
                    
                    # Dynamic hop calculation for this sample
                    hop_to_use = 1 if exp_typ == "decomposition" else (len(query) - stone_token_count)
                    
                    support_key = tuple(support)
                    if support_key not in support_to_query_mappings:
                        support_to_query_mappings[support_key] = {}
                        
                    if support_key not in support_to_all_targets:
                        support_to_all_targets[support_key] = set()
                    support_to_all_targets[support_key].add(tgt_cls_id)
                    
                    query_potion = query[-1]
                    if exp_typ == 'composition':
                        query_potion_str = ' | '.join([feature_to_id_vocab[token_id] for token_id in query[-hop_to_use:]])
                        query_potion_key = query_potion_str
                        
                        query_stone_key = tuple(query[:-hop_to_use])
                        if support_key not in support_to_query_stone_mappings:
                            support_to_query_stone_mappings[support_key] = {}
                        if query_stone_key not in support_to_query_stone_mappings[support_key]:
                            support_to_query_stone_mappings[support_key][query_stone_key] = set()
                        support_to_query_stone_mappings[support_key][query_stone_key].add(tgt_cls_id)
                    else:
                        query_potion_key = feature_to_id_vocab[query_potion]
                        
                    if query_potion_key not in support_to_query_mappings[support_key]:
                        support_to_query_mappings[support_key][query_potion_key] = [tgt_cls_id]
                    else:
                        support_to_query_mappings[support_key][query_potion_key].append(tgt_cls_id)
                
                # 3. Analyze each sample prediction
                predicted_in_context_count = 0
                correct_half_chemistry_count = 0
                within_class_correct = 0
                total = 0
                
                for i in range(len(predictions_array)):
                    sample = dataset.data[i]
                    enc_inps = sample['encoder_input_ids']
                    tgt_cls_id = sample['target_class_id']
                    predicted_class_id = predictions_array[i]
                    
                    enc_inps_list = enc_inps.tolist() if hasattr(enc_inps, "tolist") else list(enc_inps)
                    try:
                        last_sep_idx = len(enc_inps_list) - 1 - enc_inps_list[::-1].index(item_sep_id)
                        query = enc_inps_list[last_sep_idx + 1:]
                        support = enc_inps_list[:last_sep_idx]
                    except ValueError:
                        query = enc_inps_list
                        support = []
                        
                    hop_to_use = 1 if exp_typ == "decomposition" else (len(query) - stone_token_count)
                    support_key = tuple(support)
                    potions_for_support = list(support_to_query_mappings[support_key].keys())
                    
                    query_potion = query[-1]
                    if exp_typ == 'composition':
                        query_potion_str = ' | '.join([feature_to_id_vocab[token_id] for token_id in query[-hop_to_use:]])
                        query_potion_key = query_potion_str
                    else:
                        query_potion_key = feature_to_id_vocab[query_potion]
                        
                    if exp_typ == 'composition':
                        query_stone_key = tuple(query[:-hop_to_use])
                        correct_half_chemistry = list(support_to_query_stone_mappings[support_key].get(query_stone_key, {tgt_cls_id}))
                        combined_set = support_to_all_targets.get(support_key, set())
                    else:
                        correct_half_chemistry = support_to_query_mappings[support_key][query_potion_key]
                        if exp_typ == 'decomposition':
                            all_stones_in_support = set()
                            for potion in potions_for_support:
                                all_stones_in_support.update(support_to_query_mappings[support_key][potion])
                            combined_set = all_stones_in_support
                        else:
                            if len(potions_for_support) >= 2:
                                other_half_key = potions_for_support[0] if potions_for_support[1] == query_potion_key else potions_for_support[1]
                                other_half_chemistry = support_to_query_mappings[support_key][other_half_key]
                            else:
                                other_half_chemistry = []
                            combined_set = set(correct_half_chemistry + other_half_chemistry)
                        
                    if predicted_class_id in combined_set:
                        predicted_in_context_count += 1
                        
                        if predicted_class_id in correct_half_chemistry:
                            correct_half_chemistry_count += 1
                            
                            if predicted_class_id == tgt_cls_id:
                                within_class_correct += 1
                                
                    total += 1
                
                P_A = predicted_in_context_count / total if total > 0 else 0.0
                P_B_given_A = correct_half_chemistry_count / predicted_in_context_count if predicted_in_context_count > 0 else 0.0
                P_C_given_AB = within_class_correct / correct_half_chemistry_count if correct_half_chemistry_count > 0 else 0.0
                
                val_metrics["P_A"] = P_A
                val_metrics["P_B_given_A"] = P_B_given_A
                val_metrics["P_C_given_AB"] = P_C_given_AB
                
                print(f"[Online Evaluation] P[A]: {P_A:.4f} | P[B|A]: {P_B_given_A:.4f} | P[C|A∩B]: {P_C_given_AB:.4f}")
        except Exception as e:
            if accelerator.is_local_main_process:
                print(f"WARNING: Error during online stage metrics computation: {e}")
                import traceback
                traceback.print_exc()

    # Save predictions and targets if requested and on main process.
    # Done after the online stage metrics so they can be stored in the same .npz file.
    if store_predictions and (accelerator.is_local_main_process or not getattr(args, "multi_gpu_validation", False)) and args.store_predictions:
        stage_metrics = {k: val_metrics[k] for k in ("P_A", "P_B_given_A", "P_C_given_AB") if k in val_metrics}
        _save_validation_predictions(
            all_predictions, all_targets, all_encoder_inputs,
            args, epoch_num, pad_token_id, stage_metrics=stage_metrics
        )

    if store_predictions and (accelerator.is_local_main_process or not getattr(args, "multi_gpu_validation", False)):
        val_metrics["predictions"] = np.concatenate([p.numpy() for p in all_predictions], axis=0).tolist() if all_predictions else []

    if args.task_type == "seq2seq":
        return avg_epoch_loss, FloatDict(avg_epoch_accuracy, val_metrics), all_accs
    return avg_epoch_loss, FloatDict(avg_epoch_accuracy, val_metrics)

def _resolve_predictions_dir(args):
    """
    Resolve (once per run) the folder predictions are written to.

    If --predictions_fallback_subdir is set and the default predictions folder already
    holds epoch files from an earlier run, write into <predictions>/<fallback_subdir>/
    instead, so existing predictions are never overwritten. If the fallback folder is
    also occupied, stop rather than overwrite. Resumed runs keep the default folder,
    since they are expected to continue writing into it.
    """
    cached = getattr(args, "_resolved_predictions_dir", None)
    if cached is not None:
        return cached

    # Normal-run chunked resume: later chunks reuse the folder chosen by the first chunk (recorded in chunk_state).
    chunk_record = (os.path.join(args.chunk_state_dir, "predictions_dir.txt")
                    if _chunk_mode(args) == "fresh" else None)
    if chunk_record and os.path.exists(chunk_record):
        with open(chunk_record) as f:
            predictions_dir = f.read().strip()
        os.makedirs(predictions_dir, exist_ok=True)
        args._resolved_predictions_dir = predictions_dir
        print(f"Chunked resume: continuing predictions in {predictions_dir}")
        return predictions_dir

    predictions_dirname = getattr(args, "predictions_dir_name", "predictions")
    predictions_dir = os.path.join(args.save_dir, predictions_dirname)
    fallback_subdir = getattr(args, "predictions_fallback_subdir", "") or ""
    is_resume = str(getattr(args, "resume_from_checkpoint", False)).lower() == "true"

    def _has_epoch_files(d):
        return os.path.isdir(d) and bool(glob.glob(os.path.join(d, "predictions_*_epoch_*.npz")))

    if fallback_subdir and not is_resume and _has_epoch_files(predictions_dir):
        fallback_dir = os.path.join(predictions_dir, fallback_subdir)
        if _has_epoch_files(fallback_dir):
            raise RuntimeError(
                f"Refusing to overwrite predictions: both {predictions_dir} and {fallback_dir} "
                f"already contain epoch files."
            )
        print(f"Existing predictions found in {predictions_dir}; writing to {fallback_dir} instead.")
        predictions_dir = fallback_dir

    os.makedirs(predictions_dir, exist_ok=True)
    args._resolved_predictions_dir = predictions_dir
    if chunk_record:
        os.makedirs(os.path.dirname(chunk_record), exist_ok=True)
        with open(chunk_record, "w") as f:
            f.write(predictions_dir)
    if wandb.run is not None:
        wandb.config.update({"resolved_predictions_dir": predictions_dir}, allow_val_change=True)
    return predictions_dir


def _save_validation_predictions(all_predictions, all_targets, all_encoder_inputs, args, epoch_num, pad_token_id,
                                 stage_metrics=None):
    """Helper function to save predictions (and, if available, the stage metrics) to disk."""
    predictions_dir = _resolve_predictions_dir(args)
    
    epoch_str = f"epoch_{epoch_num:03d}"
    pred_filename = f"predictions_{args.task_type}_{epoch_str}.npz"
    target_filename = f"targets_{args.task_type}_{epoch_str}.npz"
    input_filename = f"inputs_{args.task_type}_{epoch_str}.npz"
    
    pred_path = os.path.join(predictions_dir, pred_filename)
    target_path = os.path.join(predictions_dir, target_filename)
    input_path = os.path.join(predictions_dir, input_filename)
    
    # Convert lists to numpy arrays
    predictions_array = pad_and_cat_tensors(all_predictions, pad_value=pad_token_id).numpy() if all_predictions else np.array([])
    targets_array = pad_and_cat_tensors(all_targets, pad_value=pad_token_id).numpy() if all_targets else np.array([])
    
    print(f"Shape of predictions array: {predictions_array.shape}")
    print(f"Shape of targets array: {targets_array.shape}")
    
    # Save using numpy compressed format. Stage metrics (P_A, P_B_given_A, P_C_given_AB) are
    # stored as extra scalar keys; readers that only load ['predictions'] are unaffected.
    np.savez_compressed(pred_path, predictions=predictions_array,
                        **{k: np.float64(v) for k, v in (stage_metrics or {}).items()})
    if epoch_str == "epoch_001":
        np.savez_compressed(target_path, targets=targets_array)
        print(f"Saved predictions to: {pred_path}")
    
    if all_encoder_inputs:
        if epoch_str == "epoch_001":
            # print(f"Shape of inputs array: {all_encoder_inputs[0].shape}")
            inputs_array = pad_and_cat_tensors(all_encoder_inputs, pad_value=pad_token_id).numpy()
            np.savez_compressed(input_path, inputs=inputs_array)
            print(f"Saved inputs to: {input_path}")
    
    print(f"Saved predictions to: {pred_path}")
    print(f"Saved targets to: {target_path}")

def validate_resume_compatibility(checkpoint_args, current_args, allow_mismatch=False):
    """Validate that resumed training is compatible with current arguments."""
    if not checkpoint_args:
        print("No checkpoint args found, skipping validation")
        return
    
    # Critical parameters that must match
    critical_params = ['task_type', 'model_size', 'model_architecture']
    # Data parameters that should ideally match
    data_params = ['train_data_path', 'val_data_path', 'data_split_seed']
    
    errors = []
    warnings = []
    
    # Check critical parameters
    for param in critical_params:
        if hasattr(checkpoint_args, param) and hasattr(current_args, param):
            checkpoint_val = getattr(checkpoint_args, param)
            current_val = getattr(current_args, param)
            if checkpoint_val != current_val:
                errors.append(f"{param}: checkpoint={checkpoint_val}, current={current_val}")
    data_split_seed = checkpoint_args.data_split_seed if hasattr(checkpoint_args, 'data_split_seed') else None
    # Check data parameters
    for param in data_params:
        if hasattr(checkpoint_args, param) and hasattr(current_args, param):
            # Add the data_split_seed from the checkpoint to the current args to ensure consistency.
            # From the following example path, only get the string after 'dm_aclhemy'=/home/rsaha/projects/def-afyshe-ab/rsaha/dm_alchemy/src/data/shuffled_held_out_exps_generated_data_enhanced/compositional_chemistry_samples_167424_80_unique_stones_train_shop_1_qhop_1_single_held_out_color_4_edges_exp_seed_0.json

            checkpoint_val = getattr(checkpoint_args, param)
            current_val = getattr(current_args, param)
            if param != 'data_split_seed':
                suffix_path = getattr(checkpoint_args, param).split('dm_alchemy/')[-1] if 'dm_alchemy/' in getattr(checkpoint_args, param) else getattr(checkpoint_args, param) 
                # Add the data_split_seed to the current args just before the .json.
                checkpoint_val = suffix_path 
                if data_split_seed is not None and current_val.endswith('.json'):
                    if 'seed_' in current_val:
                        continue
                    else:
                        current_val = current_val.replace('.json', f'_seed_{data_split_seed}.json')

            if checkpoint_val != current_val:
                warnings.append(f"{param}: checkpoint={checkpoint_val}, current={current_val}")

    # import pdb; pdb.set_trace()
    if errors:
        raise ValueError(f"Critical parameter mismatch - cannot resume: {errors}")
    
    if warnings:
        print(f"WARNING: Parameter differences detected: {warnings}")
        if not allow_mismatch:
            print("Use --allow_data_path_mismatch to override this warning and continue")
            raise ValueError("Data path mismatch detected. Use --allow_data_path_mismatch to continue anyway.")
        else:
            print("Continuing with different data paths as requested")

def validate_scheduler_resume_compatibility(checkpoint_args, args):
    if checkpoint_args is None:
        return
    fields = ["scheduler_type", "scheduler_call_location", "eta_min"]
    mismatches = []
    for f in fields:
        if hasattr(checkpoint_args, f) and hasattr(args, f):
            if str(getattr(checkpoint_args, f)) != str(getattr(args, f)):
                mismatches.append((f, getattr(checkpoint_args, f), getattr(args, f)))
    if mismatches:
        raise ValueError(f"Scheduler mismatch on resume: {mismatches}. Refusing to resume.")

def main():
    args = parse_args()
    print("Hello, World!")

    args.store_in_scratch = str(args.store_in_scratch).lower() == "true"
    args.allow_data_path_mismatch = str(args.allow_data_path_mismatch).lower() == "true"
    args.resume_from_checkpoint = str(args.resume_from_checkpoint).lower() == "true"
    args.multi_gpu_validation = str(args.multi_gpu_validation).lower() == "true"
    args.enable_chunked_resume = str(args.enable_chunked_resume).lower() == "true"
    args.continual = str(getattr(args, "continual", "False")).lower() == "true"
    args.reset_optimizer = str(getattr(args, "reset_optimizer", "True")).lower() == "true"
    args.log_continual_csv = str(getattr(args, "log_continual_csv", "True")).lower() == "true"

    start_epoch = 0
    best_val_loss = float('inf')
    resume_checkpoint_path = None
    resume_base_checkpoint_dir = None
    checkpoint_args = None
    chunk_state_dir = None
    frozen_run_root = None
    resuming_from_chunk_checkpoint = False
    loaded_val_acc_streak = 0

    if args.resume_from_checkpoint:
        if args.resume_checkpoint_path is None or args.resume_checkpoint_epoch is None:
            raise ValueError(
                "resume_from_checkpoint=True but resume_checkpoint_path or resume_checkpoint_epoch is None. "
                "Provide both --resume_checkpoint_path and --resume_checkpoint_epoch."
            )

        # Build FULL checkpoint filename once (no double-appending later)
        resume_checkpoint_path = os.path.join(
            args.resume_checkpoint_path,
            f"best_model_epoch_{args.resume_checkpoint_epoch}_classification_{args.model_size}.pt"
        )

        if cluster == 'cc':
            scratch_path = '/home/rsaha/scratch/'
            resume_checkpoint_path = resume_checkpoint_path.replace('/home/rsaha/projects/aip-afyshe/rsaha/', scratch_path)

        # Pin the original resume base directory once. Do not derive this later
        # from chunk checkpoints under .../chunk_state/, or paths will recurse.
        resume_base_checkpoint_dir = os.path.dirname(resume_checkpoint_path)

        # Extract the hyperparameters from the resume_checkpoint_path to correctly update the wandb args. For example, extract the lr, model_size, eta_min, seed, weight_decay etc.
        # Here's an example of a path: '/home/rsaha/projects/aip-afyshe/rsaha/dm_alchemy/src/saved_models/held_out_color_exp/held_out_edges_4/complete_graph/scheduler_cosine/wd_0.01_lr_0.0001/eta_min_9.5e-05/xsmall/decoder/classification/input_features/output_stone_states/shop_1_qhop_1/seed_0/'
        args.use_pre_norm = str(args.use_pre_norm) == 'True'  # Convert to boolean
        args.weight_decay = float(re.search(r'wd_([0-9.eE+-]+)', resume_checkpoint_path).group(1))
        args.learning_rate = float(re.search(r'lr_([0-9.eE+-]+)', resume_checkpoint_path).group(1))
        args.eta_min = float(re.search(r'eta_min_([0-9.eE+-]+)', resume_checkpoint_path).group(1))
        args.model_size = re.search(r'/(tiny|small|medium|large|xsmall|base|large_v2)/', resume_checkpoint_path).group(1)
        try:
            args.seed = int(re.search(r'init_seed_(\d+)', resume_checkpoint_path).group(1))
        except:
            args.seed = 42
        args.data_split_seed = int(re.search(r'seed_(\d+)', resume_checkpoint_path).group(1))
        print("Extracted args from resume checkpoint path:")
        print(f"weight_decay: {args.weight_decay}")
        print(f"learning_rate: {args.learning_rate}")
        print(f"eta_min: {args.eta_min}")
        print(f"model_size: {args.model_size}")
        print(f"data_split_seed: {args.data_split_seed}")
        print(f"init_seed: {args.seed}")

        args.flatten_linear_model_input = str(args.flatten_linear_model_input) == 'True'  # Convert to boolean
        print("Flatten linear model input: ", args.flatten_linear_model_input)

        # Optional chunked continuation for frozen-layer resumes.
        if args.enable_chunked_resume and _normalize_freeze_layers(args.freeze_layers):
            runtime_base_checkpoint_dir = resume_base_checkpoint_dir
            resume_subdir_name = _build_resume_subdir_name(args.resume_checkpoint_epoch, args.freeze_layers)
            frozen_run_root = os.path.join(runtime_base_checkpoint_dir, resume_subdir_name)
            chunk_state_dir = os.path.join(frozen_run_root, "chunk_state")

            run_state = _read_run_state(chunk_state_dir)
            if run_state is not None:
                state_freeze = _normalize_freeze_layers(run_state.get("freeze_layers"))
                req_freeze = _normalize_freeze_layers(args.freeze_layers)
                state_epoch = str(run_state.get("original_resume_checkpoint_epoch", ""))
                req_epoch = str(args.resume_checkpoint_epoch)
                if state_freeze != req_freeze:
                    raise ValueError(
                        f"Chunk run_state freeze_layers mismatch: state={state_freeze}, requested={req_freeze}"
                    )
                if state_epoch and state_epoch != req_epoch:
                    raise ValueError(
                        f"Chunk run_state resume epoch mismatch: state={state_epoch}, requested={req_epoch}"
                    )
                try:
                    loaded_val_acc_streak = int(run_state.get("val_acc_ge_threshold_streak", 0))
                except Exception:
                    loaded_val_acc_streak = 0

            latest_chunk_ckpt, latest_chunk_epoch = _find_latest_chunk_checkpoint(chunk_state_dir)
            if latest_chunk_ckpt is not None:
                resume_checkpoint_path = latest_chunk_ckpt
                resuming_from_chunk_checkpoint = True
                print(
                    f"Chunked resume enabled: using latest chunk checkpoint "
                    f"(epoch {latest_chunk_epoch}) at {resume_checkpoint_path}"
                )
            else:
                legacy_pred_files = glob.glob(os.path.join(frozen_run_root, "predictions", "predictions_*.npz"))
                if legacy_pred_files:
                    print(
                        "WARNING: Found predictions in frozen run root but no chunk checkpoint. "
                        "Falling back to original resume checkpoint; overlapping prediction epochs may be recomputed/overwritten."
                    )
        else:
            if args.enable_chunked_resume and not _normalize_freeze_layers(args.freeze_layers):
                print("WARNING: enable_chunked_resume=True but freeze_layers is empty; disabling chunk continuation behavior.")



        if not os.path.exists(resume_checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {resume_checkpoint_path}")

        print(f"Loading checkpoint for resume (for validation): {resume_checkpoint_path}")
        checkpoint = torch.load(resume_checkpoint_path, map_location='cpu', weights_only=False)
        checkpoint_args = checkpoint.get('args', None)

        validate_resume_compatibility(
            checkpoint_args,
            args,
            allow_mismatch=args.allow_data_path_mismatch
        )

        # For chunk continuation, freeze layers must match exactly across chunks.
        if resuming_from_chunk_checkpoint:
            checkpoint_freeze = _normalize_freeze_layers(getattr(checkpoint_args, "freeze_layers", None))
            requested_freeze = _normalize_freeze_layers(args.freeze_layers)
            if checkpoint_freeze != requested_freeze:
                raise ValueError(
                    f"Chunk checkpoint freeze_layers mismatch: checkpoint={checkpoint_freeze}, requested={requested_freeze}"
                )

        print(f"Resuming training from epoch {checkpoint['epoch'] + 1}")

    # Chunked resume for normal (non-frozen) runs: continue from the latest chunk checkpoint in --chunk_state_dir.
    # Outputs (predictions, wandb run) stay in the original run's locations; nothing goes through the
    # resume_from_epoch_X__freeze_* subfolder logic, which is only for frozen-layer branches.
    latest_chunk_epoch_fresh = None
    if _chunk_mode(args) == "fresh":
        chunk_state_dir = args.chunk_state_dir
        if os.path.exists(os.path.join(chunk_state_dir, "autochain_stop.json")):
            print(f"Run already stopped on convergence ({chunk_state_dir}/autochain_stop.json); nothing to do.")
            raise SystemExit(0)
        latest_chunk_ckpt, latest_chunk_epoch_fresh = _find_latest_chunk_checkpoint(chunk_state_dir)
        if latest_chunk_ckpt is not None:
            resume_checkpoint_path = latest_chunk_ckpt
            resuming_from_chunk_checkpoint = True
            print(f"Chunked resume (normal run): continuing from {latest_chunk_ckpt} (epoch {latest_chunk_epoch_fresh})")
            # Carry the auto-stop streak across chunk boundaries (saved in run_state.json with each checkpoint).
            run_state = _read_run_state(chunk_state_dir)
            if run_state is not None:
                loaded_val_acc_streak = int(run_state.get("val_acc_ge_threshold_streak", 0) or 0)
                print(f"Restored auto-stop streak: {loaded_val_acc_streak}")
        else:
            print(f"Chunked resume (normal run): no checkpoint in {chunk_state_dir}; starting from epoch 0")

    args.is_held_out_color_exp = str(args.is_held_out_color_exp) == 'True' or str(args.is_held_out_color_exp) == 'true'  # Convert to boolean 
    if args.is_held_out_color_exp:  
        print("Running held-out color experiment.")
        edges_value = args.train_data_path.split('_edges_exp.json')[0].split('_')[-1]
        print("Held out edges value for held-out color experiment: ", edges_value)
        args.num_held_out_edges = int(edges_value)
        
    args.save_checkpoints = str(args.save_checkpoints) == 'True'  # Convert to boolean
    if args.save_checkpoints:
        print("Saving checkpoints during training.")
    
    base_path = None
    if cluster == 'cirrus':
        # Cirrus-specific paths
        base_path = '/home/rsaha/projects/dm_alchemy/'
    elif cluster == 'cc':
        # Profile is cc.
        base_path = '/home/rsaha/projects/def-afyshe-ab/rsaha/projects/dm_alchemy/'
        args.store_in_scratch = True
    elif cluster == 'rorqual':
        base_path = '/home/rsaha/links/projects/def-afyshe-ab/rsaha/projects/dm_alchemy/'
    elif cluster == 'vulcan':
        base_path = '/home/rsaha/projects/def-afyshe-ab/rsaha/dm_alchemy/'
    elif cluster == 'killarney':
        base_path = '/home/rsaha/projects/aip-afyshe/rsaha/dm_alchemy/'

    
    print("Base path: ", base_path)
    print("Profile cluster: ", cluster)

    if args.val_data_path is None or args.val_data_path == 'None':
        # Create a validation data path by replacing 'train' with 'val' in the train_data_path
        args.val_data_path = args.train_data_path.replace('train', 'val')
        print("No validation data path provided. Using: ", args.val_data_path)

    else:
        print("Validation data path provided: ", args.val_data_path)

    # First, add the 'data_split_seed' to the train_data_path and val_data_path
    args.train_data_path = f"{args.train_data_path.split('.json')[0]}_seed_{args.data_split_seed}.json"
    args.val_data_path = f"{args.val_data_path.split('.json')[0]}_seed_{args.data_split_seed}.json"
        
    # Update data paths to be relative to the base path
    args.train_data_path = os.path.join(base_path, args.train_data_path)
    args.val_data_path = os.path.join(base_path, args.val_data_path)
    args.save_dir = os.path.join(base_path, args.save_dir)
    prefix_folder = "continual" if args.continual else "baseline"
    if "src/saved_models/" in args.save_dir:
        args.save_dir = args.save_dir.replace("src/saved_models/", f"src/saved_models/{prefix_folder}/")
    else:
        args.save_dir = os.path.join(args.save_dir, prefix_folder)
    if args.is_held_out_color_exp:
        args.save_dir = args.save_dir + args.preprocessed_dir.split('/')[-1] +"_new"
    print("Updated train data path: ", args.train_data_path)
    print("Updated validation data path: ", args.val_data_path if args.val_data_path else "None")


    if args.resume_from_checkpoint:
        # Validate compatibility
        validate_resume_compatibility(
            checkpoint_args, 
            args, 
            allow_mismatch=args.allow_data_path_mismatch
        )
        validate_scheduler_resume_compatibility(checkpoint_args, args)
    
    # Extract the 'shop' and 'qhop' length from the args.train_data_path.
    # the train_data_path is expected to be in the format:
    # src/data/generated_data/decompositional_chemistry_samples_167424_80_unique_stones_train_shop_2_qhop_1.json'
    match = re.search(r'shop_(\d+)_qhop_(\d+(?:_\d+)*)', args.train_data_path)
    if match:
        args.shop_length = int(match.group(1))
        qhop_str = match.group(2)
        if '_' in qhop_str:
            # Combined dataset (e.g., 2_3_4_5)
            hops = [int(h) for h in qhop_str.split('_')]
            args.qhop_length = max(hops)
            args.way = 'composition'
        else:
            args.qhop_length = int(qhop_str)
            if args.shop_length < args.qhop_length:
                args.way = 'composition'
            elif args.shop_length > args.qhop_length:
                args.way = 'decomposition'
            else:
                args.way = 'equal'
        

    
    # Initialize Accelerator
    args.fp16 = str(args.fp16) == 'True'  # Convert to boolean
    if args.fp16:
        # Use mixed precision training if specified
        accelerator = Accelerator(mixed_precision='fp16')
        print("Using mixed precision training (fp16).")
    else:
        accelerator = Accelerator()
        print("Using full precision training (fp32).")
    # Set seed for reproducibility
    set_seed(args.seed)
    print("Seed: ", args.seed)
    
    # Scale learning rate linearly with number of processes (GPUs) (https://huggingface.co/docs/accelerate/concept_guides/performance#learning-rates).
    # NOTE: This is at the discretion of the user and is not a requirement.
    

    # Initialize wandb only on main process
    args.use_pre_norm = str(args.use_pre_norm) == 'True'  # Convert to boolean
    if accelerator.is_local_main_process:
        wandb_config = vars(args).copy()
        wandb_config["slurm_job_id"] = os.environ.get("SLURM_JOB_ID", "")
        wandb_config["slurm_job_name"] = os.environ.get("SLURM_JOB_NAME", "")
        wandb_kwargs = {
            "project": args.wandb_project,
            "entity": args.wandb_entity,
            "config": wandb_config,
            "mode": args.wandb_mode,
            "dir": "/home/rsaha/scratch/wandb_runs"
        }
        
        if args.resume_wandb_run_id:
            # Resume specific wandb run
            wandb_kwargs["id"] = args.resume_wandb_run_id
            wandb_kwargs["resume"] = "must"
            wandb_kwargs["name"] = None  # Don't override name when resuming
            print(f"Resuming wandb run: {args.resume_wandb_run_id}")
        elif args.enable_chunked_resume and chunk_state_dir is not None:
            run_id_file = os.path.join(chunk_state_dir, "wandb_run_id.txt")
            if os.path.exists(run_id_file):
                with open(run_id_file, "r") as f:
                    recovered_run_id = f.read().strip()
                if recovered_run_id:
                    wandb_kwargs["id"] = recovered_run_id
                    wandb_kwargs["resume"] = "must"
                    wandb_kwargs["name"] = None
                    print(f"Auto-resuming chunked wandb run from file: {recovered_run_id}")
                else:
                    wandb_kwargs["name"] = args.wandb_run_name if args.wandb_run_name else f"{args.task_type}_{args.model_size}_{time.strftime('%Y%m%d-%H%M%S')}"
            else:
                wandb_kwargs["name"] = args.wandb_run_name if args.wandb_run_name else f"{args.task_type}_{args.model_size}_{time.strftime('%Y%m%d-%H%M%S')}"
        else:
            # New wandb run
            wandb_kwargs["name"] = args.wandb_run_name if args.wandb_run_name else f"{args.task_type}_{args.model_size}_{time.strftime('%Y%m%d-%H%M%S')}"
        
        wandb.init(**wandb_kwargs)

        # Persist run id for chunked auto-continuation. Missing file should never fail training.
        if args.enable_chunked_resume and chunk_state_dir is not None:
            try:
                os.makedirs(chunk_state_dir, exist_ok=True)
                run_id_file = os.path.join(chunk_state_dir, "wandb_run_id.txt")
                if wandb.run is not None and wandb.run.id is not None:
                    with open(run_id_file, "w") as f:
                        f.write(str(wandb.run.id).strip())
            except Exception as e:
                print(f"WARNING: Could not persist wandb_run_id.txt in {chunk_state_dir}: {e}")

    print(f"Using device: {accelerator.device}")
    print(f"Selected task type: {args.task_type}")
    print(f"Number of processes: {accelerator.num_processes}")

    # --- Dataset and DataLoader ---
    print(f"Loading training data from: {args.train_data_path}")
    
    # Create dataset with optional validation split
    print(f"Filter query from support initial: {args.filter_query_from_support}")
    # Correctly convert string "True" or "False" or boolean True to boolean
    args.filter_query_from_support = str(args.filter_query_from_support) == 'True'
    args.store_predictions = str(args.store_predictions) == 'True'
    args.use_preprocessed = str(args.use_preprocessed) == 'True'  # Add this line
    
    print("Filter query from support set to:", args.filter_query_from_support)
    print("Store predictions:", args.store_predictions)
    print("Use preprocessed data:", args.use_preprocessed)  # Add this line
    print("Continual mode enabled:", args.continual)
    print("Continual task sequence:", args.task_sequence)
    print("Epochs per task:", args.epochs_per_task)
    print("Reset optimizer at boundary:", args.reset_optimizer)
    print("Continual mode type:", args.continual_mode)
    print("Save continual run ID:", args.save_continual_run_id)
    
    # Update paths to be absolute
    args.preprocessed_dir = os.path.join(base_path, args.preprocessed_dir)  # Add this line
    print("Preprocessed directory path: ", args.preprocessed_dir)  # Add this line
    
    if args.task_type == 'classification' and (args.input_format is not None):
        args.output_format = 'stone_states'
    elif args.task_type == 'classification_multi_label' and (args.input_format is not None):
        args.output_format = 'features'
    
    with accelerator.main_process_first():
        full_dataset = AlchemyDataset(
            json_file_path=args.train_data_path, 
            task_type=args.task_type,
            filter_query_from_support=args.filter_query_from_support,
            num_workers=args.num_workers,
            val_split=args.val_split,
            val_split_seed=args.val_split_seed,
            preprocessed_dir=args.preprocessed_dir,  # Add this line
            use_preprocessed=args.use_preprocessed,   # Add this line
            input_format=args.input_format,
            output_format=args.output_format,
            model_architecture=args.model_architecture,
            reference_order_json=args.reference_order_json
        )

    # Convert flash_attention flag to boolean
    args.use_flash_attention = str(args.use_flash_attention) == 'True'
    print("Use flash attention:", args.use_flash_attention)

    # Get train and validation sets
    train_dataset = full_dataset.get_train_set()
    val_dataset = None
   
   
    # Doing some changes to the sequence length based on the training data. The default sequence length is 2048 but
    # if the sequence length is longer than that, we will double the max_seq_len.
    args.use_truncation = str(args.use_truncation) == 'True'  # Convert to boolean

    max_length = max(len(item['encoder_input_ids']) for item in train_dataset)
    # all_lengths = [len(item['encoder_input_ids']) for item in train_dataset]
    print(f"Maximum sequence length in training data: {max_length}")
    if max_length > args.max_seq_len:
        if args.use_truncation:
            print("Truncation will be applied to sequences longer than args.max_seq_len.")
            print("Using truncation as per args.max_seq_len = ", args.max_seq_len)
        else:
            print("Increasing args.max_seq_len to accommodate longer sequences without truncation.")
            args.max_seq_len = max_length
            print(f"Adjusted args.max_seq_len: {args.max_seq_len}")
    else:
        print(f"Maximum sequence length {max_length} is within args.max_seq_len {args.max_seq_len}. No adjustment needed.")
        if args.model_architecture == 'linear' and args.flatten_linear_model_input:
            # For linear model with flattened input, we need to adjust max_seq_len to be the exact max_length.
            args.max_seq_len = max_length
            print(f"Changed args.max_seq_len to: {args.max_seq_len}")

    # Determine validation strategy
    if args.val_split is not None:
        # Use internal split
        val_dataset = full_dataset.get_val_set()
        print(f"Using internal validation split: {args.val_split}")
    elif args.val_data_path:
        # Use separate validation file
        print(f"Loading validation data from: {args.val_data_path}")
        val_dataset = AlchemyDataset(
            json_file_path=args.val_data_path,
            task_type=args.task_type,
            vocab_word2idx=full_dataset.input_word2idx,  # Use input vocabulary
            vocab_idx2word=full_dataset.input_idx2word,
            stone_state_to_id=full_dataset.stone_state_to_id if args.task_type == "classification" else None,
            filter_query_from_support=args.filter_query_from_support,
            num_workers=args.num_workers,
            preprocessed_dir=args.preprocessed_dir,  # Add this line
            use_preprocessed=args.use_preprocessed,   # Add this line
            input_format=args.input_format,
            output_format=args.output_format,
            model_architecture=args.model_architecture,
            reference_order_json=args.reference_order_json.replace("train", "val") if args.reference_order_json else None
        )
    else:
        print("No validation data specified. Skipping validation.")

    # Get vocabulary info from the main dataset
    pad_token_id = full_dataset.pad_token_id
    src_vocab_size = len(full_dataset.input_word2idx)  # Use input vocabulary size
    # import pdb; pdb.set_trace()

    print(f"Source (Input) Vocabulary size: {src_vocab_size}")
    print(f"Pad token ID for encoder inputs: {pad_token_id}")
    
    eos_token_id = full_dataset.eos_token_id if hasattr(full_dataset, 'eos_token_id') else None
    sos_token_id = full_dataset.sos_token_id if hasattr(full_dataset, 'sos_token_id') else None

    if args.task_type == "seq2seq" or args.task_type == "seq2seq_stone_state":
        sos_token_id = full_dataset.sos_token_id
        eos_token_id = full_dataset.eos_token_id
        if args.task_type == "seq2seq":
            tgt_vocab_size = src_vocab_size  # Features for both input and output
        else:  # seq2seq_stone_state
            tgt_vocab_size = len(full_dataset.output_word2idx)  # Use output vocabulary size
        print(f"Target (Output) Vocabulary size: {tgt_vocab_size}")
        print(f"SOS ID: {sos_token_id}, EOS ID: {eos_token_id}")
    elif args.task_type == "classification":
        if args.override_num_classes is None:
            num_classes = len(full_dataset.stone_state_to_id)  # Based on output stone states
        else:
            print(f"override_num_classes is set. Using a value of {args.override_num_classes} for classification.")
            num_classes = args.override_num_classes
        print(f"Number of classes (Stone States): {num_classes}")
    elif args.task_type == "classification_multi_label":
        num_output_features = full_dataset.num_output_features
        print(f"Number of ungrouped output features (for Multi-label Classification): {num_output_features}")

    # Create data loaders
    custom_collate_train = partial(collate_fn, pad_token_id=pad_token_id, eos_token_id = eos_token_id, 
                                   task_type=args.task_type, model_architecture=args.model_architecture, 
                                   sos_token_id=sos_token_id, prediction_type=args.prediction_type,
                                   max_seq_len=args.max_seq_len, truncate=args.use_truncation, padding_side=args.padding_side)

    # Kept as a named object so chunked resume can save/restore its state (same seeding as before).
    train_generator = torch.Generator().manual_seed(args.seed)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=custom_collate_train,
        num_workers=args.num_workers,
        worker_init_fn=worker_init_fn, 
        generator=train_generator  # Deteminism.
    )

    val_dataloader = None
    if val_dataset is not None:
        custom_collate_val = partial(collate_fn, pad_token_id=pad_token_id, eos_token_id = eos_token_id, 
                                     task_type=args.task_type, model_architecture=args.model_architecture, 
                                     sos_token_id=sos_token_id, prediction_type=args.prediction_type,
                                     max_seq_len=args.max_seq_len, truncate=args.use_truncation)
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=custom_collate_val,
            num_workers=1, #args.num_workers,
            worker_init_fn=worker_init_fn,
            generator=torch.Generator().manual_seed(args.seed)  # Determinism.
        )

    # --- Model ---
    if args.task_type == "seq2seq" or args.task_type == "seq2seq_stone_state":
        model = create_transformer_model(
            config_name=args.model_size,
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            device=accelerator.device,
            max_len=args.max_seq_len
        )
        criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id, reduction=args.multi_label_reduction) # Use CrossEntropyLoss for seq2seq, ignoring PAD_ID
    elif args.task_type == "classification":
        if args.model_architecture == "decoder":
            print("Using decoder architecture for classification task.")
            model = create_decoder_classifier_model(
                config_name=args.model_size,
                src_vocab_size=src_vocab_size,
                num_classes=num_classes,
                device=accelerator.device,
                max_len=args.max_seq_len,
                prediction_type=args.prediction_type,
                padding_side=args.padding_side,
                use_flash_attention=args.use_flash_attention,
                batch_size=args.batch_size,
                vocab=full_dataset.input_word2idx,
                use_pre_norm=args.use_pre_norm
            )
        elif args.model_architecture == 'linear':
            print("Using linear classifier architecture for classification task.")
            include_nonlinearity = str(args.include_nonlinearity) == 'True'
            model = create_linear_model(
                config_name=args.model_size,
                input_size=src_vocab_size,
                num_classes=num_classes,
                device=accelerator.device,
                max_len=args.max_seq_len,
                io_sep_token_id=full_dataset.io_sep_token_id if hasattr(full_dataset, 'io_sep_token_id') else None,
                item_sep_token_id=full_dataset.item_sep_token_id if hasattr(full_dataset, 'item_sep_token_id') else None,
                pooling_strategy=args.pooling_strategy,
                batch_size=args.batch_size,
                use_flash_attention=args.use_flash_attention,
                padding_side=args.padding_side,
                include_nonlinearity=include_nonlinearity,
                flatten_input=args.flatten_linear_model_input
            )
        else:  # encoder architecture
            model = create_classifier_model(
                config_name=args.model_size,
                src_vocab_size=src_vocab_size,
                num_classes=num_classes,
                device=accelerator.device,
                max_len=args.max_seq_len,
                io_sep_token_id=full_dataset.io_sep_token_id if hasattr(full_dataset, 'io_sep_token_id') else None,
                item_sep_token_id=full_dataset.item_sep_token_id if hasattr(full_dataset, 'item_sep_token_id') else None,
                pooling_strategy=args.pooling_strategy
            )
        criterion = nn.CrossEntropyLoss(reduction=args.multi_label_reduction) # Use CrossEntropyLoss for classification
    elif args.task_type == "classification_multi_label":
        if args.model_architecture == "decoder":
            print("Using decoder architecture for multi-label classification task.")
            print("Prediction type:", args.prediction_type)
            model = create_decoder_classifier_model(
                config_name=args.model_size,
                src_vocab_size=src_vocab_size,
                num_classes=num_output_features, # Output layer size is num_output_features
                device=accelerator.device,
                max_len=args.max_seq_len,
                prediction_type=args.prediction_type,
                padding_side=args.padding_side
            )
        else:  # encoder architecture
            model = create_classifier_model( # Using the same StoneStateClassifier model
                config_name=args.model_size,
                src_vocab_size=src_vocab_size,
                num_classes=num_output_features, # Output layer size is num_output_features
                device=accelerator.device,
                max_len=args.max_seq_len,
                io_sep_token_id=full_dataset.io_sep_token_id if hasattr(full_dataset, 'io_sep_token_id') else None,
                item_sep_token_id=full_dataset.item_sep_token_id if hasattr(full_dataset, 'item_sep_token_id') else None,
                pooling_strategy=args.pooling_strategy, 
            )
        criterion = nn.CrossEntropyLoss(reduction=args.multi_label_reduction) # Use BCEWithLogitsLoss for multi-label
    else:
        raise ValueError(f"Unknown task_type: {args.task_type}")
    
    if args.freeze_layers:
        # Do freezing before optimizer creation & before DDP wrapping
        _apply_freeze_layers_in_place(model, args.freeze_layers)

    # --- Optimizer and Scheduler ---
    print(f"Base learning rate: {args.learning_rate }, Weight decay: {args.weight_decay}")

    # IMPORTANT: build optimizer only from trainable parameters
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]

    if args.optimizer == "adamw":
        optimizer = optim.AdamW(trainable_parameters, lr=args.learning_rate, weight_decay=args.weight_decay)
        print("Using AdamW optimizer.")
    elif args.optimizer == "adam":
        optimizer = optim.Adam(trainable_parameters, lr=args.learning_rate, weight_decay=0)
        print("Using Adam optimizer with no weight decay (0) - hardcoded.")
    elif args.optimizer == 'rmsprop':
        optimizer = optim.RMSprop(trainable_parameters, lr=args.learning_rate, weight_decay=args.weight_decay)
        print("Using RMSprop optimizer.")
    elif args.optimizer == 'adagrad':
        optimizer = optim.Adagrad(trainable_parameters, lr=args.learning_rate, weight_decay=args.weight_decay)
        print("Using Adagrad optimizer.")
    
    use_scheduler = str(args.use_scheduler) == "True" or str(args.use_scheduler) == "true"
    print("Use scheduler: ", use_scheduler)
    scheduler = None
    
    if use_scheduler and args.scheduler_type != "none":
        if args.scheduler_type == "cosine":
            # For cosine annealing no cycles, T_max should be total number of batches
            # NOTE: The way you define the num_training_steps, it changes whether you have cyclic behaviour or not - but also depends on where you call scheduler.step().
            if args.scheduler_call_location == "after_batch":
                num_training_steps = args.epochs * len(train_dataloader)
                print(f"Using Cosine with T_max={num_training_steps} (called per batch)")
            elif args.scheduler_call_location == "after_epoch":
                num_training_steps = args.epochs
                print(f"Using Cosine with T_max={num_training_steps} (called per epoch)")
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_training_steps, eta_min=args.eta_min)
            print(f"Using CosineAnnealingLR with T_max={num_training_steps}")
        elif args.scheduler_type == 'cosine_restarts':
            # For cosine annealing with restarts, T_0 is the number of epochs
            t_0 = args.t0
            if accelerator.is_local_main_process:
                prefix = "continual/" if getattr(args, "continual", False) else "baseline/"
                wandb.log({f"{prefix}T_0": t_0})
            print(f"Using CosineAnnealingWarmRestarts with T_0={t_0} (called per batch but will restart after every T_0 epochs)")
            scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=t_0, eta_min=args.eta_min)
            print(f"Using CosineAnnealingWarmRestarts with T_0={t_0}")
        elif args.scheduler_type == "exponential":
            scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.gamma)
            print(f"Using ExponentialLR with gamma={args.gamma}")
        
        elif args.scheduler_type == 'reduce_on_plateau':
            # Reduce on plateau scheduler
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=args.reduce_factor, patience=args.reduce_patience, verbose=True)
            print(f"Using ReduceLROnPlateau with factor={args.reduce_factor}, patience={args.reduce_patience}")
        elif args.scheduler_type == 'sequential_lr':
            # First cosine scheduler till 200 (out of 5000) epochs and then constant.
            num_training_steps = args.epochs * len(train_dataloader)
            step_size = args.step_size * accelerator.num_processes
            cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_training_steps, eta_min=args.eta_min)
            constant_scheduler = optim.lr_scheduler.ConstantLR(optimizer, factor=args.reduce_factor, total_iters=args.epochs - step_size)
            scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[cosine_scheduler, constant_scheduler], milestones=[step_size])
            print(f"Using SequentialLR with CosineAnnealingLR for {args.step_size} epochs followed by constant LR at factor {args.reduce_factor} of initial LR")
        elif args.scheduler_type == 'step_lr':
            # Multiple the step_dize by the number of gpus.
            # Check if args.step_size is a string of multiple numbers separated by commas.
            if ',' in args.step_size:
                step_sizes = [int(x) for x in args.step_size.split(',')]
                step_sizes = [x * accelerator.num_processes for x in step_sizes]
                scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=step_sizes, gamma=args.reduce_factor)
                print(f"Using StepLR with step_sizes={step_sizes}, gamma={args.reduce_factor}")
            else:
                step_size = int(args.step_size) * accelerator.num_processes
                scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[step_size], gamma=args.reduce_factor)
                print(f"Using StepLR with step_size={step_size}, gamma={args.reduce_factor}")

        elif args.scheduler_type == 'multi_step_lr':
            # Multiple the step_dize by the number of gpus.
            if ',' in args.step_size:
                step_sizes = [int(x) for x in args.step_size.split(',')]
                step_sizes = [x * accelerator.num_processes for x in step_sizes]
            else:
                step_sizes = [int(args.step_size) * accelerator.num_processes]
            scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=step_sizes, gamma=args.reduce_factor)
            print(f"Using MultiStepLR with step_sizes={step_sizes}, gamma={args.reduce_factor}")
    else:
        print("No scheduler will be used")

    # Prepare everything with Accelerator
    # Default: keep single-GPU validation (val_dataloader not prepared, validate only on local main)
    if args.multi_gpu_validation and (val_dataloader is not None):
        model, optimizer, train_dataloader, val_dataloader, scheduler = accelerator.prepare(
            model, optimizer, train_dataloader, val_dataloader, scheduler
        )
        if accelerator.is_local_main_process:
            print("Multi-GPU validation ENABLED: val_dataloader prepared (sharded).")
    else:
        model, optimizer, train_dataloader, scheduler = accelerator.prepare(
            model, optimizer, train_dataloader, scheduler
        )
        if accelerator.is_local_main_process:
            print("Multi-GPU validation DISABLED: keeping current single-GPU validation behavior.")
    
    # Only initialize if not resuming; if resuming, load_checkpoint will supply it.
    best_val_loss = float('inf')
    if resume_checkpoint_path:
        # Branch training from baseline with freezing: skip optimizer state.
        # Chunk-to-chunk continuation: load optimizer state for exact continuity.
        freeze_active = args.freeze_layers is not None and str(args.freeze_layers).strip() != ""
        load_optimizer_state = (not freeze_active) or resuming_from_chunk_checkpoint

        start_epoch, best_val_loss, _ = load_checkpoint(
            resume_checkpoint_path,
            model,
            optimizer,
            scheduler,
            accelerator,
            checkpoint_epoch=args.resume_checkpoint_epoch,
            model_size=args.model_size,
            load_optimizer_state=load_optimizer_state,
            # For cosine, it's usually OK to load scheduler state even if optimizer state is skipped,
            # as long as param_group count matches (commonly 1 group here).
            load_scheduler_state=True,
            restore_lr_if_skipping_optimizer=True,
        )

        # Resume diagnostics: prove scheduler/optimizer weren't reset
        if accelerator.is_local_main_process:
            print(f"Resuming start_epoch={start_epoch}, best_val_loss={best_val_loss}")
            if scheduler is not None:
                # last_epoch is the internal counter used by PyTorch schedulers
                last_epoch = getattr(scheduler, "last_epoch", None)
                current_lr = scheduler.get_last_lr()[0] if hasattr(scheduler, "get_last_lr") else optimizer.param_groups[0]["lr"]
                print(f"Scheduler type={args.scheduler_type}, call_location={args.scheduler_call_location}, last_epoch={last_epoch}, lr={current_lr:.6e}, eta_min={args.eta_min}")

    # Note: val_dataloader is NOT prepared with accelerator for single GPU validation.

    if accelerator.is_local_main_process:
        print(f"Model initialized: {args.model_size}, Architecture: {args.model_architecture}, Task: {args.task_type}")
        print(f"Optimizer: AdamW, LR: {args.learning_rate}, Weight Decay: {args.weight_decay}")
        
        if scheduler:
            if args.scheduler_type == "cosine":
                if args.scheduler_call_location == "after_batch":
                    num_training_steps = args.epochs * len(train_dataloader)
                    print(f"Scheduler: CosineAnnealingLR, T_max: {num_training_steps} (called per batch)")
                else:
                    num_training_steps = args.epochs
                    print(f"Scheduler: CosineAnnealingLR, T_max: {num_training_steps} (called per epoch)")
                print(f"Scheduler eta_min: {args.eta_min}")
            elif args.scheduler_type == "exponential":
                print(f"Scheduler: ExponentialLR, gamma: {args.gamma} (called per epoch)")
        else:
            print("Scheduler: ", scheduler)
            
        if args.task_type == "seq2seq":
            print(f"Criterion: CrossEntropyLoss (ignoring PAD_ID: {pad_token_id} for target sequences)")
        elif args.task_type == "classification":
            print(f"Criterion: CrossEntropyLoss (for class predictions)")
        elif args.task_type == "classification_multi_label":
            print(f"Criterion: CrossEntropyLoss (for group level multi-class predictions)")

    # --- Training Loop ---
    # Extract support and query hop values from train_data_path
    
    # Parse hop values from the filename
    hop_pattern = r'shop_(\d+)_qhop_(\d+(?:_\d+)*)'
    match = re.search(hop_pattern, args.train_data_path)
    if match:
        support_hop = match.group(1)
        query_hop = match.group(2)
    else:
        # Fallback values if pattern not found
        support_hop = "1"
        query_hop = "2"
    
    # Create hierarchical save directory
    
    if args.is_held_out_color_exp:
        # The train_data_path is of the form 'src/data/held_out_exps_generated_data/compositional_chemistry_samples_167424_80_unique_stones_train_shop_1_qhop_1_single_held_out_color_1_edges_exp.json'
        # You can see that towards the end, there's a '1_edges_exp' part. The number should also be a part of the args.save_dir.
        # Let's first extract that number and then add it to the args.save_dir using os.path.join.
        
        
        # Extract the held-out color number from the train_data_path
        held_out_edge_match = re.search(r'_held_out_color_(\d+)_edges_exp', args.train_data_path)
        if held_out_edge_match:
            held_out_edge_number = held_out_edge_match.group(1)
            print(f"Held-out number extracted: {held_out_edge_number}")
        args.save_dir = os.path.join(args.save_dir, f"held_out_color_exp")
        if 'same_reward' in args.preprocessed_dir:
            args.save_dir = os.path.join(args.save_dir, f"same_reward_held_out_color_{held_out_edge_number}")
        else:
            args.save_dir = os.path.join(args.save_dir, f"held_out_edges_{held_out_edge_number}")
    
    if ('subsampled_complete_graph' in args.train_data_path) or ('subsampled_complete_graph' in args.preprocessed_dir):
        args.save_dir = os.path.join(args.save_dir, f"subsampled_complete_graph")
    elif ('complete_graph' in args.train_data_path) or ('complete_graph' in args.preprocessed_dir):
        args.save_dir = os.path.join(args.save_dir, f"complete_graph")
    else:
        args.save_dir = os.path.join(args.save_dir, f"all_graphs")

    if 'fully_shuffled' in args.train_data_path:
        args.save_dir = os.path.join(args.save_dir, f"fully_shuffled")

    # Add to save_dir if using scheduler    
    if use_scheduler and args.scheduler_type != "none":
        args.save_dir = os.path.join(args.save_dir, f"scheduler_{args.scheduler_type}")
    else:
        args.save_dir = os.path.join(args.save_dir, f"no_scheduler")


    # Also add the weight decay and learning rate to the save_dir
    args.save_dir = os.path.join(args.save_dir, f"wd_{args.weight_decay}_lr_{args.learning_rate}")
    # Add the eta_min if using cosine scheduler
    if args.scheduler_type == "cosine" or args.scheduler_type == "cosine_restarts":
        args.save_dir = os.path.join(args.save_dir, f"eta_min_{args.eta_min}")
    if args.scheduler_type == 'step_lr' or args.scheduler_type == 'multi_step_lr':
        args.save_dir = os.path.join(args.save_dir, f"step_size_{args.step_size}_gamma_{args.reduce_factor}")

    
        
    hierarchical_save_dir = os.path.join(
        args.save_dir,
        args.model_size,
        args.model_architecture,
        args.task_type,
        f"input_{args.input_format or 'default'}",
        f"output_{args.output_format or 'default'}",
        f"shop_{support_hop}_qhop_{query_hop}",
        f"seed_{args.data_split_seed}",
        f"init_seed_{args.seed}"
    )
    if args.flatten_linear_model_input and args.model_architecture == 'linear':
        hierarchical_save_dir = os.path.join(hierarchical_save_dir, "flatten_linear_input")

    # if resuming, write checkpoints into a subdirectory under seed_*/ ---
    # This ensures we never overwrite the original run's checkpoints and we can
    # distinguish resumed training branches by resume epoch + freezing config.
    if args.resume_from_checkpoint:
        # Keep a stable branch root per (original resume epoch, frozen layer set).
        resume_subdir_name = _build_resume_subdir_name(args.resume_checkpoint_epoch, args.freeze_layers)

        # Always root resumed outputs under the original checkpoint parent directory.
        # Never derive from active chunk checkpoints inside .../chunk_state/.
        if resume_base_checkpoint_dir is None:
            raise ValueError("resume_base_checkpoint_dir is unexpectedly unset for resumed run")
        runtime_base_checkpoint_dir = resume_base_checkpoint_dir
        hierarchical_save_dir = os.path.join(runtime_base_checkpoint_dir, resume_subdir_name)
        frozen_run_root = hierarchical_save_dir
        chunk_state_dir = os.path.join(frozen_run_root, "chunk_state")

    # Apply output path rewrites once before training (never mutate save_dir inside epoch loop).
    # Preference: persist outputs under aip-afyshe unless scratch mode is enabled.
    if not args.store_in_scratch:
        hierarchical_save_dir = _prefer_aip_output_root(hierarchical_save_dir)
    if args.custom_checkpoint_dir is not None and cluster != 'cc':
        hierarchical_save_dir = hierarchical_save_dir.replace('def-afyshe-ab', 'aip-afyshe')
    if args.store_in_scratch:
        hierarchical_save_dir = re.sub(r'^.*dm_alchemy', '/home/rsaha/scratch/dm_alchemy', hierarchical_save_dir)

    if accelerator.is_local_main_process:
        if not os.path.exists(hierarchical_save_dir):
            os.makedirs(hierarchical_save_dir, exist_ok=True)
            print(f"Created checkpoint directory: {hierarchical_save_dir}")

        # Update args.save_dir to use the hierarchical structure
        args.save_dir = hierarchical_save_dir

        if args.enable_chunked_resume and args.resume_from_checkpoint and _normalize_freeze_layers(args.freeze_layers):
            _write_run_state(
                chunk_state_dir=os.path.join(args.save_dir, "chunk_state"),
                resume_checkpoint_epoch=str(args.resume_checkpoint_epoch),
                freeze_layers=args.freeze_layers,
                val_acc_ge_threshold_streak=loaded_val_acc_streak,
                auto_stop_val_acc_threshold=float(args.auto_stop_val_acc_threshold),
                auto_stop_val_acc_patience=int(args.auto_stop_val_acc_patience),
            )

    training_end_epoch_exclusive = args.epochs
    if _chunk_mode(args) is not None:
        training_end_epoch_exclusive = min(args.epochs, start_epoch + args.chunk_epochs)
        if accelerator.is_local_main_process:
            print(
                f"Chunked execution enabled: running epochs [{start_epoch}, {training_end_epoch_exclusive}) "
                f"out of global target {args.epochs}."
            )

    # Normal-run chunked resume: restore every rank's RNG states saved with the checkpoint, last thing before
    # the loop, so this chunk continues with the same data order / dropout masks as an uninterrupted run.
    if _chunk_mode(args) == "fresh" and resuming_from_chunk_checkpoint:
        _load_rng_state(args.chunk_state_dir, accelerator.process_index, latest_chunk_epoch_fresh, train_generator)

    val_acc_streak = loaded_val_acc_streak

    for epoch in tqdm(range(start_epoch, training_end_epoch_exclusive), disable=not accelerator.is_local_main_process):
        convergence_stop_triggered_local = False
        current_val_acc_for_stop = None
        if accelerator.is_local_main_process:
            print(f"--- Epoch {epoch+1}/{args.epochs} ---")
        with accelerator.autocast():
            train_loss, train_acc = train_epoch(model, train_dataloader, optimizer, criterion, scheduler, accelerator, epoch, pad_token_id, args)
            
        if accelerator.is_local_main_process:
            print(f"Epoch {epoch+1} Training Summary: Avg Loss: {train_loss:.4f}, Avg Acc: {train_acc:.4f}")
        
        epoch_log = {"epoch": epoch + 1, "train_epoch_loss": train_loss, "train_epoch_accuracy": train_acc}

        if val_dataloader:
            if args.multi_gpu_validation:
                # Run on all ranks (dataloader is sharded), metrics are reduced inside validate_epoch()
                if args.task_type == "seq2seq":
                    val_loss, val_acc, val_batch_accs_list = validate_epoch(
                        model, val_dataloader, criterion, accelerator, epoch, pad_token_id, args
                    )
                    if accelerator.is_local_main_process and val_batch_accs_list:
                        print(
                            f"Validation Acc (Seq2Seq) mean over batches (rank-local): {np.mean(val_batch_accs_list):.4f}, "
                            f"std: {np.std(val_batch_accs_list):.4f}"
                        )
                else:
                    val_loss, val_acc = validate_epoch(
                        model, val_dataloader, criterion, accelerator, epoch, pad_token_id, args
                    )
            else:
                # Current behavior: single-GPU validation on local main process only
                if accelerator.is_local_main_process:
                    if args.task_type == "seq2seq":
                        val_loss, val_acc, val_batch_accs_list = validate_epoch(
                            model, val_dataloader, criterion, accelerator, epoch, pad_token_id, args
                        )
                        if accelerator.is_local_main_process and val_batch_accs_list:
                            print(
                                f"Validation Acc (Seq2Seq) mean over batches: {np.mean(val_batch_accs_list):.4f}, "
                                f"std: {np.std(val_batch_accs_list):.4f}"
                            )
                    else:
                        val_loss, val_acc = validate_epoch(
                            model, val_dataloader, criterion, accelerator, epoch, pad_token_id, args
                        )
            
            # step if using ReduceLROnPlateau
            if scheduler and args.scheduler_type == 'reduce_on_plateau':
                # This should be called always after validation when using ReduceLROnPlateau.
                if accelerator.is_main_process:
                    scheduler.step(val_loss)
            if scheduler and args.scheduler_type == 'sequential_lr':
                # This should be called always after validation when using SequentialLR.
                if accelerator.is_main_process:
                    scheduler.step()
            if scheduler and args.scheduler_type == 'step_lr':
                # This should be called always after validation when using StepLR.
                print(f"Stepping StepLR scheduler.")
                # Step only on the main process to avoid multiple steps
                if accelerator.is_main_process:
                    scheduler.step()
            if scheduler and args.scheduler_type == 'multi_step_lr':
                # This should be called always after validation when using MultiStepLR.
                print(f"Stepping MultiStepLR scheduler.")
                # Step only on the main process to avoid multiple steps
                if accelerator.is_main_process:
                    scheduler.step()
            
            if accelerator.is_local_main_process:
                print(f"Epoch {epoch+1} Validation Summary: Avg Loss: {val_loss:.4f}, Avg Acc: {val_acc:.4f}")
                epoch_log["val_epoch_loss"] = val_loss
                epoch_log["val_epoch_accuracy"] = val_acc
                current_val_acc_for_stop = float(val_acc)
                
                if isinstance(val_acc, FloatDict) or hasattr(val_acc, "get"):
                    if "P_A" in val_acc:
                        epoch_log["P_A"] = val_acc["P_A"]
                        epoch_log["P_B_given_A"] = val_acc["P_B_given_A"]
                        epoch_log["P_C_given_AB"] = val_acc["P_C_given_AB"]
                        
                        run_id = "unknown"
                        if wandb.run is not None:
                            run_id = wandb.run.id
                        elif getattr(args, "wandb_run_name", None) is not None:
                            run_id = args.wandb_run_name
                        
                        hop_val = getattr(args, "shop_length", 1) if getattr(args, "way", "composition") == "decomposition" else getattr(args, "qhop_length", 1)
                        
                        # Log to CSV in current working directory and save_dir
                        if getattr(args, "log_continual_csv", True):
                            for csv_dir in [".", getattr(args, "save_dir", ".")]:
                                if csv_dir:
                                    log_continual_metrics_csv(
                                        os.path.join(csv_dir, "continual_metrics.csv"),
                                        run_id=run_id,
                                        task_idx=None,
                                        hop_length=hop_val,
                                        global_epoch=epoch + 1,
                                        epoch_within_task=epoch + 1,
                                        P_A=val_acc["P_A"],
                                        P_B_given_A=val_acc["P_B_given_A"],
                                        P_C_given_AB=val_acc["P_C_given_AB"]
                                    )

                # Convergence auto-stop: frozen chunked runs (original), normal chunked runs, and plain runs with
                # --enable_auto_stop True (stops training once val acc stays >= threshold for `patience` epochs).
                if _chunk_mode(args) is not None or str(getattr(args, "enable_auto_stop", "False")) == "True":
                    if current_val_acc_for_stop >= float(args.auto_stop_val_acc_threshold):
                        val_acc_streak += 1
                    else:
                        val_acc_streak = 0
                    epoch_log["val_acc_ge_threshold_streak"] = int(val_acc_streak)

                    if getattr(args, "enable_auto_stop", "True") == "True" and val_acc_streak >= int(args.auto_stop_val_acc_patience):
                        convergence_stop_triggered_local = True
                        # Marker location: chunk_state_dir (normal chunked), <run>/chunk_state (frozen), <run>/ (plain run;
                        # kept as a record that the run stopped early on convergence).
                        active_chunk_state_dir = {"fresh": getattr(args, "chunk_state_dir", None),
                                                  "frozen": os.path.join(args.save_dir, "chunk_state")}.get(
                                                      _chunk_mode(args), args.save_dir)
                        _write_autochain_stop_marker(
                            chunk_state_dir=active_chunk_state_dir,
                            reason="val_acc_threshold_patience_reached",
                            epoch=epoch + 1,
                            val_acc=current_val_acc_for_stop,
                            threshold=float(args.auto_stop_val_acc_threshold),
                            patience=int(args.auto_stop_val_acc_patience),
                        )
                        print(
                            f"Convergence criterion met: val_acc >= {args.auto_stop_val_acc_threshold} "
                            f"for {args.auto_stop_val_acc_patience} epochs (streak={val_acc_streak}). "
                            f"Auto-chaining will stop after this job."
                        )

                # After validation completes, try to release cached memory
            # if torch.cuda.is_available():
            #     torch.cuda.empty_cache()

            if accelerator.is_local_main_process:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                # Check if updated args.save_dir exists, if not create it
                if not os.path.exists(args.save_dir):
                    os.makedirs(args.save_dir)
                    print(f"Created custom checkpoint directory: {args.save_dir}")
                model_save_path = os.path.join(args.save_dir, f"best_model_epoch_{epoch+1}_{args.task_type}_{args.model_size}.pt")
                
                # Get unwrapped model for saving
                unwrapped_model = accelerator.unwrap_model(model)
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': unwrapped_model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_val_loss': best_val_loss,  
                    'loss': val_loss,  # or train_loss
                    'args': args,
                    'src_vocab_word2idx': full_dataset.word2idx,
                    'src_vocab_idx2word': full_dataset.idx2word,
                    'continual_meta': {
                        'run_type': 'continual' if args.continual else 'baseline',
                        'cycle_idx': 1,
                        'task_idx': getattr(args, "task_idx", None),
                        'hop_length': getattr(args, "shop_length", 1) if getattr(args, "way", "composition") == "decomposition" else getattr(args, "qhop_length", 1),
                        'epoch_within_task': epoch,
                        'global_epoch': epoch
                    }
                }
                if args.task_type == "seq2seq" or args.task_type == "seq2seq_stone_state":
                    checkpoint['tgt_vocab_word2idx'] = full_dataset.word2idx 
                    checkpoint['tgt_vocab_idx2word'] = full_dataset.idx2word
                elif args.task_type == "classification":
                    checkpoint['stone_state_to_id'] = full_dataset.stone_state_to_id
                    checkpoint['id_to_stone_state'] = full_dataset.id_to_stone_state
                elif args.task_type == "classification_multi_label":
                    checkpoint['feature_to_idx_map_input'] = full_dataset.feature_to_idx_map_input
                    checkpoint['feature_to_idx_map_output'] = full_dataset.feature_to_idx_map_output
                    checkpoint['num_output_features'] = full_dataset.num_output_features
                
                # ADD this section after creating the checkpoint dict:
                if scheduler is not None:
                    checkpoint['scheduler_state_dict'] = scheduler.state_dict()
                    
                if args.save_checkpoints:
                    torch.save(checkpoint, model_save_path)
                    print(f"New best validation loss: {best_val_loss:.4f}. Model saved to {model_save_path}")

                # Chunk checkpointing is independent of save_checkpoints and is used for short chained jobs.
                if _chunk_mode(args) is not None:
                    should_save_chunk = (
                        ((epoch + 1) % max(1, args.chunk_checkpoint_every) == 0)
                        or ((epoch + 1) == training_end_epoch_exclusive)
                        or convergence_stop_triggered_local
                    )
                    if should_save_chunk:
                        active_chunk_state_dir = (args.chunk_state_dir if _chunk_mode(args) == "fresh"
                                                  else os.path.join(args.save_dir, "chunk_state"))
                        os.makedirs(active_chunk_state_dir, exist_ok=True)
                        chunk_ckpt_path = os.path.join(active_chunk_state_dir, f"chunk_checkpoint_epoch_{epoch + 1}.pt")
                        torch.save(checkpoint, chunk_ckpt_path + ".tmp")  # write-then-rename: never a half-written checkpoint
                        os.replace(chunk_ckpt_path + ".tmp", chunk_ckpt_path)
                        _write_run_state(
                            chunk_state_dir=active_chunk_state_dir,
                            resume_checkpoint_epoch=str(args.resume_checkpoint_epoch),
                            freeze_layers=args.freeze_layers,
                            val_acc_ge_threshold_streak=val_acc_streak,
                            auto_stop_val_acc_threshold=float(args.auto_stop_val_acc_threshold),
                            auto_stop_val_acc_patience=int(args.auto_stop_val_acc_patience),
                        )
                        _prune_old_chunk_checkpoints(active_chunk_state_dir, max(1, args.chunk_keep_last_n))
                        print(f"Saved chunk checkpoint: {chunk_ckpt_path}")
                # del checkpoint  # Free up memory
                torch.cuda.empty_cache()
                # gc.collect()
        else: 
            if accelerator.is_local_main_process:
                model_save_path = os.path.join(args.save_dir, f"model_epoch_{epoch+1}_{args.task_type}_{args.model_size}.pt")
                unwrapped_model = accelerator.unwrap_model(model)                
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': unwrapped_model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': train_loss,
                    'args': args,
                    'src_vocab_word2idx': full_dataset.word2idx,
                    'src_vocab_idx2word': full_dataset.idx2word,
                    'continual_meta': {
                        'run_type': 'continual' if args.continual else 'baseline',
                        'cycle_idx': 1,
                        'task_idx': getattr(args, "task_idx", None),
                        'hop_length': getattr(args, "shop_length", 1) if getattr(args, "way", "composition") == "decomposition" else getattr(args, "qhop_length", 1),
                        'epoch_within_task': epoch,
                        'global_epoch': epoch
                    }
                }
                if args.task_type == "seq2seq" or args.task_type == "seq2seq_stone_state":
                    checkpoint['tgt_vocab_word2idx'] = full_dataset.word2idx
                    checkpoint['tgt_vocab_idx2word'] = full_dataset.idx2word
                elif args.task_type == "classification":
                    checkpoint['stone_state_to_id'] = full_dataset.stone_state_to_id
                    checkpoint['id_to_stone_state'] = full_dataset.id_to_stone_state
                elif args.task_type == "classification_multi_label":
                    checkpoint['feature_to_idx_map'] = full_dataset.feature_to_idx_map
                    checkpoint['idx_to_feature_map'] = {v: k for k, v in full_dataset.feature_to_idx_map.items()}
                    checkpoint['num_output_features'] = full_dataset.num_output_features
                if scheduler is not None:
                    checkpoint['scheduler_state_dict'] = scheduler.state_dict()
                if args.save_checkpoints:
                    if (epoch + 1) % 10 == 0:
                        torch.save(checkpoint, model_save_path)

                if _chunk_mode(args) is not None:
                    should_save_chunk = (
                        ((epoch + 1) % max(1, args.chunk_checkpoint_every) == 0)
                        or ((epoch + 1) == training_end_epoch_exclusive)
                        or convergence_stop_triggered_local
                    )
                    if should_save_chunk:
                        active_chunk_state_dir = (args.chunk_state_dir if _chunk_mode(args) == "fresh"
                                                  else os.path.join(args.save_dir, "chunk_state"))
                        os.makedirs(active_chunk_state_dir, exist_ok=True)
                        chunk_ckpt_path = os.path.join(active_chunk_state_dir, f"chunk_checkpoint_epoch_{epoch + 1}.pt")
                        torch.save(checkpoint, chunk_ckpt_path + ".tmp")  # write-then-rename: never a half-written checkpoint
                        os.replace(chunk_ckpt_path + ".tmp", chunk_ckpt_path)
                        _write_run_state(
                            chunk_state_dir=active_chunk_state_dir,
                            resume_checkpoint_epoch=str(args.resume_checkpoint_epoch),
                            freeze_layers=args.freeze_layers,
                            val_acc_ge_threshold_streak=val_acc_streak,
                            auto_stop_val_acc_threshold=float(args.auto_stop_val_acc_threshold),
                            auto_stop_val_acc_patience=int(args.auto_stop_val_acc_patience),
                        )
                        _prune_old_chunk_checkpoints(active_chunk_state_dir, max(1, args.chunk_keep_last_n))
                        print(f"Saved chunk checkpoint: {chunk_ckpt_path}")
                print(f"Model saved to {model_save_path} (no validation)")
        

        if accelerator.is_local_main_process:
            current_lr_end_epoch = scheduler.get_last_lr()[0] if scheduler else optimizer.param_groups[0]['lr']
            epoch_log["learning_rate_end_epoch"] = current_lr_end_epoch
            
            # Apply prefixing
            prefix = "continual/" if args.continual else "baseline/"
            prefixed_epoch_log = {}
            for k, v in epoch_log.items():
                prefixed_epoch_log[f"{prefix}{k}"] = v
            wandb.log(prefixed_epoch_log)

        if accelerator.is_local_main_process and torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            print(f"Epoch {epoch}: CUDA Memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")
            torch.cuda.empty_cache()
            gc.collect()

        stop_flag = torch.tensor(
            1 if convergence_stop_triggered_local else 0,
            device=accelerator.device,
            dtype=torch.int32,
        )
        stop_flag = accelerator.reduce(stop_flag, reduction="max")

        # Normal-run chunked resume: every rank saves its RNG states at the same epochs as the chunk checkpoint
        # (end of epoch = exactly the state the next epoch starts from).
        if _chunk_mode(args) == "fresh" and (
            ((epoch + 1) % max(1, args.chunk_checkpoint_every) == 0)
            or ((epoch + 1) == training_end_epoch_exclusive)
            or int(stop_flag.item()) > 0
        ):
            _save_rng_state(args.chunk_state_dir, accelerator.process_index, epoch + 1, train_generator,
                            max(1, args.chunk_keep_last_n))

        if int(stop_flag.item()) > 0:
            if accelerator.is_local_main_process:
                print("Stopping current chunk early due to val-accuracy convergence criterion.")
            break

    if accelerator.is_local_main_process:
        print("Training complete.")
        wandb.finish()
        
    accelerator.end_training()

if __name__ == "__main__":
    main()