"""
Script to extract and plot aggregated stages (mean + individual shaded seed lines)
for the three query reward ablation conditions on the 4-edge held-out experiment.

Conditions:
  1. mask_query_reward_at_attention
  2. replace_query_reward_with_zero
  3. replace_query_reward_with_unk

Seeds: 42, 1, 3
"""

import os
import sys
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# Ensure repo root and models dir are in Python path
REPO_ROOT = "/home/rsaha/projects/def-afyshe-ab/rsaha/dm_alchemy"
sys.path.insert(0, os.path.join(REPO_ROOT, "src", "models"))
sys.path.insert(0, REPO_ROOT)

from src.analysis.analyze_predictions import (
    load_epoch_data_updated_single_seed,
    analyze_half_chemistry_behaviour,
)

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_PATHS = {
    42: os.path.join(
        REPO_ROOT,
        "src/saved_models/shuffled_held_out_exps_preprocessed_separate_enhanced_new/held_out_color_exp/held_out_edges_4/all_graphs/scheduler_cosine/wd_0.01_lr_0.0001/eta_min_9.5e-05/xsmall/decoder/classification/input_features/output_stone_states/shop_1_qhop_1/seed_0/init_seed_42",
    ),
    1: "/home/rsaha/projects/aip-afyshe/rsaha/dm_alchemy/src/saved_models/shuffled_held_out_exps_preprocessed_separate_enhanced_new/held_out_color_exp/held_out_edges_4/all_graphs/scheduler_cosine/wd_0.1_lr_0.0001/eta_min_1e-05/xsmall/decoder/classification/input_features/output_stone_states/shop_1_qhop_1/seed_0/init_seed_1",
    3: "/home/rsaha/projects/aip-afyshe/rsaha/dm_alchemy/src/saved_models/shuffled_held_out_exps_preprocessed_separate_enhanced_new/held_out_color_exp/held_out_edges_4/all_graphs/scheduler_cosine/wd_0.01_lr_0.0001/eta_min_7e-05/xsmall/decoder/classification/input_features/output_stone_states/shop_1_qhop_1/seed_0/init_seed_3",
}

VOCAB_FILE = os.path.join(
    REPO_ROOT,
    "src/data/shuffled_held_out_exps_preprocessed_separate_enhanced/compositional_chemistry_samples_167424_80_unique_stones_val_shop_1_qhop_1_single_held_out_color_4_edges_exp_seed_0_classification_filter_True_input_features_output_stone_states_vocab.pkl",
)

CACHE_FILE = os.path.join(REPO_ROOT, "pkl_files/aggregated_query_reward_ablation_stages_cache.pkl")

OUTPUT_DIRS = [
    os.path.join(REPO_ROOT, "held_out_ablation_stages"),
    os.path.join(REPO_ROOT, "all_images"),
]

ABLATION_CONDITIONS = [
    "mask_query_reward_at_attention",
    "replace_query_reward_with_zero",
    "replace_query_reward_with_unk",
]

METRICS_CONFIG = [
    ("predicted_in_context_accuracies", "P(A) (8 out of 108)", "tab:blue"),
    ("predicted_in_context_correct_half_accuracies", "P(B | A) (4 out of 8)", "tab:orange"),
    ("predicted_in_context_other_half_accuracies", "1 - P(B|A) (4 out of 8)", "tab:red"),
    ("predicted_in_context_correct_half_exact_accuracies", "P(C|A ∩ B) (1 out of 4)", "tab:green"),
]


def lighten_rgba(rgba, amount=0.55):
    """Blends color with white to create a lighter tint."""
    amount = float(np.clip(amount, 0.0, 1.0))
    r, g, b, a = rgba
    return (r + (1.0 - r) * amount, g + (1.0 - g) * amount, b + (1.0 - b) * amount, a)


def extract_stage_metrics(ablation_type, seed):
    """Extracts 4 stage metric curves for a single seed and ablation."""
    pred_path = os.path.join(
        BASE_PATHS[seed],
        f"val_predictions_shop_1_qhop_1_ablation_{ablation_type}",
        "predictions",
    )

    with open(VOCAB_FILE, "rb") as f:
        vocab = pickle.load(f)

    print(f"Loading predictions for ablation={ablation_type}, seed={seed}...")
    preds_by_epoch_by_seed, inputs_by_seed, _ = load_epoch_data_updated_single_seed(
        exp_typ="held_out",
        hop=4,
        epoch_range=(1, 1000),
        file_path=pred_path,
    )

    seed_key = next(iter(inputs_by_seed.keys()))
    print(f"Running half-chemistry analysis for ablation={ablation_type}, seed={seed}...")
    half_chem_results = analyze_half_chemistry_behaviour(
        data=inputs_by_seed[seed_key],
        vocab=vocab,
        stone_state_to_id=vocab["stone_state_to_id"],
        predictions_by_epoch=preds_by_epoch_by_seed[seed_key],
        exp_typ="held_out",
        hop=4,
    )

    # Indices matching analyze_predictions.py
    # 0: predicted_in_context_accuracies
    # 2: predicted_in_context_correct_half_accuracies
    # 3: predicted_in_context_other_half_accuracies
    # 4: predicted_in_context_correct_half_exact_accuracies
    metrics_data = {
        "predicted_in_context_accuracies": np.array(half_chem_results[0]),
        "predicted_in_context_correct_half_accuracies": np.array(half_chem_results[2]),
        "predicted_in_context_other_half_accuracies": np.array(half_chem_results[3]),
        "predicted_in_context_correct_half_exact_accuracies": np.array(half_chem_results[4]),
    }
    return metrics_data


def get_all_ablation_data():
    """Loads all metrics from cache or computes and caches them."""
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    if os.path.exists(CACHE_FILE):
        print(f"Found cache file at {CACHE_FILE}, loading...")
        with open(CACHE_FILE, "rb") as f:
            all_data = pickle.load(f)
    else:
        all_data = {}

    dirty = False
    for abl in ABLATION_CONDITIONS:
        if abl not in all_data:
            all_data[abl] = {}
        for seed in [42, 1, 3]:
            if seed not in all_data[abl]:
                metrics_data = extract_stage_metrics(abl, seed)
                all_data[abl][seed] = metrics_data
                dirty = True

    if dirty:
        print(f"Saving updated metrics to cache: {CACHE_FILE}")
        with open(CACHE_FILE, "wb") as f:
            pickle.dump(all_data, f)

    return all_data


def plot_ablation_figure(ablation_type, ablation_data, alpha=0.40, lighten_amount=0.60, linewidth_seed=1.6, linewidth_mean=2.8):
    """Plots aggregated stages (individual shaded lines + mean solid line)."""
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(1, 1, 1)

    epochs = np.arange(1, 1001)

    for metric_key, label, base_color in METRICS_CONFIG:
        rgba = mcolors.to_rgba(base_color)
        light_color = lighten_rgba(rgba, amount=lighten_amount)

        seed_trajectories = []
        # Plot individual seeds with lighter shade
        for seed in [42, 1, 3]:
            y_seed = ablation_data[seed][metric_key]
            seed_trajectories.append(y_seed)
            ax.plot(
                epochs,
                y_seed,
                color=light_color,
                linewidth=linewidth_seed,
                alpha=alpha,
                zorder=2,
            )

        # Compute and plot mean line
        mean_trajectory = np.mean(seed_trajectories, axis=0)
        ax.plot(
            epochs,
            mean_trajectory,
            color=base_color,
            linewidth=linewidth_mean,
            label=label,
            zorder=4,
        )

    ax.set_xlabel("Epoch", fontsize=26)
    ax.set_ylabel("Accuracy", fontsize=26)
    ax.tick_params(axis="both", which="major", labelsize=24)
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=18, loc="center right", frameon=True)
    plt.tight_layout()

    out_filename = f"agg_stages_{ablation_type}"
    for out_dir in OUTPUT_DIRS:
        os.makedirs(out_dir, exist_ok=True)
        png_path = os.path.join(out_dir, f"{out_filename}.png")
        pdf_path = os.path.join(out_dir, f"{out_filename}.pdf")
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
        print(f"Saved plot: {png_path} & {pdf_path}")

    plt.close(fig)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Plot aggregated query reward ablation stages.")
    parser.add_argument("--alpha", type=float, default=0.40, help="Alpha for individual seed lines (default: 0.40)")
    parser.add_argument("--lighten_amount", type=float, default=0.60, help="Lightening blend amount with white (default: 0.60)")
    parser.add_argument("--linewidth_seed", type=float, default=1.6, help="Linewidth for individual seeds (default: 1.6)")
    parser.add_argument("--linewidth_mean", type=float, default=2.8, help="Linewidth for mean line (default: 2.8)")
    args = parser.parse_args()

    print("Extracting/loading stage metrics across 3 query reward ablations...")
    all_data = get_all_ablation_data()

    print(f"\nGenerating aggregated figures (alpha={args.alpha}, lighten_amount={args.lighten_amount})...")
    for abl in ABLATION_CONDITIONS:
        print(f"Generating aggregated plot for {abl}...")
        plot_ablation_figure(
            abl,
            all_data[abl],
            alpha=args.alpha,
            lighten_amount=args.lighten_amount,
            linewidth_seed=args.linewidth_seed,
            linewidth_mean=args.linewidth_mean,
        )

    print("\nAll figures generated successfully.")


if __name__ == "__main__":
    main()
