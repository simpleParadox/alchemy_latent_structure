#!/usr/bin/env python3
"""
Generate samples from chemistry graph for in-context learning.
This script reads the chemistry_graph.json file and generates trajectories
of stone transformations when applying different potions.
"""

import json
import random
import re
import argparse
import os
import gzip
import hashlib
from typing import Dict, List, Tuple, Set, Any, Union, Optional
from tqdm import tqdm
import pickle

def load_chemistry_graph(file_path: str) -> Dict[str, Dict]:
    """Load and parse the chemistry graph JSON file with multiple episodes.
    Supports both compressed (.gz) and uncompressed JSON files.
    """
    if file_path.endswith('.pkl') or file_path.endswith('.pickle'):
       return pickle.load(open(file_path, 'rb')) 
    if file_path.endswith('.gz'):
        with gzip.open(file_path, 'rt', encoding='utf-8') as f:
            return json.load(f)
    else:
        with open(file_path, 'r') as f:
            return json.load(f)


def normalize_reward_in_description(desc_str: str, normalized_value: int = -3) -> str:
    """
    Normalize the reward value in a stone description string.
    E.g., '{color: red, size: small, roundness: pointy, reward: 3}' -> '{color: red, size: small, roundness: pointy, reward: -3}'
    """
    return re.sub(r'reward:\s*(-3|-1|1|3)', f'reward: {normalized_value}', desc_str)


def normalize_chemistry_graph(graph: Dict, normalized_value: int = -3) -> Dict:
    """
    Normalize all reward values in a chemistry graph's stone descriptions.
    Also remaps node IDs if the original node string contained reward info,
    but since node keys are opaque graph-node strings (not stone descriptions),
    we only need to normalize the 'current_stone_description' field.
    
    Returns a new modified graph dict (does not mutate the original).
    """
    new_graph = {}
    for node_id, node_data in graph.items():
        new_node_data = dict(node_data)  # shallow copy
        # Normalize the stone description
        if 'current_stone_description' in new_node_data:
            new_node_data['current_stone_description'] = normalize_reward_in_description(
                new_node_data['current_stone_description'], normalized_value
            )
        # Transitions reference other nodes by their original node_id strings,
        # which don't contain reward info, so no remapping needed.
        new_graph[node_id] = new_node_data
    return new_graph


def extract_reward_from_description(desc_str: str) -> int:
    """
    Extract the reward value from a stone description string.
    E.g., '{color: red, size: small, roundness: pointy, reward: 3}' -> 3
    """
    match = re.search(r'reward:\s*(-?\d+)', desc_str)
    if match:
        return int(match.group(1))
    raise ValueError(f"Could not extract reward from description: {desc_str}")


def set_reward_in_description(desc_str: str, new_reward: int) -> str:
    """
    Replace the reward value in a stone description string with a new value.
    """
    return re.sub(r'reward:\s*-?\d+', f'reward: {new_reward}', desc_str)


def randomize_chemistry_graph(graph: Dict) -> Dict:
    """
    Randomly permute the reward values across the stones within a chemistry graph.
    
    This breaks the latent structure's reward assignment while preserving:
    - The multiset of reward values (same distribution, just shuffled)
    - The graph topology (which stone transitions to which via which potion)
    - The (color, size, roundness) features of each stone
    
    Uses random.shuffle, so the caller should set random.seed() beforehand
    for reproducibility.
    
    Returns a new modified graph dict (does not mutate the original).
    """
    node_ids = list(graph.keys())
    
    # Extract current reward values from all stones
    rewards = []
    for node_id in node_ids:
        desc = graph[node_id].get('current_stone_description', '')
        rewards.append(extract_reward_from_description(desc))
    
    # Shuffle the rewards (permutation without replacement)
    random.shuffle(rewards)
    
    # Reassign shuffled rewards to stones
    new_graph = {}
    for i, node_id in enumerate(node_ids):
        new_node_data = dict(graph[node_id])  # shallow copy
        if 'current_stone_description' in new_node_data:
            new_node_data['current_stone_description'] = set_reward_in_description(
                new_node_data['current_stone_description'], rewards[i]
            )
        new_graph[node_id] = new_node_data
        
    return new_graph


def chemistry_to_canonical_key(graph: Dict) -> str:
    """
    Produce a canonical string that uniquely identifies a chemistry graph
    based on its transitions (start_stone_desc, potion, end_stone_desc).
    
    Two chemistries with the same canonical key are functionally identical
    (they define the same transformation rules over the same stone descriptions).
    """
    transitions = set()
    for node_id, node_data in graph.items():
        start_desc = node_data.get('current_stone_description', '')
        for transition in node_data.get('transitions', []):
            potion = transition['potion_color']
            next_node_id = transition['next_node_str']
            if next_node_id in graph:
                end_desc = graph[next_node_id]['current_stone_description']
                transitions.add((start_desc, potion, end_desc))
    # Sort for deterministic ordering
    sorted_transitions = sorted(transitions)
    canonical_str = '|'.join(f'{s}->{p}->{e}' for s, p, e in sorted_transitions)
    return hashlib.sha256(canonical_str.encode('utf-8')).hexdigest()


def get_stone_description(node_data: Dict) -> str:
    """Extract the stone description from a node in the graph."""
    return node_data["current_stone_description"]


def get_possible_transitions(node_data: Dict, visited_nodes: Set[str] = None) -> List[Dict]:
    """
    Get possible transitions from a node, excluding those that lead back to visited nodes.
    """
    if visited_nodes is None:
        return node_data["transitions"]
    
    return [
        transition for transition in node_data["transitions"]
        if transition["next_node_str"] not in visited_nodes
    ]


def generate_single_step_sample(graph: Dict, node_id: str, generate_all_edges: bool = False) -> Union[Tuple[str, Dict], List[Tuple[str, Dict]], None]:
    """Generate single-step sample(s) from the given node.
    If generate_all_edges is True, returns a list of (sample_str, sample_info).
    Otherwise, returns a single (sample_str, sample_info) for a random transition.
    Returns None if no transitions are possible for the random choice case and generate_all_edges is False.
    Returns an empty list if no transitions and generate_all_edges is True.
    """
    node_data = graph[node_id]
    stone_state_1 = get_stone_description(node_data)
    
    if not node_data.get("transitions"): # Check if transitions list exists and is not empty
        return [] if generate_all_edges else None

    if generate_all_edges:
        all_step_samples = []
        for transition in node_data["transitions"]: # Generate the transitions for each outgoing edge (complete or not).
            potion = transition["potion_color"]
            next_node_id = transition["next_node_str"]
            if next_node_id not in graph: assert False # Should ideally never happen with valid graph.
            stone_state_2 = get_stone_description(graph[next_node_id])
            sample_str = f"{stone_state_1} {potion} -> {stone_state_2}"
            sample_info = {
                "start_node": node_id,
                "end_node": next_node_id,
                "potions": [potion],
                "path_nodes": [node_id, next_node_id]
            }
            all_step_samples.append((sample_str, sample_info))
        return all_step_samples
    else:
        # Choose a random transition
        transition = random.choice(node_data["transitions"])
        potion = transition["potion_color"]
        next_node_id = transition["next_node_str"]
        if next_node_id not in graph: return None # Should ideally not happen with valid graph
        stone_state_2 = get_stone_description(graph[next_node_id])
        sample_str = f"{stone_state_1} {potion} -> {stone_state_2}"
        sample_info = {
            "start_node": node_id,
            "end_node": next_node_id,
            "potions": [potion],
            "path_nodes": [node_id, next_node_id]
        }
        return sample_str, sample_info


def generate_multi_step_sample(
    graph: Dict, 
    start_node_id: str, 
    num_steps: int
) -> List[Tuple[str, Dict]]: # Return type changed to List
    """Generate all multi-step sample trajectories of a specific length from a start node."""
    all_trajectories = []
    if start_node_id not in graph:
        return [] # Start node not in graph
        
    initial_stone_state_text = get_stone_description(graph[start_node_id])

    # Stack for DFS: (current_node_id, list_of_nodes_in_current_path, list_of_potions_in_current_path, current_step_count)
    stack = [(start_node_id, [start_node_id], [], 0)]

    while stack:
        curr_id, path_nodes, potions, steps_taken = stack.pop()

        if steps_taken == num_steps:
            # Path of desired length found
            if curr_id not in graph: # Should be caught by transition check, but as a safeguard
                continue
            
            final_stone_state_text = get_stone_description(graph[curr_id])
            sample_str = f"{initial_stone_state_text} {' '.join(potions)} -> {final_stone_state_text}"
            sample_info = {
                "start_node": start_node_id, # The original start_node_id for this multi-step trajectory
                "end_node": curr_id,         # The end node of this specific path
                "potions": potions,
                "path_nodes": path_nodes     # Full list of nodes in this path
            }
            all_trajectories.append((sample_str, sample_info))
            continue # Found a complete path of num_steps, continue DFS for other paths

        # If steps_taken < num_steps, explore further
        if curr_id not in graph or not graph[curr_id].get("transitions"):
            continue # Node not in graph or no outgoing transitions

        node_data = graph[curr_id]
        
        for transition in node_data["transitions"]:
            next_node_id = transition["next_node_str"]
            
            # Explicitly prevent the path from immediately reversing to the previous node
            # path_nodes[-1] is the current node (curr_id), path_nodes[-2] is the node before it.
            if len(path_nodes) > 1 and next_node_id == path_nodes[-2]:
                continue

            # Prevent cycles within the current path being built (original check)
            # This original check would also catch the immediate reversal if the explicit check above wasn't present.
            if next_node_id in path_nodes:
                continue
            
            # Ensure the next node exists in the graph before proceeding
            if next_node_id not in graph:
                continue

            new_path_nodes = path_nodes + [next_node_id]
            new_potions = potions + [transition["potion_color"]]
            stack.append((next_node_id, new_path_nodes, new_potions, steps_taken + 1))
            
    return all_trajectories


def is_reverse_trajectory(sample1: Dict, sample2: Dict) -> bool:
    """
    Check if sample2 is a reverse of sample1.
    A reverse trajectory has:
    - sample1's end_node as sample2's start_node
    - sample1's start_node as sample2's end_node
    - reversed sequence of potions
    """
    # For single-step trajectories, we can do a simple check
    if len(sample1["potions"]) == 1 and len(sample2["potions"]) == 1:
        return (
            sample1["start_node"] == sample2["end_node"] and
            sample1["end_node"] == sample2["start_node"]
        )
    
    # For multi-step trajectories, it's more complex as we need to check
    # if there's any path from end_node to start_node that's a reverse
    # of the original path
    return (
        sample1["start_node"] == sample2["end_node"] and sample1["end_node"] == sample2["start_node"]
        and sample1["potions"] == sample2["potions"][::-1]  # Check if potions are reversed
        # NOTE: the reverse would actually never happen because the colors always paired together.
    )


def get_color_pairs(pairing_index: int):
    pairings = [
        ['RED', 'GREEN', 'ORANGE', 'YELLOW', 'PINK', 'CYAN'],
        ['RED', 'GREEN', 'ORANGE', 'PINK', 'YELLOW', 'CYAN'],
        ['RED', 'GREEN', 'ORANGE', 'CYAN', 'YELLOW', 'PINK'],
        ['RED', 'ORANGE', 'GREEN', 'YELLOW', 'PINK', 'CYAN'],
        ['RED', 'ORANGE', 'GREEN', 'PINK', 'YELLOW', 'CYAN'],
        ['RED', 'ORANGE', 'GREEN', 'CYAN', 'YELLOW', 'PINK'],
        ['RED', 'YELLOW', 'GREEN', 'ORANGE', 'PINK', 'CYAN'],
        ['RED', 'YELLOW', 'GREEN', 'PINK', 'ORANGE', 'CYAN'],
        ['RED', 'YELLOW', 'GREEN', 'CYAN', 'ORANGE', 'PINK'],
        ['RED', 'PINK', 'GREEN', 'ORANGE', 'YELLOW', 'CYAN'],
        ['RED', 'PINK', 'GREEN', 'YELLOW', 'ORANGE', 'CYAN'],
        ['RED', 'PINK', 'GREEN', 'CYAN', 'ORANGE', 'YELLOW'],
        ['RED', 'CYAN', 'GREEN', 'ORANGE', 'YELLOW', 'PINK'],
        ['RED', 'CYAN', 'GREEN', 'YELLOW', 'ORANGE', 'PINK'],
        ['RED', 'CYAN', 'GREEN', 'PINK', 'ORANGE', 'YELLOW'],
    ]
    if pairing_index < 0 or pairing_index >= len(pairings):
        raise ValueError(f"Invalid pairing index {pairing_index}")
    flat = pairings[pairing_index]
    return [(flat[0], flat[1]), (flat[2], flat[3]), (flat[4], flat[5])]

def generate_held_out_color_pair_data(graph: Dict, num_held_out_edges, pairing_index=0, seed=0) -> Dict[str, Any]:
    """
    Generates a support and query set by holding out one pair of colors.
    The support set contains all transitions for other color pairs, plus 'num_held_out_edges'
    example transition from the held-out pair. The query set contains the
    remaining transitions for the held-out pair.
    """
    # Define the color pairs based on the index.
    color_pairs = get_color_pairs(pairing_index)
    
    # 1. Select one color pair to hold out
    if pairing_index != 0:
        from src.data.enhanced_chemistry_generator import get_pairing_mapping
        d1_map = get_pairing_mapping(0)
        d2_map = get_pairing_mapping(pairing_index)
        axis_changed = []
        for c in d2_map:
            if d1_map.index(c) // 2 != d2_map.index(c) // 2:
                axis_changed.append(c)
        if len(axis_changed) == 2:
            held_out_pair = tuple(axis_changed)
        else:
            held_out_pair = random.choice(color_pairs)
    else:
        held_out_pair = random.choice(color_pairs)
        
    support_colors = [color for pair in color_pairs for color in pair if color not in held_out_pair]
    
    # print(f"Holding out color pair: {held_out_pair}")

    # 2. Find all transitions for the held-out pair
    held_out_transitions = []
    support_transitions = []

    for node_id, node_data in graph.items():
        if not node_data.get("transitions"):
            continue
        for transition in node_data["transitions"]:
            potion = transition["potion_color"]
            next_node_id = transition["next_node_str"]
            if next_node_id not in graph:
                continue
            
            start_desc = get_stone_description(graph[node_id])
            end_desc = get_stone_description(graph[next_node_id])
            sample_str = f"{start_desc} {potion} -> {end_desc}"
            sample_info = {
                "start_node": node_id, "end_node": next_node_id, "potions": [potion]
            }

            if potion in held_out_pair:
                held_out_transitions.append((sample_str, sample_info)) # This stores the transitions FOR EACH color in the held-out pair
            else:
                support_transitions.append((sample_str, sample_info))

    # Group held-out transitions by the pair of stones they connect
    held_out_stone_pairs = {}
    for s_str, s_info in held_out_transitions:
        # Create a key that preserves the direction of the transition
        pair_key = tuple(sorted((s_info["start_node"], s_info["end_node"])))
        if pair_key not in held_out_stone_pairs:
            held_out_stone_pairs[pair_key] = []
        held_out_stone_pairs[pair_key].append((s_str, s_info))

    # 3. Randomly select one stone pair from the held-out set to add to support
    held_out_pair_keys = list(held_out_stone_pairs.keys())
    random.shuffle(held_out_pair_keys)
    
    if not held_out_pair_keys:
        print("Warning: No transitions found for the held-out color pair.")
        return {"support": [], "query": []}
    
    
    if len(held_out_pair_keys) < num_held_out_edges:
        print(f"Warning: Only {len(held_out_pair_keys)} transitions found for the held-out pair, which is less than the requested {num_held_out_edges}.")
        num_held_out_edges = len(held_out_pair_keys)
        assert num_held_out_edges > 0, "No transitions available to hold out."
        print(f"Adjusting num_held_out_edges to {num_held_out_edges}.")
        print("This will result in unexpected behavior if the held-out pair has fewer transitions than requested.")
    # Get num_hled_out_edges transitions for the held-out pair
    # The following is a generic way to select the num_held_out_edges transitions for the held-out pair.
    support_example_keys = held_out_pair_keys[num_held_out_edges:] # Limit to the number of edges to hold out
    support_example_transitions = []
    for support_example_key in support_example_keys:
        support_example_transitions.extend(held_out_stone_pairs[support_example_key])
    
    support_transitions.extend(support_example_transitions)

    # Randomize the order of support transitions
    random.shuffle(support_transitions)

    # 4. The remaining held-out transitions form the query set
    held_out_pair_keys = held_out_pair_keys[:num_held_out_edges] # Limit to the number of edges to hold out
    query_transitions = []
    for key in held_out_pair_keys:
        query_transitions.extend(held_out_stone_pairs[key])

    # Finalize support and query sets
    support_samples = [s[0] for s in support_transitions]
    query_samples = [q[0] for q in query_transitions]
    
    
    # Check for overlap between support and query samples
    support_set = set(support_samples)
    query_set = set(query_samples)
    overlap = support_set.intersection(query_set)
    if overlap or len(overlap) > 0:
        print(f"Warning: Found {len(overlap)} overlapping samples between support and query sets. This should not happen in a well-formed graph.")
        print(f"Overlapping samples: {overlap}")
        assert False, "Overlap detected between support and query sets."
    # To maintain consistency with the other function's return type
    return {
        "support": support_samples,
        "query": query_samples,
        "support_num_generated": len(support_samples),
        "query_num_generated": len(query_samples),
        "support_samples_info": [s[1] for s in support_transitions],
        "query_samples_info": [q[1] for q in query_transitions],
        "held_out_pair": held_out_pair
    }


def get_non_complementary_color_pairs(pairing_index: int = 0) -> List[Tuple[str, str]]:
    """
    Returns all 12 valid pairs of potion colors that do NOT belong to the same axis.
    """
    color_pairs = get_color_pairs(pairing_index)
    non_comp = []
    axis_pairs = [(0, 1), (0, 2), (1, 2)]
    for a1, a2 in axis_pairs:
        for c1 in color_pairs[a1]:
            for c2 in color_pairs[a2]:
                pair = tuple(sorted([c1, c2]))
                if pair not in non_comp:
                    non_comp.append(pair)
    return sorted(non_comp)


def get_held_out_colors_for_episode(episode_id: str, seed: int = 0, pairing_index: int = 0) -> Tuple[str, str]:
    """
    Deterministically select a pair of non-complementary potion colors for a given episode.
    Uses md5 hashing of (seed, episode_id) for process-independent reproducibility.
    """
    non_comp_pairs = get_non_complementary_color_pairs(pairing_index)
    key = f"{seed}_{episode_id}".encode('utf-8')
    hash_int = int(hashlib.md5(key).hexdigest(), 16)
    idx = hash_int % len(non_comp_pairs)
    return non_comp_pairs[idx]


def generate_half_edge_held_out_data(
    graph: Dict,
    episode_id: str = "0",
    seed: int = 0,
    stage: str = "",
    pairing_index: int = 0,
    held_out_colors: Optional[Tuple[str, ...]] = None
) -> Dict[str, Any]:
    """
    True Half-Edge Data Generator:
    Withholds half of each complementary potion pair across all 3 axes.
    The 6 potions are partitioned into 3 pairs: (p0_a, p0_b), (p1_a, p1_b), (p2_a, p2_b).
    For each pair, one color is assigned to support (1 direction per axis, 12 transitions),
    and the complementary color is assigned to query (reverse direction per axis, 12 transitions).
    
    The support vs query direction for each pair is deterministically chosen per episode 
    via hashing of (seed, episode_id), ensuring 50/50 balance across episodes.
    """
    color_pairs = get_color_pairs(pairing_index)
    
    if held_out_colors is not None:
        query_colors_set = set(held_out_colors)
        all_colors = {c for pair in color_pairs for c in pair}
        support_colors_set = all_colors - query_colors_set
    else:
        key = f"{seed}_{episode_id}".encode('utf-8')
        hash_int = int(hashlib.md5(key).hexdigest(), 16)
        
        support_colors_set = set()
        query_colors_set = set()
        for k, (ca, cb) in enumerate(color_pairs):
            bit = (hash_int >> k) & 1
            if bit == 0:
                support_colors_set.add(ca)
                query_colors_set.add(cb)
            else:
                support_colors_set.add(cb)
                query_colors_set.add(ca)

    support_transitions, query_transitions = [], []

    for node_id, node_data in graph.items():
        if not node_data.get("transitions"):
            continue
        for transition in node_data["transitions"]:
            potion = transition["potion_color"]
            next_node_id = transition["next_node_str"]
            if next_node_id not in graph:
                continue

            start_desc = get_stone_description(graph[node_id])
            end_desc = get_stone_description(graph[next_node_id])
            sample_str = f"{start_desc} {potion} -> {end_desc}"
            sample_info = {
                "start_node": node_id,
                "end_node": next_node_id,
                "potions": [potion],
                "original_potion": potion
            }
            if potion in support_colors_set:
                support_transitions.append((sample_str, sample_info))
            elif potion in query_colors_set:
                query_transitions.append((sample_str, sample_info))

    # Assert every held-out query has its inverse edge present in support
    support_edge_set = {(info["start_node"], info["end_node"]) for _, info in support_transitions}
    missing_inverses = [
        (info["start_node"], info["end_node"])
        for _, info in query_transitions
        if (info["end_node"], info["start_node"]) not in support_edge_set
    ]
    assert not missing_inverses, (
        f"{len(missing_inverses)} held-out query edges have no inverse edge in support "
        f"(graph not complete?): {missing_inverses[:5]}"
    )

    support_samples = [s for s, _ in support_transitions]
    query_samples = [q for q, _ in query_transitions]
    overlap = set(support_samples).intersection(set(query_samples))
    assert not overlap, f"Found {len(overlap)} overlapping samples between support and query!"

    random.shuffle(support_transitions)
    random.shuffle(query_transitions)
    return {
        "support": support_samples,
        "query":   query_samples,
        "support_num_generated": len(support_transitions),
        "query_num_generated": len(query_transitions),
        "support_samples_info": [i for _, i in support_transitions],
        "query_samples_info":   [i for _, i in query_transitions],
        "support_colors": sorted(list(support_colors_set)),
        "held_out_colors": sorted(list(query_colors_set)),
        "stage": stage,
        "pairing_index": pairing_index,
        "episode_id": episode_id
    }



def _round_robin_select_by_end_state(
    trajectories: List[Tuple[str, Dict]],
    quota: int,
) -> List[Tuple[str, Dict]]:
    """Select up to `quota` trajectories from a single start node's trajectory list,
    round-robining across end-state groups (shuffled within and across groups) so the
    selection is stratified by end state rather than biased toward whichever end state
    happens to have the most paths."""
    trajectories_by_end_state: Dict[str, List[Tuple[str, Dict]]] = {}
    for s_str, s_info in trajectories:
        trajectories_by_end_state.setdefault(s_info["end_node"], []).append((s_str, s_info))

    for group in trajectories_by_end_state.values():
        random.shuffle(group)

    end_states = list(trajectories_by_end_state.keys())
    random.shuffle(end_states)

    selected: List[Tuple[str, Dict]] = []
    idx = 0
    while len(selected) < quota and end_states:
        current_end_state = end_states[idx % len(end_states)]
        group = trajectories_by_end_state[current_end_state]
        if not group:
            end_states.remove(current_end_state)
            if end_states and idx >= len(end_states):
                idx = 0
            continue
        selected.append(group.pop())
        idx += 1

    return selected


def generate_support_and_query_examples(
    graph: Dict,
    num_samples: int,
    support_hop_length: int = 1,
    query_hop_length: int = 1,
    shuffle_support: bool = False,
    max_queries_per_start_node: int = 10000,
    support_samples_per_start_node: Optional[int] = None,

) -> Dict[str, Any]:  # Corrected return type hint
    """Generate a set of random samples from a single episode's chemistry graph."""
    samples = []
    samples_info = []
    generated_samples = set()  # Tracks unique sample strings for support

    query_samples = []
    query_samples_info = []
    query_generated_samples = set()  # Tracks unique sample strings for query

    # Track coverage: which nodes have appeared as start nodes in support
    support_start_nodes: Set[str] = set()

    node_ids_available = list(graph.keys())
    random.shuffle(node_ids_available) # Shuffle the nodes to ensure randomness.

    # Phase 1: collect support first (exhaustive per node, uniqueness-checked)
    for start_node_id in node_ids_available:
        if not graph.get(start_node_id) or not graph[start_node_id].get("transitions"):
            print(f"Skipping node {start_node_id} as it has no transitions.")
            continue

        potential_support_trajectories = []
        if support_hop_length == 1:
            potential_support_trajectories = generate_single_step_sample(
                graph, start_node_id, generate_all_edges=True
            )
        else:
            potential_support_trajectories = generate_multi_step_sample(
                graph, start_node_id, support_hop_length
            )

        random.shuffle(potential_support_trajectories)

        if support_samples_per_start_node is None:
            candidate_trajectories = potential_support_trajectories
        else:
            candidate_trajectories = _round_robin_select_by_end_state(
                potential_support_trajectories, support_samples_per_start_node
            )

        for s_str, s_info in candidate_trajectories:
            if len(samples) >= num_samples:
                print("This condition is not supposed to be true but it happened here so might be worth investigating.")
                break

            if s_str in generated_samples:
                continue



            samples.append(s_str)
            samples_info.append(s_info)
            generated_samples.add(s_str)

            # Record the start node encountered in support
            support_start_nodes.add(s_info["start_node"])


    # Shuffle support samples if requested (for decompositional tasks)
    if shuffle_support:
        random.shuffle(samples)

    # Phase 2: collect queries with balanced sampling per start node
    is_decompositional_1hop = (support_hop_length > query_hop_length and query_hop_length == 1)

    # Group potential queries by start node first
    queries_by_start_node = {}
    for start_node_id in node_ids_available:
        if not graph.get(start_node_id) or not graph[start_node_id].get("transitions"):
            continue

        potential_query_trajectories = []
        if query_hop_length == 1:
            potential_query_trajectories = generate_single_step_sample(
                graph, start_node_id, generate_all_edges=True
            )
        else:
            potential_query_trajectories = generate_multi_step_sample(
                graph, start_node_id, query_hop_length
            )

        random.shuffle(potential_query_trajectories)
        queries_by_start_node[start_node_id] = potential_query_trajectories

    # Now sample queries with appropriate strategy based on task type.
    # For compositional tasks with multi-hop queries (support_hop=1, query_hop>1):
    # Use stratified sampling by end state to ensure diverse end states
    if support_hop_length == 1 and query_hop_length > 1:
        print(f"Using stratified sampling by end state for compositional task (support_hop={support_hop_length}, query_hop={query_hop_length})")
        
        for start_node_id, trajectories in queries_by_start_node.items():
            # Group trajectories by their end stone state
            trajectories_by_end_state = {}
            for q_str, q_info in trajectories:
                end_node = q_info["end_node"]
                if end_node not in trajectories_by_end_state:
                    trajectories_by_end_state[end_node] = []
                trajectories_by_end_state[end_node].append((q_str, q_info))
            
            # Get unique end states
            unique_end_states = list(trajectories_by_end_state.keys())
            random.shuffle(unique_end_states)  # Randomize order of end states
            
            count_for_this_node = 0
            
            # Strategy: Round-robin selection from each unique end state
            # This ensures maximum diversity of end states
            end_state_idx = 0
            attempts = 0
            max_attempts = len(trajectories) * 2  # Prevent infinite loops
            
            while count_for_this_node < max_queries_per_start_node and attempts < max_attempts:
                attempts += 1
                
                if len(query_samples) >= num_samples: # Ideally, num_samples should be a very high number.
                    print("Maximum number of query samples reached. This should not happen here but it did, so might be worth investigating.")
                    break
                
                # If we've exhausted all end states, break
                if not unique_end_states:
                    break
                
                # Get the next end state in round-robin fashion
                current_end_state = unique_end_states[end_state_idx % len(unique_end_states)]
                
                # Get samples for this end state
                available_samples = trajectories_by_end_state[current_end_state]
                
                # Try to find a valid sample for this end state
                found_valid_sample = False
                for q_str, q_info in available_samples:
                    # Uniqueness checks
                    if query_hop_length == 1:
                        is_duplicate = (q_str in query_generated_samples)
                    else:
                        is_duplicate = (q_str in generated_samples) or (q_str in query_generated_samples)

                    if is_duplicate:
                        continue

                    # Strict validity for decompositional 1-hop
                    if is_decompositional_1hop:
                        # NOTE: For complete graphs, the following if condition is always true.
                        q_start = q_info["start_node"]
                        q_end = q_info["end_node"]
                        if not (q_start in support_start_nodes and q_end in support_start_nodes):
                            assert False, "This condition is supposed to be always true for complete graphs."

                    # Valid sample found!
                    query_samples.append(q_str)
                    query_samples_info.append(q_info)
                    query_generated_samples.add(q_str)
                    count_for_this_node += 1
                    found_valid_sample = True
                    
                    # Remove this sample from the available pool
                    trajectories_by_end_state[current_end_state].remove((q_str, q_info))
                    break
                
                # If no valid sample found for this end state or it's exhausted, remove it
                if not found_valid_sample or not trajectories_by_end_state[current_end_state]:
                    unique_end_states.remove(current_end_state)
                    # Adjust index if needed
                    if unique_end_states and end_state_idx >= len(unique_end_states):
                        end_state_idx = 0
                else:
                    # Move to next end state in round-robin. If everything is okay.
                    end_state_idx += 1
            
            # If we still haven't reached max_queries_per_start_node, fill with remaining samples
            # (edge case: when many duplicates exist and unique end states exhausted)
            if count_for_this_node < max_queries_per_start_node and unique_end_states:
                print("Filling remaining query slots with available samples from the most populous end state.")
                # Find the end state with most remaining samples
                max_remaining = max(
                    (len(trajectories_by_end_state[es]), es) 
                    for es in unique_end_states
                )
                most_populous_end_state = max_remaining[1]
                
                for q_str, q_info in trajectories_by_end_state[most_populous_end_state]:
                    if count_for_this_node >= max_queries_per_start_node:
                        break
                    if len(query_samples) >= num_samples:
                        break
                    
                    # Same validation as before
                    if query_hop_length == 1:
                        is_duplicate = (q_str in query_generated_samples)
                    else:
                        is_duplicate = (q_str in generated_samples) or (q_str in query_generated_samples)

                    if is_duplicate:
                        continue

                    if is_decompositional_1hop:
                        q_start = q_info["start_node"]
                        q_end = q_info["end_node"]
                        if not (q_start in support_start_nodes and q_end in support_start_nodes):
                            continue

                    query_samples.append(q_str)
                    query_samples_info.append(q_info)
                    query_generated_samples.add(q_str)
                    count_for_this_node += 1

    else:
        print(f"Using simple balanced sampling for task (support_hop={support_hop_length}, query_hop={query_hop_length})")
        # NOTE: This is the setting where we just select the 'first' 'max_queries_per_start_node' samples
        # without grouping by end state. This means that the selection of samples is not balanced.
        for start_node_id, trajectories in queries_by_start_node.items():
            count_for_this_node = 0
            
            for q_str, q_info in trajectories:
                if count_for_this_node >= max_queries_per_start_node:
                    break
                if len(query_samples) >= num_samples:
                    break

                # Uniqueness checks
                if query_hop_length == 1:
                    is_duplicate = (q_str in query_generated_samples)
                else:
                    is_duplicate = (q_str in generated_samples) or (q_str in query_generated_samples)

                if is_duplicate:
                    continue

                # Strict validity for decompositional 1-hop
                if is_decompositional_1hop:
                    q_start = q_info["start_node"]
                    q_end = q_info["end_node"]
                    if not (q_start in support_start_nodes and q_end in support_start_nodes):
                        continue

                query_samples.append(q_str)
                query_samples_info.append(q_info)
                query_generated_samples.add(q_str)
                count_for_this_node += 1
                
        # Print the total number of query samples generated for each start node
        print("Total query samples generated:", len(query_samples)) # should be 24 for a single chemistry.

    all_samples_data = {
        "support": samples,
        "query": query_samples,
        "support_num_generated": len(samples),
        "query_num_generated": len(query_samples),
        "support_samples_info": samples_info,
        "query_samples_info": query_samples_info,
    }
    return all_samples_data


def calculate_max_unique_samples(graph: Dict, max_steps: int) -> int:
    """
    Calculate the theoretical maximum number of unique samples possible with this graph.
    This is a simplified calculation and the actual number might be lower due to path constraints.
    """
    num_nodes = len(graph)
    max_transitions_per_node = max(len(node_data["transitions"]) for node_data in graph.values())
    
    # For single-step samples
    single_step_max = sum(len(node_data["transitions"]) for node_data in graph.values())
    
    # For multi-step samples (rough estimation)
    multi_step_estimate = 0
    for steps in range(max_steps, max_steps + 1):
        # This is a simplified upper bound estimation
        multi_step_estimate += num_nodes * (max_transitions_per_node ** steps)
    
    return single_step_max + multi_step_estimate


def main():
    parser = argparse.ArgumentParser(description="Generate samples from chemistry graph")
    # parser.add_argument("--input", default="/home/rsaha/projects/dm_alchemy/src/data/deterministic_chemistries_167424_80_unique_stones_aligned_stone.json.gz",
    #                     help="Path to the chemistry graph JSON file")
    parser.add_argument("--input",
                        # default="/home/rsaha/projects/dm_alchemy/src/data/enhanced_chemistries_with_transitions.pkl",
                        default="/home/rsaha/projects/def-afyshe-ab/rsaha/dm_alchemy/src/data/chemistry_pickles/original_reward_mapping_potion_remaps/potion_remapping_0_original_reward_remapping_with_transitions.pkl"
                        ) # Enhanced chemistries contain the transitions that are unique in nature (all the chemistries are being operated on the perceived chemistry). Index 0 matches the potion pairing used by the paper's baseline composition checkpoints (RED/GREEN, ORANGE/YELLOW, PINK/CYAN).
    parser.add_argument("--output", default="chemistry_samples_167424_80_unique_stones.json",
                        help="Output JSON file path for generated samples")
    parser.add_argument("--samples_per_episode", type=int, default=10000,
                        help="Number of samples to generate for each episode")
    parser.add_argument("--support_samples_per_start_node", type=int, default=None,
                        help="If set, sample exactly this many support trajectories per start node "
                             "(stratified by end state). Default None = full enumeration (current behaviour).")
    parser.add_argument("--support_steps", type=int, default=2,
                        help="Minimum number of transformation steps in each sample")
    parser.add_argument("--query_steps", type=int, default=1,
                        help="Maximum number of transformation steps in each sample")
    
    parser.add_argument("--shuffle_support", action="store_true",
                        help="Extra shuffle the support samples for decompositional tasks", default=False)
    # parser.add_argument("--seed", type=int, default=0,
    #                     help="Random seed for reproducibility")
    parser.add_argument("--create_val_from_train", action="store_true",
                        help="Create a validation set from the training set", default=False)
    parser.add_argument("--process_complete_graph_only", action="store_true",
                        help="Process the complete graphs only", default=True)
    parser.add_argument("--output_dir", type=str, 
                        # default="src/data/complete_graph_generated_data_enhanced_qnodes_in_snodes",
        # "--output_dir", default="src/data/complete_graph_composition_fully_shuffled_balanced_grouped_by_unique_end_state_generated_data",
                        default='src/data/baseline_normalized_held_out_subset_of_original',
                        help="Directory to save the output files. Default is current directory.") # held_out_exps_generated_data_enhanced, generated_data_enhanced_qnodes_in_snodes_complete_graphs_only
    
    # Add a new argument for your experiment
    parser.add_argument("--held_out_color_exp", action="store_true",
                        help="Generate data for the held-out color pair experiment.", default=False)
    parser.add_argument("--potion_pairing_index", type=int, default=0,
                        help="Index (0-14) representing the permutation of potion color pairings.")
    parser.add_argument("--num_held_out_edges", type=int, default=4,
                        help="Number of edges to hold out for the held-out color pair experiment. Default is 4. Ignored if --held_out_color_exp is not set.")
    parser.add_argument("--regenerate_matched_held_out", action="store_true", default=False,
                        help="Regenerate the held-out color pair transitions even when matching episodes from target JSONs, instead of reconstructing original paths.")
    parser.add_argument("--half_edge_held_out_exp", action="store_true", default=False,
                        help="Generate data for the per-chemistry half-edge held-out experiment: "
                             "deterministically selects a non-complementary pair of potion colors per chemistry.")
    parser.add_argument("--half_edge_dataset_stage", type=str, default="", choices=["", "D1", "D2", "d1", "d2"],
                        help="Optional stage tag for half-edge dataset: 'D1', 'D2', or empty default.")

    parser.add_argument("--max_queries_per_start_node", type=int, default=10000,
                        help="Maximum number of query samples to generate per start node. Default is 6.")
    
    # Reward normalization ablation
    parser.add_argument("--normalize_reward", action="store_true", default=False,
                        help="Normalize reward values BEFORE splitting into train/val to prevent data leakage. "
                             "When enabled: normalizes rewards -> deduplicates identical chemistries -> splits -> generates samples.")
    parser.add_argument("--normalized_reward_value", type=int, default=-3,
                        help="The constant reward value to use when --normalize_reward is enabled. Default is -3.")
    
    # Reward randomization ablation
    parser.add_argument("--randomize_reward", action="store_true", default=False,
                        help="Randomly permute reward values across stones within each chemistry BEFORE splitting. "
                             "Breaks the latent structure's reward assignment while preserving the reward distribution. "
                             "Mutually exclusive with --normalize_reward.")

    parser.add_argument("--match_train_json", type=str, default=None,
                        help="Path to an existing train JSON.")
    parser.add_argument("--match_val_json", type=str, default=None,
                        help="Path to an existing val JSON.")

    parser.add_argument("--subset_episodes", type=int, default=None,
                        help="Randomly subsample the total number of episodes to this exact number BEFORE train/val split. Useful for creating reduced dataset size baselines.")

    args = parser.parse_args()
    
    # Validate mutually exclusive flags
    if args.normalize_reward and args.randomize_reward:
        parser.error("--normalize_reward and --randomize_reward are mutually exclusive. Use one or the other.")
    
    output_file = args.output
    
    # Set random seed for reproducibility
    
    # Load chemistry graph with multiple episodes
    print(f"Loading chemistry graph from {args.input}...")
    chemistry_graphs = load_chemistry_graph(args.input)
    num_episodes = len(chemistry_graphs)
    print(f"Loaded data for {num_episodes} episodes")

    target_data = {'episodes': {}}
    if args.match_train_json or args.match_val_json:
        print(f"\n{'='*60}")
        print(f"MATCHING EPISODES FROM TRAIN/VAL JSON")
        target_episodes = set()
        
        if args.match_train_json:
            print(f"Loading train target episodes from: {args.match_train_json}")
            with open(args.match_train_json, 'r') as f:
                train_target_data = json.load(f)
            train_target_eps = set(train_target_data.get('episodes', {}).keys())
            target_episodes.update(train_target_eps)
            target_data['episodes'].update(train_target_data.get('episodes', {}))
            print(f"Found {len(train_target_eps)} target train episodes")
            
        if args.match_val_json:
            print(f"Loading val target episodes from: {args.match_val_json}")
            with open(args.match_val_json, 'r') as f:
                val_target_data = json.load(f)
            val_target_eps = set(val_target_data.get('episodes', {}).keys())
            target_episodes.update(val_target_eps)
            target_data['episodes'].update(val_target_data.get('episodes', {}))
            print(f"Found {len(val_target_eps)} target val episodes")
        
        # Filter chemistry_graphs to only those in the target set
        chemistry_graphs = {ep_id: ep_data for ep_id, ep_data in chemistry_graphs.items() if ep_id in target_episodes or ep_id == '_metadata'}
        num_episodes = len(chemistry_graphs) - (1 if '_metadata' in chemistry_graphs else 0)
        print(f"Filtered down to exactly {num_episodes} matching total episodes")
        print(f"{'='*60}\n")
    
    # --- Reward normalization ablation: normalize and deduplicate BEFORE splitting ---
    if args.normalize_reward:
        print(f"\n{'='*60}")
        print(f"REWARD NORMALIZATION ABLATION ENABLED")
        print(f"Normalizing all reward values to: {args.normalized_reward_value}")
        print(f"{'='*60}")
        
        # Step 1: Filter to complete graphs only (since all experiments use complete graphs)
        if args.process_complete_graph_only:
            original_count = len(chemistry_graphs)
            chemistry_graphs = {
                ep_id: ep_data for ep_id, ep_data in chemistry_graphs.items()
                if ep_id != '_metadata' and ep_data.get('is_complete', False)
            }
            print(f"Filtered to complete graphs: {original_count} -> {len(chemistry_graphs)}")
        
        # Step 2: Normalize reward values in every chemistry graph
        for ep_id in chemistry_graphs:
            if ep_id == '_metadata':
                continue
            chemistry_graphs[ep_id]['graph'] = normalize_chemistry_graph(
                chemistry_graphs[ep_id]['graph'], args.normalized_reward_value
            )
        print(f"Normalized reward values in {len(chemistry_graphs)} chemistry graphs")
        
        # Step 3: Deduplicate chemistries by canonical transition key
        canonical_to_episodes = {}  # canonical_key -> first episode_id that has this key
        duplicate_count = 0
        for ep_id, ep_data in chemistry_graphs.items():
            if ep_id == '_metadata':
                continue
            canonical_key = chemistry_to_canonical_key(ep_data['graph'])
            if canonical_key not in canonical_to_episodes:
                canonical_to_episodes[canonical_key] = ep_id
            else:
                duplicate_count += 1
        
        # Keep only unique chemistries (first representative per canonical key)
        unique_episode_ids = set(canonical_to_episodes.values())
        chemistry_graphs = {ep_id: chemistry_graphs[ep_id] for ep_id in unique_episode_ids}
        
        print(f"Deduplication: removed {duplicate_count} duplicate chemistries")
        print(f"Unique chemistries after normalization: {len(chemistry_graphs)}")
        num_episodes = len(chemistry_graphs)
        print(f"{'='*60}\n")
    
    # --- Reward randomization ablation: randomize and deduplicate BEFORE splitting ---
    if args.randomize_reward:
        print(f"\n{'='*60}")
        print(f"REWARD RANDOMIZATION ABLATION ENABLED")
        print(f"Randomly permuting reward values within each chemistry")
        print(f"{'='*60}")
        
        # Step 1: Filter to complete graphs only (since all experiments use complete graphs)
        if args.process_complete_graph_only:
            original_count = len(chemistry_graphs)
            chemistry_graphs = {
                ep_id: ep_data for ep_id, ep_data in chemistry_graphs.items()
                if ep_id != '_metadata' and ep_data.get('is_complete', False)
            }
            print(f"Filtered to complete graphs: {original_count} -> {len(chemistry_graphs)}")
        
        # Step 2: Set seed for reproducibility and randomize reward values
        # Use a fixed seed (42) for the randomization step so it's reproducible
        # regardless of the per-run seed used for the train/val split.
        randomization_rng = random.Random(42)
        for ep_id in chemistry_graphs:
            if ep_id == '_metadata':
                continue
            # Use the dedicated RNG for reproducible randomization
            node_ids = list(chemistry_graphs[ep_id]['graph'].keys())
            rewards = [
                extract_reward_from_description(
                    chemistry_graphs[ep_id]['graph'][nid].get('current_stone_description', '')
                )
                for nid in node_ids
            ]
            randomization_rng.shuffle(rewards)
            new_graph = {}
            for i, nid in enumerate(node_ids):
                new_node_data = dict(chemistry_graphs[ep_id]['graph'][nid])
                if 'current_stone_description' in new_node_data:
                    new_node_data['current_stone_description'] = set_reward_in_description(
                        new_node_data['current_stone_description'], rewards[i]
                    )
                else:
                    raise ValueError(f"Node {nid} does not have a stone description.")
                new_graph[nid] = new_node_data
            chemistry_graphs[ep_id]['graph'] = new_graph
        print(f"Randomized reward values in {len(chemistry_graphs)} chemistry graphs")
        
        # Step 3: Deduplicate chemistries by canonical transition key
        canonical_to_episodes = {}
        duplicate_count = 0
        for ep_id, ep_data in chemistry_graphs.items():
            if ep_id == '_metadata':
                continue
            canonical_key = chemistry_to_canonical_key(ep_data['graph'])
            if canonical_key not in canonical_to_episodes:
                canonical_to_episodes[canonical_key] = ep_id
            else:
                duplicate_count += 1
        
        unique_episode_ids = set(canonical_to_episodes.values())
        chemistry_graphs = {ep_id: chemistry_graphs[ep_id] for ep_id in unique_episode_ids}
        
        print(f"Deduplication: removed {duplicate_count} duplicate chemistries")
        print(f"Unique chemistries after randomization: {len(chemistry_graphs)}")
        num_episodes = len(chemistry_graphs)
        print(f"{'='*60}\n")
    
    # seeds = [0, 1, 2, 3, 4]
    # seeds = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    # seeds = [21, 22, 23, 24, 25, 26, 27, 28, 29, 30]
    # seeds = [0, 16, 29]
    seeds = [0]
    for seed in seeds:
        print("Using seed:", seed)
    
        random.seed(seed)

        # Make a local copy of chemistry_graphs to not mutate across seeds
        current_chemistry_graphs = dict(chemistry_graphs)

        # Subsample episodes if requested
        if args.subset_episodes is not None and not (args.match_train_json or args.match_val_json):
            # Gather valid ones so we don't accidentally sample incomplete graphs 
            # if we are later going to filter incomplete graphs out.
            if args.process_complete_graph_only and not (args.normalize_reward or args.randomize_reward):
                available_eps = [
                    ep_id for ep_id, ep_data in current_chemistry_graphs.items()
                    if ep_id != '_metadata' and ep_data.get('is_complete', False)
                ]
            else:
                available_eps = [ep_id for ep_id in current_chemistry_graphs.keys() if ep_id != '_metadata']
                
            if len(available_eps) > args.subset_episodes:
                selected_eps = set(random.sample(available_eps, args.subset_episodes))
                if '_metadata' in current_chemistry_graphs:
                    selected_eps.add('_metadata')
                current_chemistry_graphs = {ep_id: ep_data for ep_id, ep_data in current_chemistry_graphs.items() if ep_id in selected_eps}
                print(f"Subsampled dataset to {args.subset_episodes} chemistries using seed {seed}.")
            else:
                print(f"Warning: Requested subset_episodes {args.subset_episodes} is >= available episodes {len(available_eps)}. Using all available.")

        # Update num_episodes for calculating train/val split size
        current_num_episodes = sum(1 for k in current_chemistry_graphs.keys() if k != '_metadata')

        # Split episodes into training and validation sets if requested
        if args.create_val_from_train or args.match_train_json or args.match_val_json:
            
            if args.match_train_json or args.match_val_json:
                # Use lists to preserve the exact ordering from the original JSON files
                train_episode_ids = list(train_target_eps) if args.match_train_json else []
                val_episode_ids = list(val_target_eps) if args.match_val_json else []
                if '_metadata' in current_chemistry_graphs:
                    train_episode_ids.append('_metadata')
                    val_episode_ids.append('_metadata')
                num_train_episodes = len(train_episode_ids) - (1 if '_metadata' in train_episode_ids else 0)
                num_val_episodes = len(val_episode_ids) - (1 if '_metadata' in val_episode_ids else 0)
            else:
                # Determine the number of episodes for validation (10%)
                num_val_episodes = max(1, int(current_num_episodes * 0.1))
                num_train_episodes = current_num_episodes - num_val_episodes
                
                print(f"Creating {num_train_episodes} training episodes and {num_val_episodes} validation episodes")
                
                # Randomly select episodes for validation
                episode_ids = [k for k in current_chemistry_graphs.keys() if k != '_metadata']
                episode_ids.sort()  # Sort to ensure deterministic split
                random.shuffle(episode_ids)
                val_episode_ids = set(episode_ids[:num_val_episodes])
                train_episode_ids = set(episode_ids[num_val_episodes:])
                
                if '_metadata' in current_chemistry_graphs:
                    train_episode_ids.add('_metadata')
                    val_episode_ids.add('_metadata')
                
            if args.match_train_json and target_data and 'episodes' in target_data:
                target_train_order = [k for k in target_data['episodes'].keys() if k != '_metadata']
                ordered_train_episode_ids = [k for k in target_train_order if k in train_episode_ids]
            else:
                ordered_train_episode_ids = sorted([k for k in train_episode_ids if k != '_metadata'])
            
            if args.match_val_json and target_data and 'episodes' in target_data:
                target_val_order = [k for k in target_data['episodes'].keys() if k != '_metadata']
                ordered_val_episode_ids = [k for k in target_val_order if k in val_episode_ids]
            else:
                ordered_val_episode_ids = sorted([k for k in val_episode_ids if k != '_metadata'])
            
            # Create separate dictionaries for training and validation
            train_graphs = {ep_id: current_chemistry_graphs[ep_id] for ep_id in ordered_train_episode_ids if ep_id in current_chemistry_graphs}
            val_graphs = {ep_id: current_chemistry_graphs[ep_id] for ep_id in ordered_val_episode_ids if ep_id in current_chemistry_graphs}
            
            # Output file names
            support_hop = args.support_steps
            query_hop = args.query_steps
            train_output_file = os.path.splitext(output_file)[0] + "_train_" + f"shop_{support_hop}_qhop_{query_hop}.json"
            # Validation output file
            val_output_file = os.path.splitext(output_file)[0] + "_val_" + f"shop_{support_hop}_qhop_{query_hop}.json"
            
            # Change prefix based on support and query steps.
            prefix = "compositional_" if args.support_steps <= args.query_steps else "decompositional_"
            
            # Add seed to the filename
            base_train = os.path.splitext(train_output_file)[0]
            ext_train = os.path.splitext(train_output_file)[1]
            
            if args.half_edge_held_out_exp:
                stage_tag = f"_{args.half_edge_dataset_stage.upper()}" if args.half_edge_dataset_stage else ""
                train_output_file = f"{base_train}_half_edge_held_out{stage_tag}_exp_seed_{seed}{ext_train}"
            elif args.held_out_color_exp:
                train_output_file = f"{base_train}_single_held_out_color_{args.num_held_out_edges}_edges_exp_seed_{seed}{ext_train}"
            else:
                train_output_file = f"{base_train}_seed_{seed}{ext_train}"
            
            if args.potion_pairing_index >= 0:
                train_output_file = train_output_file.replace(".json", f"_pairing_index_{args.potion_pairing_index}.json")
            
            base_val = os.path.splitext(val_output_file)[0]
            ext_val = os.path.splitext(val_output_file)[1]
            if args.half_edge_held_out_exp:
                stage_tag = f"_{args.half_edge_dataset_stage.upper()}" if args.half_edge_dataset_stage else ""
                val_output_file = f"{base_val}_half_edge_held_out{stage_tag}_exp_seed_{seed}{ext_val}"
            elif args.held_out_color_exp:
                val_output_file = f"{base_val}_single_held_out_color_{args.num_held_out_edges}_edges_exp_seed_{seed}{ext_val}"
            else:
                val_output_file = f"{base_val}_seed_{seed}{ext_val}"
            
            if args.potion_pairing_index >= 0:
                val_output_file = val_output_file.replace(".json", f"_pairing_index_{args.potion_pairing_index}.json")
            
            
            train_output_file, val_output_file = [os.path.join(os.path.dirname(f), prefix + os.path.basename(f)) for f in [train_output_file, val_output_file]]
            
            print(f"Creating separate training ({num_train_episodes} episodes) and validation ({num_val_episodes} episodes) sets")
            print(f"Training data will be saved to: {train_output_file}")
            print(f"Validation data will be saved to: {val_output_file}")
        else:
            # Use all episodes for training
            train_graphs = current_chemistry_graphs
            val_graphs = {}
            train_output_file = output_file
            
            # Change prefix and add hop information for single dataset case as well
            support_hop = args.support_steps
            query_hop = args.query_steps
            prefix = "compositional_" if args.support_steps <= args.query_steps else "decompositional_"
            train_output_file = os.path.splitext(output_file)[0] + f"_shop_{support_hop}_qhop_{query_hop}.json"
            
            if args.potion_pairing_index >= 0:
                train_output_file = train_output_file.replace(".json", f"_pairing_index_{args.potion_pairing_index}.json")
            
            train_output_file = os.path.join(os.path.dirname(train_output_file), prefix + os.path.basename(train_output_file))
            
        
        # Process training episodes
        if train_graphs:
            # Initialize output structure for training
            train_output_data = {
                "metadata": {
                    "num_episodes": len(train_graphs),
                    "samples_requested_per_episode": args.samples_per_episode,
                    "support-steps": args.support_steps,
                    "query-steps": args.query_steps,
                    "seed": seed,
                    "dataset_type": "train",
                    "reward_normalized": args.normalize_reward,
                    "normalized_reward_value": args.normalized_reward_value if args.normalize_reward else None,
                    "reward_randomized": args.randomize_reward,
                },
                "episodes": {}
            }
            
            # Process each training episode
            total_train_samples = 0
            print("\nProcessing training episodes...")
            complete_graph_train_count = sum(1 for ep in train_graphs.values() if ep.get("is_complete", False))
            print(f"Number of complete graphs in training set: {complete_graph_train_count} out of {len(train_graphs)}")
            
            for episode_id, episode_data in tqdm(train_graphs.items(), desc="Processing Training Episodes"):
                
                # Extract the graph for this episode
                
                # Continue only if the graph is complete. Each graph should have an 'is_complete' key.
                # Skip this check if normalize_reward or randomize_reward is enabled (already filtered above).
                if not (args.normalize_reward or args.randomize_reward) and args.process_complete_graph_only and not episode_data.get("is_complete", False):
                    # print(f"Skipping episode {episode_id} as it is not a complete graph.")
                    continue
                # print(f"Processing Training Episode {episode_id}...")
                # Extract the graph for this episode
                if not (episode_id == '_metadata'):
                    graph = episode_data["graph"]
                
                # Estimate maximum unique samples for this episode
                max_unique_support = calculate_max_unique_samples(graph, args.support_steps)
                
                # Estimate maximum unique samples for this episode
                max_unique_query = calculate_max_unique_samples(graph, args.query_steps)
                
                # if args.samples_per_episode > max_unique_support:
                    # print(f"  WARNING: Requested samples ({args.samples_per_episode}) may exceed maximum possible unique support samples (~{max_unique_support}) for episode {episode_id}.")
                
                # if args.samples_per_episode > max_unique_query:
                    # print(f"  WARNING: Requested samples ({args.samples_per_episode}) may exceed maximum possible unique query samples (~{max_unique_query}) for episode {episode_id}.")
                
                if (args.match_train_json or args.match_val_json) and episode_id in target_data.get('episodes', {}):
                    if args.half_edge_held_out_exp:
                        support_and_query_samples = generate_half_edge_held_out_data(
                            graph, episode_id=episode_id, seed=seed,
                            stage=args.half_edge_dataset_stage, pairing_index=args.potion_pairing_index
                        )
                    elif args.regenerate_matched_held_out and args.held_out_color_exp:
                        support_and_query_samples = generate_held_out_color_pair_data(graph, args.num_held_out_edges, pairing_index=args.potion_pairing_index, seed=seed)
                    else:
                        target_ep = target_data['episodes'][episode_id]
                        
                        def reconstruct_samples(info_list):
                            reconstructed = []
                            for s_info in info_list:
                                path_nodes = s_info.get("path_nodes", [s_info["start_node"], s_info["end_node"]])
                                
                                new_potions = []
                                for i in range(len(path_nodes) - 1):
                                    u = path_nodes[i]
                                    v = path_nodes[i+1]
                                    
                                    found_potion = None
                                    if u in graph and "transitions" in graph[u]:
                                        for transition in graph[u]["transitions"]:
                                            if transition["next_node_str"] == v:
                                                found_potion = transition["potion_color"]
                                                break
                                                
                                    if found_potion is None:
                                        raise ValueError(f"Transition from {u} to {v} is missing in the new graph topology!")
                                        
                                    new_potions.append(found_potion)
                                
                                s_info["potions"] = new_potions
                                
                                potions_str = " ".join(new_potions)
                                start_desc = get_stone_description(graph[path_nodes[0]])
                                end_desc = get_stone_description(graph[path_nodes[-1]])
                                reconstructed.append(f"{start_desc} {potions_str} -> {end_desc}")
                            return reconstructed

                        support_samples = reconstruct_samples(target_ep.get("support_samples_info", []))
                        query_samples = reconstruct_samples(target_ep.get("query_samples_info", []))
                        
                        support_and_query_samples = {
                            "support": support_samples,
                            "query": query_samples,
                            "support_num_generated": len(support_samples),
                            "query_num_generated": len(query_samples),
                            "support_samples_info": target_ep.get("support_samples_info", []),
                            "query_samples_info": target_ep.get("query_samples_info", []),
                        }
                else:
                    if args.half_edge_held_out_exp:
                        support_and_query_samples = generate_half_edge_held_out_data(
                            graph, episode_id=episode_id, seed=seed,
                            stage=args.half_edge_dataset_stage, pairing_index=args.potion_pairing_index
                        )
                    elif args.held_out_color_exp:
                        support_and_query_samples = generate_held_out_color_pair_data(graph, args.num_held_out_edges, pairing_index=args.potion_pairing_index, seed=seed)
                    else:
                        support_and_query_samples = generate_support_and_query_examples(
                            graph,
                            args.samples_per_episode,
                            args.support_steps,
                            args.query_steps,
                            args.shuffle_support,
                            args.max_queries_per_start_node,
                            support_samples_per_start_node=args.support_samples_per_start_node
                        )
                
                # Store the episode samples
                train_output_data["episodes"][episode_id] = {
                    "support": support_and_query_samples["support"],
                    "query": support_and_query_samples["query"],
                    "support_num_generated": support_and_query_samples["support_num_generated"],
                    "query_num_generated": support_and_query_samples["query_num_generated"],
                    "support_samples_info": support_and_query_samples["support_samples_info"],
                    "query_samples_info": support_and_query_samples["query_samples_info"],
                    "is_complete": episode_data.get("is_complete", False)  # Store graph completeness status
                }
                
                # Update total samples
                support_num_generated = support_and_query_samples["support_num_generated"]
                query_num_generated = support_and_query_samples["query_num_generated"]
                total_train_samples += support_num_generated + query_num_generated
                
                # Check if the total number of samples = 24 if the graph is complete.
                # if episode_data.get("is_complete", False):
                #     if support_num_generated + query_num_generated != 24:
                #         print(f"WARNING: Total samples for complete episode {episode_id} is {support_num_generated + query_num_generated}, expected 24.")
                        
                        
            # Write training output to JSON file
            os.makedirs(args.output_dir, exist_ok=True)
            train_output_file = os.path.join(args.output_dir, train_output_file)
            with open(train_output_file, 'w') as f:
                json.dump(train_output_data, f)
            
            print(f"\nGenerated a total of {total_train_samples} unique training samples across {len(train_graphs)} episodes")
            print(f"Training output saved to {train_output_file}")
        
        # Process validation episodes if requested
        if args.create_val_from_train and val_graphs:
            # Initialize output structure for validation
            
            # Count complete graphs in validation set
            complete_graph_val_count = sum(1 for ep in val_graphs.values() if ep.get("is_complete", False))
            print(f"Number of complete graphs in validation set: {complete_graph_val_count} out of {len(val_graphs)}")
            
            
            val_output_data = {
                "metadata": {
                    "num_episodes": len(val_graphs),
                    "samples_requested_per_episode": args.samples_per_episode,
                    "support-steps": args.support_steps,
                    "query-steps": args.query_steps,
                    "seed": seed,
                    "dataset_type": "val",
                    "reward_normalized": args.normalize_reward,
                    "normalized_reward_value": args.normalized_reward_value if args.normalize_reward else None,
                    "reward_randomized": args.randomize_reward,
                },
                "episodes": {}
            }
            
            # Process each validation episode
            total_val_samples = 0
            print("\nProcessing validation episodes...")
            for episode_id, episode_data in val_graphs.items():
                # print(f"Processing Validation Episode {episode_id}...")
                
                # Continue only if the graph is complete. Each graph should have an 'is_complete' key.
                # Skip this check if normalize_reward or randomize_reward is enabled (already filtered above).
                if not (args.normalize_reward or args.randomize_reward) and args.process_complete_graph_only and not episode_data.get("is_complete", False):
                    # print(f"Skipping episode {episode_id} as it is not a complete graph.")
                    continue
                # Continue only if the graph is complete. Each graph should have an 'is_complete' key.
                
                # Extract the graph for this episode
                graph = episode_data["graph"]
                
                # Estimate maximum unique samples for this episode
                max_unique_support = calculate_max_unique_samples(graph, args.support_steps)
                # print(f"  Estimated maximum unique samples for episode {episode_id}: ~{max_unique_support}")
                
                # if args.samples_per_episode > max_unique_support:
                    # print(f"  WARNING: Requested samples ({args.samples_per_episode}) may exceed maximum possible unique samples.")
                
                
                if (args.match_train_json or args.match_val_json) and episode_id in target_data.get('episodes', {}):
                    if args.half_edge_held_out_exp:
                        support_and_query_samples = generate_half_edge_held_out_data(
                            graph, episode_id=episode_id, seed=seed,
                            stage=args.half_edge_dataset_stage, pairing_index=args.potion_pairing_index
                        )
                    elif args.regenerate_matched_held_out and args.held_out_color_exp:
                        support_and_query_samples = generate_held_out_color_pair_data(graph, args.num_held_out_edges, pairing_index=args.potion_pairing_index, seed=seed)
                    else:
                        target_ep = target_data['episodes'][episode_id]
                        
                        def reconstruct_samples(info_list):
                            reconstructed = []
                            for s_info in info_list:
                                path_nodes = s_info.get("path_nodes", [s_info["start_node"], s_info["end_node"]])
                                
                                new_potions = []
                                for i in range(len(path_nodes) - 1):
                                    u = path_nodes[i]
                                    v = path_nodes[i+1]
                                    
                                    found_potion = None
                                    if u in graph and "transitions" in graph[u]:
                                        for transition in graph[u]["transitions"]:
                                            if transition["next_node_str"] == v:
                                                found_potion = transition["potion_color"]
                                                break
                                                
                                    if found_potion is None:
                                        raise ValueError(f"Transition from {u} to {v} is missing in the new graph topology!")
                                        
                                    new_potions.append(found_potion)
                                
                                s_info["potions"] = new_potions
                                
                                potions_str = " ".join(new_potions)
                                start_desc = get_stone_description(graph[path_nodes[0]])
                                end_desc = get_stone_description(graph[path_nodes[-1]])
                                reconstructed.append(f"{start_desc} {potions_str} -> {end_desc}")
                            return reconstructed

                        support_samples = reconstruct_samples(target_ep.get("support_samples_info", []))
                        query_samples = reconstruct_samples(target_ep.get("query_samples_info", []))
                        
                        support_and_query_samples = {
                            "support": support_samples,
                            "query": query_samples,
                            "support_num_generated": len(support_samples),
                            "query_num_generated": len(query_samples),
                            "support_samples_info": target_ep.get("support_samples_info", []),
                            "query_samples_info": target_ep.get("query_samples_info", []),
                        }
                else:
                    if args.half_edge_held_out_exp:
                        support_and_query_samples = generate_half_edge_held_out_data(
                            graph, episode_id=episode_id, seed=seed,
                            stage=args.half_edge_dataset_stage, pairing_index=args.potion_pairing_index
                        )
                    elif args.held_out_color_exp:
                        support_and_query_samples = generate_held_out_color_pair_data(graph, args.num_held_out_edges, pairing_index=args.potion_pairing_index, seed=seed)
                    else:
                        support_and_query_samples = generate_support_and_query_examples(
                            graph,
                            args.samples_per_episode,
                            args.support_steps,
                            args.query_steps,
                            args.shuffle_support,
                            max_queries_per_start_node=args.max_queries_per_start_node,
                            support_samples_per_start_node=args.support_samples_per_start_node
                        )
                
                # Store the episode samples
                val_output_data["episodes"][episode_id] = {
                    "support": support_and_query_samples["support"],
                    "query": support_and_query_samples["query"],
                    "support_num_generated": support_and_query_samples["support_num_generated"],
                    "query_num_generated": support_and_query_samples["query_num_generated"],
                    "support_samples_info": support_and_query_samples["support_samples_info"],
                    "query_samples_info": support_and_query_samples["query_samples_info"]
                }
                
                # print(f"  Generated {support_and_query_samples['support_num_generated']} support samples and {support_and_query_samples['query_num_generated']} query samples")
                # Update total samples
                support_num_generated = support_and_query_samples["support_num_generated"]
                query_num_generated = support_and_query_samples["query_num_generated"]
                total_val_samples += support_num_generated + query_num_generated
            
            # Write validation output to JSON file
            val_output_file = os.path.join(args.output_dir, val_output_file)
            with open(val_output_file, 'w') as f:
                json.dump(val_output_data, f)
            
            print(f"\nGenerated a total of {total_val_samples} unique validation samples across {len(val_graphs)} episodes")
            print(f"Validation output saved to {val_output_file}")
        
        # Use the appropriate output data for printing examples
        output_data = train_output_data if args.create_val_from_train else train_output_data
        
        # Print a few example samples
        print("\nExample samples:")
        example_count = 0
        for episode_id, episode_data in output_data["episodes"].items():
            support_samples = episode_data['support']
            query_samples = episode_data['query']
            if support_samples:
                for i in range(min(2, len(support_samples))):
                    print(f"  Episode {episode_id}, support sample {i+1}: {support_samples[i]}")
                    example_count += 1
                    if example_count >= 5:
                        break
            if query_samples:
                for i in range(min(2, len(query_samples))):
                    print(f"  Episode {episode_id}, query sample {i+1}: {query_samples[i]}")
                    example_count += 1
                    if example_count >= 5:
                        break
            
            # Stop after printing 5 episodes
            if example_count >= 10:
                break

if __name__ == "__main__":
    main()