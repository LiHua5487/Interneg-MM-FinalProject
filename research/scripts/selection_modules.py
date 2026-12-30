"""Modular, composable negative-text selection pipeline (100% ID + WordNet only).

Four independent, orthogonal stages:
  1. Safety / Collision Filter (e.g., text-to-text max similarity cap against ID classnames)
  2. POS Quota Allocation      (default proportional 291/1709 vs configurable adj_num)
  3. Score & Diversity Select  (top-k / greedy cosine dedup / dual-ring, configurable per POS)
  4. Group Assignment          (InterNeg random_permute vs POS/rank-stratified balanced groups)

Every component is a pure function with zero side effects and zero OOD data usage.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch


@dataclass(frozen=True)
class SelectionConfig:
    name: str
    total_ood_num: int = 2000
    # Stage 1: Anti-collision safety filter (None = disabled; float = max text-to-text cos to any ID class)
    t2t_max_cap_adj: Optional[float] = None
    t2t_max_cap_noun: Optional[float] = None
    # Optional cross-modal min margin floor (None = disabled, original >0 already applied in cache)
    margin_min_floor: Optional[float] = None
    # Stage 2: POS quota (None = InterNeg proportional 291/1709; int = fixed adj count)
    adj_num: Optional[int] = None
    # Stage 3: Diversity deduplication threshold per POS (None = disabled)
    dedup_tau_adj: Optional[float] = None
    dedup_tau_noun: Optional[float] = None
    # Optional dual-ring split for nouns/adjs: outer_frac in [0,1], None = single top-down ranking
    outer_frac: Optional[float] = None
    # Stage 4: Grouping mode ('random' = InterNeg default SEED=0; 'stratified' = balanced POS+rank across G)
    group_mode: str = "random"


@torch.no_grad()
def compute_t2t_max_sim(cand_feats: torch.Tensor, id_text_feats: torch.Tensor, device="cuda") -> torch.Tensor:
    """Max text-to-text cosine similarity between each candidate word and all 1,000 ID class texts."""
    id_gpu = id_text_feats.float().to(device)
    out = []
    for s in range(0, cand_feats.size(0), 4096):
        chunk = cand_feats[s : s + 4096].float().to(device)
        out.append((chunk @ id_gpu.t()).max(dim=1).values.cpu())
    return torch.cat(out, dim=0)


def filter_candidates(
    scores: torch.Tensor,
    t2t_max: torch.Tensor,
    margin_min: torch.Tensor,
    t2t_cap: Optional[float],
    margin_floor: Optional[float],
) -> torch.Tensor:
    """Stage 1: Return indices of candidates passing optional anti-collision / safety filters."""
    mask = torch.ones(scores.size(0), dtype=torch.bool)
    if t2t_cap is not None:
        mask &= (t2t_max <= t2t_cap)
    if margin_floor is not None:
        mask &= (margin_min >= margin_floor)
    return torch.where(mask)[0]


def allocate_pos_quota(total_ood_num: int, n_adj_cand: int, n_noun_cand: int, fixed_adj_num: Optional[int]) -> Tuple[int, int]:
    """Stage 2: Determine (adj_num, noun_num) summing to total_ood_num."""
    if fixed_adj_num is None:
        adj_num = int(total_ood_num * (n_adj_cand / (n_adj_cand + n_noun_cand)))
    else:
        adj_num = min(fixed_adj_num, n_adj_cand, total_ood_num)
    noun_num = total_ood_num - adj_num
    return adj_num, noun_num


@torch.no_grad()
def greedy_dedup_select(
    pool_indices: torch.Tensor,
    scores: torch.Tensor,
    feats: torch.Tensor,
    k: int,
    tau_dup: Optional[float],
    device: str = "cuda",
) -> List[int]:
    """Stage 3a: Select k indices from pool_indices by descending score, optionally skipping
    candidates whose cosine similarity to any already-selected vector exceeds tau_dup."""
    sub_scores = scores[pool_indices]
    if tau_dup is None:
        top_local = sub_scores.topk(min(k, len(pool_indices))).indices
        return pool_indices[top_local].tolist()

    order_local = sub_scores.argsort(descending=True).tolist()
    f_gpu = feats[pool_indices].float().to(device)
    selected_local = []
    sel_vecs = torch.empty((k, f_gpu.size(1)), device=device, dtype=torch.float32)

    for loc_i in order_local:
        v = f_gpu[loc_i]
        if len(selected_local) == 0:
            sel_vecs[0] = v
            selected_local.append(loc_i)
        else:
            max_sim = (sel_vecs[: len(selected_local)] @ v).max().item()
            if max_sim <= tau_dup:
                sel_vecs[len(selected_local)] = v
                selected_local.append(loc_i)
                if len(selected_local) == k:
                    break

    # Fallback if threshold is too strict to fill k
    if len(selected_local) < k:
        chosen_set = set(selected_local)
        rem = [i for i in order_local if i not in chosen_set]
        rem_t = torch.tensor(rem, dtype=torch.long)
        max_sims = []
        for s in range(0, len(rem_t), 4096):
            chunk = f_gpu[rem_t[s : s + 4096]]
            ms = (chunk @ sel_vecs[: len(selected_local)].t()).max(dim=1).values
            max_sims.append(ms.cpu())
        max_sims = torch.cat(max_sims)
        fill_order = max_sims.argsort().tolist()
        for pos in fill_order[: k - len(selected_local)]:
            selected_local.append(rem[pos])

    return pool_indices[selected_local].tolist()


def dual_ring_select(
    pool_indices: torch.Tensor,
    scores: torch.Tensor,
    feats: torch.Tensor,
    k: int,
    outer_frac: float,
    tau_dup: Optional[float],
    device: str = "cuda",
) -> List[int]:
    """Stage 3b: Combine outer ring [70%, 100%] and middle ring [20%, 70%] with deduplication."""
    sub_scores = scores[pool_indices]
    asc_order = sub_scores.argsort(descending=False)  # closest -> farthest
    n = len(asc_order)
    outer_pool = pool_indices[asc_order[int(0.70 * n) :]]
    mid_pool = pool_indices[asc_order[int(0.20 * n) : int(0.70 * n)]]

    k_out = int(k * outer_frac)
    k_mid = k - k_out
    sel_out = greedy_dedup_select(outer_pool, scores, feats, k_out, tau_dup, device=device)
    sel_mid = greedy_dedup_select(mid_pool, scores, feats, k_mid, tau_dup, device=device)
    return sel_out + sel_mid


def build_group_permutation(n_adj: int, n_noun: int, group_num: int, mode: str = "random", device: str = "cuda") -> Tuple[int, torch.Tensor]:
    """Stage 4: Produce permutation index tensor of shape [eff] reshaped into [group_num, eff//group_num]."""
    total = n_adj + n_noun
    eff = total - (total % group_num)
    if mode == "random":
        torch.manual_seed(0)
        torch.cuda.manual_seed(0)
        return eff, torch.randperm(eff, device=device)
    elif mode == "stratified":
        # Interleave adjectives and nouns in rank order across groups:
        # group g gets adj[g::G] + noun[g::G] so every group has identical POS & rank profile.
        groups = [[] for _ in range(group_num)]
        for rank, idx in enumerate(range(n_adj)):
            groups[rank % group_num].append(idx)
        for rank, idx in enumerate(range(n_adj, total)):
            groups[rank % group_num].append(idx)
        min_len = min(len(g) for g in groups)
        flat = []
        for g in groups:
            flat.extend(g[:min_len])
        eff_s = min_len * group_num
        return eff_s, torch.tensor(flat, dtype=torch.long, device=device)
    else:
        raise ValueError(f"Unknown group_mode: {mode}")


def run_modular_selection(
    cfg: SelectionConfig,
    text_data: Dict,
    t2t_adj: torch.Tensor,
    t2t_noun: torch.Tensor,
    device: str = "cuda",
) -> Tuple[List[int], List[int], Dict]:
    """Execute the 4-stage composable selection pipeline."""
    adj_scores = text_data["adj_stats"]["margin_mean"]
    noun_scores = text_data["noun_stats"]["margin_mean"]
    adj_mmin = text_data["adj_stats"]["margin_min"]
    noun_mmin = text_data["noun_stats"]["margin_min"]
    adj_feats = text_data["adj_text_features"]
    noun_feats = text_data["noun_text_features"]

    # Stage 1: Filter
    adj_pool = filter_candidates(adj_scores, t2t_adj, adj_mmin, cfg.t2t_max_cap_adj, cfg.margin_min_floor)
    noun_pool = filter_candidates(noun_scores, t2t_noun, noun_mmin, cfg.t2t_max_cap_noun, cfg.margin_min_floor)

    # Stage 2: Quota
    adj_k, noun_k = allocate_pos_quota(
        cfg.total_ood_num,
        len(adj_scores),  # proportional baseline matches InterNeg's 291/1709 unless fixed_adj_num is set
        len(noun_scores),
        cfg.adj_num,
    )
    adj_k = min(adj_k, len(adj_pool))
    noun_k = cfg.total_ood_num - adj_k

    # Stage 3: Select
    if cfg.outer_frac is not None:
        adj_idx = dual_ring_select(adj_pool, adj_scores, adj_feats, adj_k, cfg.outer_frac, cfg.dedup_tau_adj, device=device)
        noun_idx = dual_ring_select(noun_pool, noun_scores, noun_feats, noun_k, cfg.outer_frac, cfg.dedup_tau_noun, device=device)
    else:
        adj_idx = greedy_dedup_select(adj_pool, adj_scores, adj_feats, adj_k, cfg.dedup_tau_adj, device=device)
        noun_idx = greedy_dedup_select(noun_pool, noun_scores, noun_feats, noun_k, cfg.dedup_tau_noun, device=device)

    meta = {
        "adj_pool_size": int(len(adj_pool)),
        "noun_pool_size": int(len(noun_pool)),
        "adj_selected": len(adj_idx),
        "noun_selected": len(noun_idx),
        "group_mode": cfg.group_mode,
    }
    return adj_idx, noun_idx, meta
