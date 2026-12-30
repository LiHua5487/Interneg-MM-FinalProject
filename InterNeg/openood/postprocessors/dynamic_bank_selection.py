"""Decoupled dynamic bank ranking module (small-k neighbor consensus).

When dyn_consensus_k and dyn_consensus_beta are disabled (None), the postprocessor
falls back strictly to original InterNeg mean-distance sorting.

When enabled and len(bank) > extra_text_max_length, ranks dynamic pseudo-tokens by:
    RankScore(d) = norm_minmax(D(d)) + beta * norm_minmax(R_k(d))
where D(d) is the original mean distance score to ID class prototypes and R_k(d) is
the mean cosine similarity of token d to its top-k nearest neighbors in the dynamic bank
(excluding itself). Computed in GPU chunks to keep VRAM bounded even for large banks.
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def compute_knn_consensus(features: torch.Tensor, k: int = 5, chunk_size: int = 1024) -> torch.Tensor:
    """Compute mean cosine similarity to top-k nearest neighbors (excluding self).

    Args:
        features: [N, D] tensor of dynamic pseudo-token features.
        k: number of nearest neighbors (clamped to N - 1).
        chunk_size: row chunk size on GPU to avoid O(N^2) VRAM spikes.

    Returns:
        r_k: [N] float32 CPU tensor of mean top-k neighbor cosine similarities.
    """
    n = features.size(0)
    if n <= 1:
        return torch.zeros(n, dtype=torch.float32)

    k_eff = min(int(k), n - 1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = F.normalize(features.float().to(device), dim=-1)  # [N, D]
    r_k = torch.empty(n, dtype=torch.float32, device=device)

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        sims = feats[start:end] @ feats.t()  # [B, N]
        # Mask self-similarity on the diagonal
        row_idx = torch.arange(end - start, device=device)
        col_idx = torch.arange(start, end, device=device)
        sims[row_idx, col_idx] = -2.0
        topk_vals = torch.topk(sims, k=k_eff, dim=1, largest=True).values
        r_k[start:end] = topk_vals.mean(dim=1)

    return r_k.cpu()


def _minmax_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    x_f = x.float()
    x_min = x_f.min()
    x_max = x_f.max()
    if (x_max - x_min).item() <= eps:
        return torch.zeros_like(x_f)
    return (x_f - x_min) / (x_max - x_min + eps)


@torch.no_grad()
def rank_dynamic_bank_with_consensus(
    features: torch.Tensor,
    dist_scores: torch.Tensor,
    k: int = 5,
    beta: float = 0.5,
    normalize_rk: bool = True,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Return descending sort indices according to D_norm + beta * R_k (optionally normalized)."""
    d_norm = _minmax_norm(dist_scores.detach().cpu())
    r_k = compute_knn_consensus(features, k=k, chunk_size=chunk_size)
    r_term = _minmax_norm(r_k) if normalize_rk else r_k
    rank_score = d_norm + float(beta) * r_term
    _, sorted_indices = torch.sort(rank_score, descending=True)
    return sorted_indices
