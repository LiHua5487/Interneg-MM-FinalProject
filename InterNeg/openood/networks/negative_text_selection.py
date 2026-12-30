"""Decoupled negative-text selection module (hard cosine dedup & MMR soft dedup).

When both dedup_tau and mmr_alpha are None, falls back strictly to original InterNeg
top-k margin selection.

Supported independent modes:
  - Hard threshold greedy dedup (dedup_tau, e.g. 0.75): skips candidates whose max
    cosine similarity to already-selected candidates exceeds dedup_tau.
  - Module S: MMR soft dedup (mmr_alpha, e.g. 0.35): min-max normalizes the original
    distance score D(w) to [0, 1] and greedily maximizes
        Score(w) = (1 - alpha) * D_tilde(w) - alpha * max_{u in S} (t_w^T t_u)
    with incremental GPU max_sim_to_S updates.

Supports loading cached CLIP text features when available, with automatic on-the-fly
CLIP encoding fallback so the code remains 100% standalone and reproducible.
"""
import os
import torch
from openood.networks.clip import clip


@torch.no_grad()
def _load_or_encode_candidate_features(
    word_list,
    prompt_template,
    model,
    pos_key,
    cache_path=None,
    batch_size=512,
):
    """Return L2-normalized float32 text features [N, D] on GPU."""
    if cache_path and os.path.exists(cache_path):
        try:
            cache = torch.load(cache_path, map_location="cpu")
            cached_words = cache.get(f"{pos_key}_words")
            if (
                cached_words is not None
                and len(cached_words) == len(word_list)
                and cached_words[0] == word_list[0]
                and cached_words[-1] == word_list[-1]
            ):
                print(f"[negative_text_selection] Loaded cached {pos_key} features from {cache_path}")
                return cache[f"{pos_key}_text_features"].float().cuda()
        except Exception as exc:
            print(f"[negative_text_selection] Cache lookup skipped ({exc}); encoding on the fly.")

    print(f"[negative_text_selection] Encoding {len(word_list)} {pos_key} candidates on the fly...")
    feats = []
    for start in range(0, len(word_list), batch_size):
        prompts = [prompt_template.format(w) for w in word_list[start : start + batch_size]]
        tokens = clip.tokenize(prompts, truncate=True).cuda()
        emb = model.encode_text(tokens).float()
        emb = emb / emb.norm(dim=-1, keepdim=True)
        feats.append(emb)
    return torch.cat(feats, dim=0)


@torch.no_grad()
def select_mmr_from_features(
    scores: torch.Tensor,
    feats: torch.Tensor,
    k: int,
    alpha: float,
    device=None,
):
    """Exact full-pool greedy MMR soft deduplication with GPU incremental max_sim_to_S.

    Args:
        scores: [N] original distance scores D(w).
        feats: [N, D] L2-normalized text embeddings.
        k: number of negative texts to select.
        alpha: trade-off weight in [0, 1]; larger alpha penalizes redundancy more strongly.
    """
    n = scores.size(0)
    k = min(int(k), n)
    if device is None:
        device = feats.device if feats.is_cuda else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    s_gpu = scores.float().to(device)
    s_min, s_max = s_gpu.min(), s_gpu.max()
    d_tilde = (s_gpu - s_min) / (s_max - s_min + 1e-8)

    f_gpu = feats.float().to(device)
    f_gpu = f_gpu / f_gpu.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    chosen_mask = torch.zeros(n, dtype=torch.bool, device=device)
    selected = []

    # First word: highest normalized distance score D_tilde(w)
    first = int(d_tilde.argmax().item())
    selected.append(first)
    chosen_mask[first] = True
    max_sim_to_s = f_gpu @ f_gpu[first]

    w_dist = 1.0 - float(alpha)
    w_red = float(alpha)
    base_dist_term = w_dist * d_tilde

    for _ in range(1, k):
        mmr_score = base_dist_term - w_red * max_sim_to_s
        mmr_score.masked_fill_(chosen_mask, -1e9)
        nxt = int(mmr_score.argmax().item())
        selected.append(nxt)
        chosen_mask[nxt] = True
        if len(selected) < k:
            sims = f_gpu @ f_gpu[nxt]
            torch.maximum(max_sim_to_s, sims, out=max_sim_to_s)

    return selected


@torch.no_grad()
def select_negative_indices_mmr(
    scores,
    word_list,
    prompt_template,
    model,
    k,
    pos_key="noun",
    alpha=None,
    cache_path=None,
):
    """Select k candidate indices using Module S (MMR soft deduplication)."""
    if alpha is None:
        _, indices = scores.sort(descending=True)
        return indices[:k].tolist()

    feats = _load_or_encode_candidate_features(
        word_list=word_list,
        prompt_template=prompt_template,
        model=model,
        pos_key=pos_key,
        cache_path=cache_path,
    )
    selected = select_mmr_from_features(scores=scores, feats=feats, k=k, alpha=float(alpha))
    print(
        f"[negative_text_selection] Selected {len(selected)} {pos_key} words "
        f"with MMR soft dedup (alpha={alpha})"
    )
    return selected


@torch.no_grad()
def select_negative_indices(
    scores,
    word_list,
    prompt_template,
    model,
    k,
    pos_key="noun",
    dedup_tau=None,
    mmr_alpha=None,
    cache_path=None,
):
    """Select k candidate indices by descending score, optional MMR soft dedup, or hard cosine dedup."""
    if mmr_alpha is not None:
        return select_negative_indices_mmr(
            scores=scores,
            word_list=word_list,
            prompt_template=prompt_template,
            model=model,
            k=k,
            pos_key=pos_key,
            alpha=mmr_alpha,
            cache_path=cache_path,
        )
    if dedup_tau is None:
        _, indices = scores.sort(descending=True)
        return indices[:k].tolist()

    feats = _load_or_encode_candidate_features(
        word_list=word_list,
        prompt_template=prompt_template,
        model=model,
        pos_key=pos_key,
        cache_path=cache_path,
    )
    order = scores.argsort(descending=True).tolist()
    selected = []
    sel_vecs = torch.empty((k, feats.size(1)), device=feats.device, dtype=torch.float32)

    for idx in order:
        v = feats[idx]
        if len(selected) == 0:
            sel_vecs[0] = v
            selected.append(idx)
        else:
            max_sim = (sel_vecs[: len(selected)] @ v).max().item()
            if max_sim <= dedup_tau:
                sel_vecs[len(selected)] = v
                selected.append(idx)
                if len(selected) == k:
                    break

    if len(selected) < k:
        chosen_set = set(selected)
        rem = [i for i in order if i not in chosen_set]
        rem_t = torch.tensor(rem, dtype=torch.long, device=feats.device)
        max_sims = []
        for s in range(0, len(rem_t), 4096):
            chunk = feats[rem_t[s : s + 4096]]
            ms = (chunk @ sel_vecs[: len(selected)].t()).max(dim=1).values
            max_sims.append(ms.cpu())
        fill_order = torch.cat(max_sims).argsort().tolist()
        for pos in fill_order[: k - len(selected)]:
            selected.append(rem[pos])

    print(
        f"[negative_text_selection] Selected {len(selected)} {pos_key} words "
        f"with greedy cosine dedup (tau={dedup_tau})"
    )
    return selected
