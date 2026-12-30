"""Deep diagnostic of why Places static FPR@95 rises under deduplication (29.27% -> 36.69%).

Checks:
  1. Factor isolation: noun-only dedup vs adj-only dedup vs both; margin_min floor; Spherical K-Means.
  2. Exact FPR@95 decomposition on Places (01_orig_mean vs 20_dedup_mean_tau75):
     - Does the 95th-percentile OOD threshold T95 rise, or does ID confidence drop?
     - Which ID classes suffer the most new false positives, and which newly-added negative words trigger them?
     - What do the top-5% hardest Places OOD images look like (predicted ID class, max_id_sim, filenames)?
"""
import os
import sys
import json
from collections import Counter

import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INTERNEG_DIR = os.path.join(PROJECT_ROOT, "InterNeg")
sys.path.insert(0, INTERNEG_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "research", "scripts"))

from offline_static_analysis import (
    OOD_DATASETS,
    compute_wordset_stats,
    evaluate_static_wordset,
    load_caches,
    select_greedy_dedup,
    select_topk,
)


@torch.no_grad()
def spherical_kmeans_select(scores, feats, k_select, n_clusters=250, n_iters=25, seed=0, pool_size=None, device="cuda"):
    """Spherical K-Means on candidate pool, then allocate k_select slots evenly across clusters
    taking highest-margin words per cluster."""
    n = scores.size(0)
    if pool_size is not None and pool_size < n:
        pool_idx = scores.topk(pool_size).indices
    else:
        pool_idx = torch.arange(n)

    x = feats[pool_idx].float().to(device)
    s = scores[pool_idx].float()
    m = x.size(0)
    k_c = min(n_clusters, m)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    init_ids = torch.randperm(m, generator=gen)[:k_c]
    centers = x[init_ids].clone()

    assign = None
    for _ in range(n_iters):
        # Chunked argmax to keep VRAM tiny
        chunks = []
        for st in range(0, m, 8192):
            sim = x[st : st + 8192] @ centers.t()
            chunks.append(sim.argmax(dim=1))
        assign = torch.cat(chunks, dim=0)

        new_centers = torch.zeros_like(centers)
        new_centers.index_add_(0, assign, x)
        counts = torch.bincount(assign, minlength=k_c).float().unsqueeze(1)
        empty = (counts.squeeze(1) == 0)
        if empty.any():
            reinit = torch.randperm(m, generator=gen)[: int(empty.sum().item())]
            new_centers[empty] = x[reinit]
        centers = new_centers / (new_centers.norm(dim=1, keepdim=True) + 1e-8)

    assign_cpu = assign.cpu().numpy()
    clusters = [[] for _ in range(k_c)]
    for local_i, c_id in enumerate(assign_cpu):
        clusters[c_id].append(local_i)

    # Sort each cluster by score descending
    s_np = s.numpy()
    for c_id in range(k_c):
        clusters[c_id].sort(key=lambda idx: s_np[idx], reverse=True)

    # Round-robin pick from clusters sorted by their top-1 score
    cluster_order = sorted(
        [c for c in range(k_c) if len(clusters[c]) > 0],
        key=lambda c: s_np[clusters[c][0]],
        reverse=True,
    )
    selected_local = []
    ptr = {c: 0 for c in cluster_order}
    while len(selected_local) < k_select:
        progressed = False
        for c in cluster_order:
            if ptr[c] < len(clusters[c]):
                selected_local.append(clusters[c][ptr[c]])
                ptr[c] += 1
                progressed = True
                if len(selected_local) == k_select:
                    break
        if not progressed:
            break

    return pool_idx[selected_local].tolist()


@torch.no_grad()
def get_detailed_scores(adj_idx, noun_idx, text_data, img_data, id_pos_logits, dataset_name="places", g=5, device="cuda"):
    logit_scale = text_data["logit_scale"]
    neg_feats = torch.cat(
        [
            text_data["adj_text_features"][adj_idx],
            text_data["noun_text_features"][noun_idx],
        ],
        dim=0,
    ).float().to(device)
    n_neg = neg_feats.size(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)
    perm_idx = torch.randperm(n_neg, device=device)

    def run_one(ds):
        feats = img_data[ds]["features"].float()
        pos_l = id_pos_logits[ds]
        confs, max_neg_sim, max_neg_idx, max_id_sim, pred_id = [], [], [], [], []
        for s in range(0, feats.size(0), 2048):
            fb = feats[s : s + 2048].to(device)
            pb = pos_l[s : s + 2048].to(device)
            nc = fb @ neg_feats.t()
            nl = logit_scale * nc
            nl_g = nl[:, perm_idx].reshape(fb.size(0), g, -1)
            lse_pos = torch.logsumexp(pb, dim=1, keepdim=True)
            lse_neg = torch.logsumexp(nl_g, dim=2)
            conf = torch.sigmoid(lse_pos - lse_neg).mean(dim=1)
            confs.append(conf.cpu())
            mns, mni = nc.max(dim=1)
            max_neg_sim.append(mns.cpu())
            max_neg_idx.append(mni.cpu())
            mis, pid = pb.max(dim=1)
            max_id_sim.append((mis / logit_scale).cpu())
            pred_id.append(pid.cpu())
        return {
            "conf": torch.cat(confs).numpy(),
            "max_neg_sim": torch.cat(max_neg_sim).numpy(),
            "max_neg_idx": torch.cat(max_neg_idx).numpy(),
            "max_id_sim": torch.cat(max_id_sim).numpy(),
            "pred_id": torch.cat(pred_id).numpy(),
        }

    return run_one("imagenet"), run_one(dataset_name)


def main():
    text_data, img_data = load_caches()
    logit_scale = text_data["logit_scale"]
    id_text = text_data["id_text_features"].float()
    id_pos_logits = {
        name: logit_scale * (img_data[name]["features"].float() @ id_text.t())
        for name in ["imagenet"] + OOD_DATASETS
    }

    adj_mm = text_data["adj_stats"]["margin_mean"]
    noun_mm = text_data["noun_stats"]["margin_mean"]
    adj_mmin = text_data["adj_stats"]["margin_min"]
    noun_mmin = text_data["noun_stats"]["margin_min"]
    adj_f = text_data["adj_text_features"]
    noun_f = text_data["noun_text_features"]

    n_adj_k, n_noun_k = 291, 1709
    orig_a = select_topk(adj_mm, n_adj_k)
    orig_n = select_topk(noun_mm, n_noun_k)
    dedup75_a = select_greedy_dedup(adj_mm, adj_f, n_adj_k, tau_dup=0.75)
    dedup75_n = select_greedy_dedup(noun_mm, noun_f, n_noun_k, tau_dup=0.75)

    # --- PART 1: Factor Isolation & Safety Floor / K-Means ---
    print("=== PART 1: FACTOR ISOLATION (ADJ vs NOUN, SAFETY FLOOR, K-MEANS) ===")
    variants = [
        ("orig_mean", orig_a, orig_n),
        ("dedup75_BOTH", dedup75_a, dedup75_n),
        ("dedup75_NOUN_only", orig_a, dedup75_n),
        ("dedup75_ADJ_only", dedup75_a, orig_n),
        ("dedup80_NOUN_only", orig_a, select_greedy_dedup(noun_mm, noun_f, n_noun_k, tau_dup=0.80)),
        ("dedup80_ADJ_only", select_greedy_dedup(adj_mm, adj_f, n_adj_k, tau_dup=0.80), orig_n),
    ]

    # Safety floor on margin_min before dedup (e.g., keep only words with margin_min >= thr)
    for mthr in [0.02, 0.03, 0.04]:
        a_mask = adj_mmin >= mthr
        n_mask = noun_mmin >= mthr
        a_pool = torch.where(a_mask)[0]
        n_pool = torch.where(n_mask)[0]
        if len(a_pool) >= n_adj_k and len(n_pool) >= n_noun_k:
            a_sel = a_pool[select_greedy_dedup(adj_mm[a_pool], adj_f[a_pool], n_adj_k, tau_dup=0.75)].tolist()
            n_sel = n_pool[select_greedy_dedup(noun_mm[n_pool], noun_f[n_pool], n_noun_k, tau_dup=0.75)].tolist()
            variants.append((f"mmin>={mthr:.2f}_dedup75", a_sel, n_sel))

    # Spherical K-Means on top-M pool (safe & far-enough pool, preventing dead/near words)
    for pool_n, kc in [(10000, 300), (15000, 300), (20000, 500), (55285, 500)]:
        pool_a = min(int(pool_n * (9420 / 55285)), 9420)
        kc_a = max(30, int(kc * (291 / 1709)))
        a_sel = spherical_kmeans_select(adj_mm, adj_f, n_adj_k, n_clusters=kc_a, pool_size=pool_a)
        n_sel = spherical_kmeans_select(noun_mm, noun_f, n_noun_k, n_clusters=kc, pool_size=pool_n)
        variants.append((f"kmeans_P{pool_n//1000}k_K{kc}", a_sel, n_sel))

    hdr = (
        f"{'Variant':24s} | {'Plnt%':>5s} {'NNc':>5s} {'mMin':>5s} | "
        f"{'Four AU/FP':>11s} | {'Near AU/FP':>11s} | {'Far  AU/FP':>11s} | "
        f"{'SUN FP':>6s} {'Plc FP':>6s} {'iNatFP':>6s} {'Tex FP':>6s} {'NINC F':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, a_i, n_i in variants:
        ws = compute_wordset_stats(a_i, n_i, text_data)
        pd, bn = evaluate_static_wordset(a_i, n_i, text_data, img_data, id_pos_logits)
        fb, nb, fab = bn["Four-OOD"], bn["Near-OOD"], bn["Far-OOD"]
        print(
            f"{name:24s} | {ws['plant_ratio']:4.1f}% {ws['intra_nn_cos_mean']:.3f} {ws['margin_min_avg']:.3f} | "
            f"{fb['AUROC']:5.2f}/{fb['FPR@95']:5.2f} | "
            f"{nb['AUROC']:5.2f}/{nb['FPR@95']:5.2f} | "
            f"{fab['AUROC']:5.2f}/{fab['FPR@95']:5.2f} | "
            f"{pd['sun']['FPR@95']:6.2f} {pd['places']['FPR@95']:6.2f} {pd['inaturalist']['FPR@95']:6.2f} "
            f"{pd['textures']['FPR@95']:6.2f} {pd['ninco']['FPR@95']:6.2f}"
        )

    # --- PART 2: Exact Decomposition of Places FPR@95 (orig_mean vs dedup75_BOTH) ---
    print("\n=== PART 2: EXACT DECOMPOSITION OF PLACES STATIC FPR@95 ===")
    id_o, pl_o = get_detailed_scores(orig_a, orig_n, text_data, img_data, id_pos_logits, "places", g=5)
    id_d, pl_d = get_detailed_scores(dedup75_a, dedup75_n, text_data, img_data, id_pos_logits, "places", g=5)

    for tag, id_r, pl_r in [("orig_mean", id_o, pl_o), ("dedup75  ", id_d, pl_d)]:
        t95 = np.percentile(pl_r["conf"], 95)
        fpr95 = (id_r["conf"] <= t95).mean() * 100
        print(
            f"  {tag}: Places OOD conf p50={np.median(pl_r['conf']):.4f} p80={np.percentile(pl_r['conf'],80):.4f} "
            f"p90={np.percentile(pl_r['conf'],90):.4f} p95(T95)={t95:.4f} | "
            f"ID conf p10={np.percentile(id_r['conf'],10):.4f} p25={np.percentile(id_r['conf'],25):.4f} "
            f"p35={np.percentile(id_r['conf'],35):.4f} p50={np.median(id_r['conf']):.4f} | ID<=T95: {fpr95:.2f}%"
        )

    # Counterfactual decomposition:
    # 1) Keep orig ID conf, use dedup T95 -> isolates OOD tail shift
    # 2) Keep orig T95, use dedup ID conf -> isolates ID shift
    t95_o = np.percentile(pl_o["conf"], 95)
    t95_d = np.percentile(pl_d["conf"], 95)
    fpr_oo = (id_o["conf"] <= t95_o).mean() * 100
    fpr_od = (id_o["conf"] <= t95_d).mean() * 100
    fpr_do = (id_d["conf"] <= t95_o).mean() * 100
    fpr_dd = (id_d["conf"] <= t95_d).mean() * 100
    print(f"  Counterfactual decomposition:")
    print(f"    orig ID + orig T95 ({t95_o:.4f})  = {fpr_oo:.2f}%")
    print(f"    orig ID + dedup T95 ({t95_d:.4f}) = {fpr_od:.2f}%  (delta from OOD tail T95 shift: {fpr_od - fpr_oo:+.2f}%)")
    print(f"    dedup ID + orig T95 ({t95_o:.4f}) = {fpr_do:.2f}%  (delta from ID conf drop:       {fpr_do - fpr_oo:+.2f}%)")
    print(f"    dedup ID + dedup T95 ({t95_d:.4f})= {fpr_dd:.2f}%  (total delta:                   {fpr_dd - fpr_oo:+.2f}%)")

    # Which ID classes got newly pushed below T95 (or had largest conf drop)?
    id_labels = img_data["imagenet"]["labels"].numpy()
    id_names = text_data["id_classnames"]
    conf_drop = id_o["conf"] - id_d["conf"]  # positive = dedup lowered ID conf
    newly_fp = (id_o["conf"] > t95_o) & (id_d["conf"] <= t95_d)
    newly_fn_saved = (id_o["conf"] <= t95_o) & (id_d["conf"] > t95_d)
    print(f"  ID images newly misclassified as OOD: {newly_fp.sum()} ({newly_fp.mean()*100:.2f}%), saved: {newly_fn_saved.sum()} ({newly_fn_saved.mean()*100:.2f}%)")

    # Build word list for dedup75
    dedup_words = [f"adj:{text_data['adj_words'][i]}" for i in dedup75_a] + [
        f"noun:{text_data['noun_words'][i]}({text_data['noun_categories'][i]})" for i in dedup75_n
    ]
    orig_word_set = set([f"adj:{text_data['adj_words'][i]}" for i in orig_a] + [
        f"noun:{text_data['noun_words'][i]}({text_data['noun_categories'][i]})" for i in orig_n
    ])

    # Top negative words hitting newly-FP ID images
    hit_words = Counter(dedup_words[i] for i in id_d["max_neg_idx"][newly_fp])
    print("\n  Top 15 negative words matching newly-FP ID images (on Places threshold):")
    for w, cnt in hit_words.most_common(15):
        tag = "OLD" if w in orig_word_set else "NEW"
        print(f"    [{tag}] {w:48s}: {cnt}")

    # Top ID classes with most newly-FP images
    fp_cls = Counter(id_names[c] for c in id_labels[newly_fp])
    print("\n  Top 15 ImageNet ID classes most hurt:")
    for cname, cnt in fp_cls.most_common(15):
        print(f"    {cname:35s}: {cnt} / 45")

    # Inspect the top-5% hardest Places OOD images (above T95 in dedup75)
    hard_places = np.where(pl_d["conf"] >= t95_d)[0]
    hard_order = hard_places[np.argsort(-pl_d["conf"][hard_places])]
    pl_names = img_data["places"]["image_names"]
    print(f"\n  Inspecting hardest 5% Places OOD images (n={len(hard_places)}, conf >= {t95_d:.4f}):")
    print(f"    Mean max_id_sim of hardest 5% Places: {pl_d['max_id_sim'][hard_places].mean():.4f} "
          f"(vs all Places: {pl_d['max_id_sim'].mean():.4f}, vs ImageNet ID: {id_d['max_id_sim'].mean():.4f})")
    top_pred_id = Counter(id_names[c] for c in pl_d["pred_id"][hard_places])
    print("    Top 15 ImageNet classes predicted on the hardest 5% Places OOD images:")
    for cname, cnt in top_pred_id.most_common(15):
        print(f"      {cname:35s}: {cnt}")
    print("    Sample 10 hardest Places filenames & predicted ImageNet class:")
    for idx in hard_order[:10]:
        print(f"      {pl_names[idx]:35s} | pred_ID={id_names[pl_d['pred_id'][idx]]:25s} | max_id_sim={pl_d['max_id_sim'][idx]:.3f} | conf_orig={pl_o['conf'][idx]:.3f} -> conf_dedup={pl_d['conf'][idx]:.3f}")


if __name__ == "__main__":
    main()
