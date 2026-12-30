"""Extract and cache CLIP ViT-B/16 text features & statistics for all safe WordNet candidates.

Strictly read-only with respect to InterNeg source code and data.
Outputs:
  - research/cache/text_candidates_vitb16.pt
  - research/cache/text_candidates_summary.csv
"""
import argparse
import csv
import os
import sys
import time
from math import ceil

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INTERNEG_DIR = os.path.join(PROJECT_ROOT, "InterNeg")
sys.path.insert(0, INTERNEG_DIR)

from openood.networks.clip import clip
from openood.networks.clip_fixed_ood_prompt import (
    get_class_names,
    get_templates,
    load_clip_to_cpu,
)


def load_wordnet_categories(txt_dir: str):
    """Map word -> primary WordNet lexicographer file name (e.g., noun.plant, adj.all)."""
    word2cats = {}
    for fn in sorted(os.listdir(txt_dir)):
        if not fn.endswith(".txt"):
            continue
        cat = fn[:-4]
        with open(os.path.join(txt_dir, fn), "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                w = line.strip()
                if w:
                    word2cats.setdefault(w, []).append(cat)
    return word2cats


def primary_category(word: str, pos: str, word2cats: dict) -> str:
    cats = word2cats.get(word, [])
    prefix = "noun." if pos == "noun" else "adj."
    for c in cats:
        if c.startswith(prefix):
            return c
    return cats[0] if cats else "unknown"


@torch.no_grad()
def encode_texts(model, prompts, batch_size=512, device="cuda"):
    feats = []
    for start in tqdm(range(0, len(prompts), batch_size), desc="Encoding text", leave=True):
        batch_prompts = prompts[start : start + batch_size]
        tokens = clip.tokenize(batch_prompts, truncate=True).to(device)
        emb = model.encode_text(tokens).float()
        emb = emb / emb.norm(dim=-1, keepdim=True)
        feats.append(emb.half().cpu())
    return torch.cat(feats, dim=0)


def compute_stats(cos_sim: torch.Tensor, can_cos_id: torch.Tensor):
    """Compute per-candidate similarity & margin summary statistics (CPU float32)."""
    cos_f = cos_sim.float()
    id_f = can_cos_id.float().unsqueeze(0)
    margins = id_f - cos_f
    n_cls = cos_f.size(1)

    p05_rank = ceil(0.05 * n_cls)
    p10_rank = ceil(0.10 * n_cls)
    p25_rank = ceil(0.25 * n_cls)
    p50_rank = ceil(0.50 * n_cls)
    p95_rank = ceil(0.95 * n_cls)

    top5_sim = cos_f.topk(5, dim=1).values.mean(dim=1)
    top20_sim = cos_f.topk(20, dim=1).values.mean(dim=1)

    return {
        "sim_mean": cos_f.mean(dim=1),
        "sim_std": cos_f.std(dim=1),
        "sim_min": cos_f.min(dim=1).values,
        "sim_max": cos_f.max(dim=1).values,
        "sim_top5_mean": top5_sim,
        "sim_top20_mean": top20_sim,
        "sim_p95": cos_f.kthvalue(p95_rank, dim=1).values,
        "margin_mean": margins.mean(dim=1),
        "margin_min": margins.min(dim=1).values,
        "margin_p05": margins.kthvalue(p05_rank, dim=1).values,
        "margin_p10": margins.kthvalue(p10_rank, dim=1).values,
        "margin_p25": margins.kthvalue(p25_rank, dim=1).values,
        "margin_p50": margins.kthvalue(p50_rank, dim=1).values,
        "margin_max": margins.max(dim=1).values,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="ViT-B/16")
    parser.add_argument("--dataset", default="imagenet")
    parser.add_argument("--text_prompt", default="nice")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cache_dir = os.path.join(PROJECT_ROOT, "research", "cache")
    os.makedirs(cache_dir, exist_ok=True)
    out_pt = os.path.join(cache_dir, "text_candidates_vitb16.pt")
    out_csv = os.path.join(cache_dir, "text_candidates_summary.csv")

    if os.path.exists(out_pt) and not args.overwrite:
        print(f"Cache already exists: {out_pt} (use --overwrite to rebuild)")
        return

    t0 = time.time()
    pth_path = os.path.join(
        INTERNEG_DIR,
        "data",
        "txtfiles_output",
        f"{args.backbone}_wordnet_{args.dataset}_cossim_dedup.pth",
    )
    print(f"Loading precomputed WordNet similarity file: {pth_path}")
    wordnet_dict = torch.load(pth_path, map_location="cpu")

    can_cos_id = wordnet_dict["cos_sim_id"].float()
    class_img = wordnet_dict["class_img"].float()

    adj_words_all = wordnet_dict["text_list_adj"]
    adj_cos_all = wordnet_dict["cos_sim_adj"].float()
    adj_cos2_all = wordnet_dict["cos_sim_adj2"].float()

    noun_words_all = wordnet_dict["text_list_noun"]
    noun_cos_all = wordnet_dict["cos_sim_noun"].float()
    noun_cos2_all = wordnet_dict["cos_sim_noun2"].float()

    # Exact InterNeg safety mask: all(cos_sim < cos_sim_id, dim=1)
    adj_mask = torch.all(adj_cos_all < can_cos_id.unsqueeze(0), dim=1)
    noun_mask = torch.all(noun_cos_all < can_cos_id.unsqueeze(0), dim=1)

    adj_words = [w for w, m in zip(adj_words_all, adj_mask) if m]
    adj_cos = adj_cos_all[adj_mask]
    adj_cos2 = adj_cos2_all[adj_mask]

    noun_words = [w for w, m in zip(noun_words_all, noun_mask) if m]
    noun_cos = noun_cos_all[noun_mask]
    noun_cos2 = noun_cos2_all[noun_mask]

    print(f"Safe candidates: adj={len(adj_words)} (of {len(adj_words_all)}), noun={len(noun_words)} (of {len(noun_words_all)})")

    word2cats = load_wordnet_categories(os.path.join(INTERNEG_DIR, "data", "txtfiles"))
    adj_cats = [primary_category(w, "adj", word2cats) for w in adj_words]
    noun_cats = [primary_category(w, "noun", word2cats) for w in noun_words]

    # Compute stats
    adj_stats = compute_stats(adj_cos, can_cos_id)
    noun_stats = compute_stats(noun_cos, can_cos_id)
    # NegLabel text-text p95 similarity (index 950 of 1000)
    adj_stats["neglabel_t2t_p95"] = adj_cos2.sort(dim=1).values[:, 950]
    noun_stats["neglabel_t2t_p95"] = noun_cos2.sort(dim=1).values[:, 950]

    # Load CLIP ViT-B/16 identically to InterNeg (run from INTERNEG_DIR so local checkpoint is found)
    os.chdir(INTERNEG_DIR)
    print(f"Loading CLIP model: {args.backbone}")
    model = load_clip_to_cpu(args.backbone).cuda().eval()
    logit_scale = float(model.logit_scale.exp().item())

    id_classnames = get_class_names(args.dataset)
    noun_templates = get_templates(args.text_prompt)
    assert len(noun_templates) == 1, f"Expected single template for {args.text_prompt}, got {noun_templates}"
    noun_tmpl = noun_templates[0]
    adj_tmpl = "This is a {} photo."

    id_prompts = [noun_tmpl.format(c) for c in id_classnames]
    adj_prompts = [adj_tmpl.format(w) for w in adj_words]
    noun_prompts = [noun_tmpl.format(w) for w in noun_words]

    print(f"Encoding ID ({len(id_prompts)}), adj ({len(adj_prompts)}), noun ({len(noun_prompts)})...")
    id_feats = encode_texts(model, id_prompts, batch_size=args.batch_size)
    adj_feats = encode_texts(model, adj_prompts, batch_size=args.batch_size)
    noun_feats = encode_texts(model, noun_prompts, batch_size=args.batch_size)

    # Sanity check against precomputed cos_sim_id and cos_sim_noun[:100]
    recomputed_cos_id = (id_feats.float() * class_img).sum(dim=1)
    max_id_diff = (recomputed_cos_id - can_cos_id).abs().max().item()
    recomputed_noun_sample = noun_feats[:100].float() @ class_img.t()
    max_noun_diff = (recomputed_noun_sample - noun_cos[:100]).abs().max().item()
    print(f"Sanity check max |diff|: cos_sim_id={max_id_diff:.6f}, cos_sim_noun[:100]={max_noun_diff:.6f}")

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print(f"Peak GPU VRAM: {peak_vram_mb:.1f} MB")

    # Original InterNeg ranking indices (for 2000 budget: 291 adj + 1709 noun)
    adj_order_mean = adj_stats["margin_mean"].argsort(descending=True)
    noun_order_mean = noun_stats["margin_mean"].argsort(descending=True)
    adj_rank_mean = torch.empty_like(adj_order_mean)
    adj_rank_mean[adj_order_mean] = torch.arange(len(adj_order_mean))
    noun_rank_mean = torch.empty_like(noun_order_mean)
    noun_rank_mean[noun_order_mean] = torch.arange(len(noun_order_mean))

    payload = {
        "backbone": args.backbone,
        "dataset": args.dataset,
        "text_prompt": args.text_prompt,
        "logit_scale": logit_scale,
        "id_classnames": id_classnames,
        "id_text_features": id_feats,           # [1000, 512] fp16
        "id_class_img": class_img.half(),       # [1000, 512] fp16
        "cos_sim_id": can_cos_id,               # [1000] fp32
        "adj_words": adj_words,
        "adj_categories": adj_cats,
        "adj_text_features": adj_feats,         # [9420, 512] fp16
        "adj_stats": adj_stats,
        "adj_rank_mean": adj_rank_mean,
        "noun_words": noun_words,
        "noun_categories": noun_cats,
        "noun_text_features": noun_feats,       # [55285, 512] fp16
        "noun_stats": noun_stats,
        "noun_rank_mean": noun_rank_mean,
    }
    torch.save(payload, out_pt)
    print(f"Saved text cache to {out_pt} ({os.path.getsize(out_pt) / (1024**2):.2f} MB)")

    # Write human-readable summary CSV
    stat_keys = [
        "margin_mean",
        "margin_min",
        "margin_p05",
        "margin_p10",
        "margin_p25",
        "margin_p50",
        "margin_max",
        "sim_mean",
        "sim_std",
        "sim_min",
        "sim_max",
        "sim_top5_mean",
        "sim_top20_mean",
        "sim_p95",
        "neglabel_t2t_p95",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["pos", "idx", "word", "category", "rank_mean"] + stat_keys)
        for i, (w, c) in enumerate(zip(adj_words, adj_cats)):
            row = ["adj", i, w, c, int(adj_rank_mean[i])] + [f"{adj_stats[k][i].item():.6f}" for k in stat_keys]
            writer.writerow(row)
        for i, (w, c) in enumerate(zip(noun_words, noun_cats)):
            row = ["noun", i, w, c, int(noun_rank_mean[i])] + [f"{noun_stats[k][i].item():.6f}" for k in stat_keys]
            writer.writerow(row)
    print(f"Saved summary CSV to {out_csv} ({os.path.getsize(out_csv) / (1024**2):.2f} MB)")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
