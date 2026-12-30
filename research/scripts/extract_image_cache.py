"""Extract and cache CLIP ViT-B/16 normalized image features for ID + all 7 OOD datasets.

Uses the exact same TestStandardPreProcessor (Resize 256 bicubic -> CenterCrop 224 ->
CLIP Normalize) and ImglistDataset as InterNeg.

Outputs:
  - research/cache/image_features_vitb16/<dataset>.pt
"""
import argparse
import os
import sys
import time

import torch
import torchvision.transforms as tvs_trans
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INTERNEG_DIR = os.path.join(PROJECT_ROOT, "InterNeg")
sys.path.insert(0, INTERNEG_DIR)

from openood.datasets.imglist_dataset import ImglistDataset
from openood.networks.clip_fixed_ood_prompt import load_clip_to_cpu
from openood.preprocessors.transform import (
    Convert,
    interpolation_modes,
    normalization_dict,
)


DATASET_SPECS = {
    "imagenet": (
        "./data/datasets",
        "./data/benchmark_imglist/imagenet/test_imagenet.txt",
    ),
    "sun": (
        "./data/datasets/SUN/",
        "./data/benchmark_imglist/imagenet/test_SUN.txt",
    ),
    "places": (
        "./data/datasets/Places/",
        "./data/benchmark_imglist/imagenet/test_Places.txt",
    ),
    "inaturalist": (
        "./data/datasets/iNaturalist/",
        "./data/benchmark_imglist/imagenet/test_iNaturalist.txt",
    ),
    "textures": (
        "./data/datasets/dtd/images/",
        "./data/benchmark_imglist/imagenet/test_textures.txt",
    ),
    "ninco": (
        "./data/datasets/NINCO/",
        "./data/benchmark_imglist/imagenet/test_ninco.txt",
    ),
    "ssb_hard": (
        "./data/datasets/ssb_hard/",
        "./data/benchmark_imglist/imagenet/test_ssb_hard.txt",
    ),
    "openimage_o": (
        "./data/datasets/",
        "./data/benchmark_imglist/imagenet/test_openimage_o.txt",
    ),
}


def build_test_transform():
    mean, std = normalization_dict["clip"]
    return tvs_trans.Compose([
        Convert("RGB"),
        tvs_trans.Resize(256, interpolation=interpolation_modes["bicubic"]),
        tvs_trans.CenterCrop(224),
        tvs_trans.ToTensor(),
        tvs_trans.Normalize(mean=mean, std=std),
    ])


def resolve_spec_paths(name: str):
    rel_dir, rel_list = DATASET_SPECS[name]
    data_dir = os.path.normpath(os.path.join(INTERNEG_DIR, rel_dir))
    imglist_pth = os.path.normpath(os.path.join(INTERNEG_DIR, rel_list))
    # Handle configs where ssb_hard/openimage_o imglist already includes folder prefix
    with open(imglist_pth, "r", encoding="utf-8") as f:
        first_line = f.readline().strip().split(" ", 1)[0]
    if not os.path.exists(os.path.join(data_dir, first_line)):
        alt_dir = os.path.normpath(os.path.join(INTERNEG_DIR, "data", "datasets"))
        if os.path.exists(os.path.join(alt_dir, first_line)):
            data_dir = alt_dir
    return data_dir, imglist_pth


@torch.no_grad()
def extract_one(model, name: str, out_path: str, batch_size: int, num_workers: int):
    t0 = time.time()
    data_dir, imglist_pth = resolve_spec_paths(name)
    transform = build_test_transform()
    dataset = ImglistDataset(
        name=name,
        imglist_pth=imglist_pth,
        data_dir=data_dir,
        num_classes=1000,
        preprocessor=transform,
        data_aux_preprocessor=transform,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    feats_list = []
    labels_list = []
    names_list = []
    for batch in tqdm(loader, desc=f"Extract {name}", leave=True):
        imgs = batch["data"].cuda(non_blocking=True)
        with torch.cuda.amp.autocast():
            emb = model.encode_image(imgs)
        emb = emb.float()
        emb = emb / emb.norm(dim=-1, keepdim=True)
        feats_list.append(emb.half().cpu())
        labels_list.append(batch["label"].long().cpu())
        names_list.extend(batch["image_name"])

    features = torch.cat(feats_list, dim=0)
    labels = torch.cat(labels_list, dim=0)
    payload = {
        "dataset": name,
        "backbone": "ViT-B/16",
        "features": features,      # [N, 512] fp16 L2-normalized
        "labels": labels,          # [N] int64
        "image_names": names_list,
    }
    torch.save(payload, out_path)
    dt = time.time() - t0
    size_mb = os.path.getsize(out_path) / (1024 ** 2)
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print(f"[OK] {name:12s}: N={len(labels):6d}, {size_mb:6.2f} MB, {dt:6.1f}s, peak VRAM={peak_mb:.0f} MB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="ViT-B/16")
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_SPECS.keys()))
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_dir = os.path.join(PROJECT_ROOT, "research", "cache", "image_features_vitb16")
    os.makedirs(out_dir, exist_ok=True)

    pending = []
    for name in args.datasets:
        if name not in DATASET_SPECS:
            raise ValueError(f"Unknown dataset: {name}")
        out_path = os.path.join(out_dir, f"{name}.pt")
        if os.path.exists(out_path) and not args.overwrite:
            print(f"[SKIP] {name}: already exists at {out_path}")
        else:
            pending.append((name, out_path))

    if pending:
        os.chdir(INTERNEG_DIR)
        print(f"Loading CLIP {args.backbone} on GPU (batch_size={args.batch_size}, num_workers={args.num_workers})...")
        model = load_clip_to_cpu(args.backbone).cuda().eval()
        for name, out_path in pending:
            torch.cuda.reset_peak_memory_stats()
            extract_one(model, name, out_path, args.batch_size, args.num_workers)

    # Sanity check: ImageNet zero-shot Top-1 accuracy vs InterNeg's 66.80%
    text_cache = os.path.join(PROJECT_ROOT, "research", "cache", "text_candidates_vitb16.pt")
    id_cache = os.path.join(out_dir, "imagenet.pt")
    if os.path.exists(text_cache) and os.path.exists(id_cache):
        td = torch.load(text_cache, map_location="cpu")
        imd = torch.load(id_cache, map_location="cpu")
        id_txt = td["id_text_features"].float()
        im_feat = imd["features"].float()
        labels = imd["labels"]
        preds = (im_feat @ id_txt.t()).argmax(dim=1)
        acc = (preds == labels).float().mean().item() * 100
        print(f"[VERIFY] ImageNet zero-shot Top-1 ACC = {acc:.2f}% (InterNeg reference: 66.80%)")


if __name__ == "__main__":
    main()
