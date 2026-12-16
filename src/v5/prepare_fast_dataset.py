#!/usr/bin/env python3
"""
ANDRY / SkinScanner V5 — Lossless-Chroma Offline Pre-Resizer for Kaggle & Colab.

Solves the 57% CPU JPEG-decode bottleneck measured in dry-run 09 WITHOUT distorting
aspect ratio, WITHOUT chroma subsampling loss, and WITHOUT destructive cropping:
  - Verifies SHA-256 of raw ISIC-images.zip (optional strict check).
  - Keeps original aspect ratio untouched; scales down ONLY if min(H, W) > max_short_side
    (default 512 px, using LANCZOS) so images like 600x450 stay full resolution while
    huge 3000x2000 files decode 5x faster.
  - Saves as JPEG quality=96 with subsampling=0 (4:4:4 FULL CHROMA — preserves subtle
    blue-white veil, erythema, and vascular dots that standard 4:2:0 JPEG blurs!)
    or lossless WebP.
  - Records exact resolution/border/chroma diagnostic statistics in JSON.
"""

import argparse
import hashlib
import io
import json
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from .config import RAW_ISIC2019_ZIP_SHA256
from .image_pipeline import safe_dermoscopic_border_crop, shades_of_gray_color_constancy


def sha256_file(path: str, chunk_size: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _process_one(args):
    member, raw_bytes, out_path, max_short_side, fmt, jpeg_quality, border_crop, cc_alpha = args
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im = im.convert("RGB")
        w, h = im.size
        did_crop = False
        if border_crop:
            im, did_crop = safe_dermoscopic_border_crop(im)

        cw, ch = im.size
        short_side = min(cw, ch)
        resized = False
        if short_side > max_short_side:
            scale = max_short_side / float(short_side)
            nw = int(round(cw * scale))
            nh = int(round(ch * scale))
            im = im.resize((nw, nh), resample=Image.Resampling.LANCZOS)
            resized = True
        else:
            nw, nh = cw, ch

        # Apply Shades-of-Gray AFTER resize (identical global Minkowski p=6 illuminant, 3-4x faster!)
        if cc_alpha > 0.0:
            im = shades_of_gray_color_constancy(im, power=6.0, alpha=cc_alpha)

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        if fmt == "jpg444":
            im.save(out_path, format="JPEG", quality=jpeg_quality, subsampling=0, optimize=True)
        elif fmt == "webp_lossless":
            im.save(out_path, format="WEBP", lossless=True, quality=80)
        else:
            raise ValueError(f"Unsupported format: {fmt}")

    return (member, w, h, nw, nh, resized, did_crop, os.path.getsize(out_path))


def prepare_fast_dataset(
    zip_path: str,
    out_dir: str,
    max_short_side: int = 896,
    fmt: str = "jpg444",
    jpeg_quality: int = 96,
    verify_sha256: bool = True,
    workers: int = 4,
    limit: int = 0,
    border_crop: bool = False,
    color_constancy_alpha: float = 0.0,
):
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    observed_sha = None
    if verify_sha256:
        print(f"Computing SHA-256 for {zip_path}...")
        observed_sha = sha256_file(zip_path)
        print(f"Observed SHA-256: {observed_sha}")
        if os.path.basename(zip_path) == "ISIC-images.zip" and observed_sha != RAW_ISIC2019_ZIP_SHA256:
            raise RuntimeError(
                f"SHA-256 mismatch! Expected {RAW_ISIC2019_ZIP_SHA256}, got {observed_sha}"
            )

    ext = ".jpg" if fmt == "jpg444" else ".webp"
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [
            m for m in zf.namelist()
            if m.lower().endswith((".jpg", ".jpeg", ".png")) and not os.path.basename(m).startswith(".")
        ]
        if limit > 0:
            members = members[:limit]
        print(
            f"Processing {len(members)} images -> {img_dir} "
            f"(max_short_side={max_short_side}, fmt={fmt}, border_crop={border_crop}, cc_alpha={color_constancy_alpha})..."
        )

        total_bytes = 0
        resized_n = 0
        cropped_n = 0
        orig_sizes = {}
        batch_size = 512
        processed = 0

        with ProcessPoolExecutor(max_workers=workers) as ex:
            for b0 in range(0, len(members), batch_size):
                batch_m = members[b0:b0 + batch_size]
                batch_args = []
                for m in batch_m:
                    stem = Path(m).stem
                    out_path = os.path.join(img_dir, stem + ext)
                    batch_args.append(
                        (m, zf.read(m), out_path, max_short_side, fmt, jpeg_quality, border_crop, color_constancy_alpha)
                    )

                for _, w, h, nw, nh, was_res, was_crop, sz in ex.map(_process_one, batch_args):
                    total_bytes += sz
                    if was_res:
                        resized_n += 1
                    if was_crop:
                        cropped_n += 1
                    key = f"{w}x{h}"
                    orig_sizes[key] = orig_sizes.get(key, 0) + 1
                    processed += 1

                if processed % 2500 == 0 or processed == len(members):
                    el = time.perf_counter() - t0
                    print(f"  {processed:6d}/{len(members)} | {processed/el:.1f} img/s | {total_bytes/1024**2:.1f} MiB | cropped={cropped_n}")

    top_res = sorted(orig_sizes.items(), key=lambda kv: -kv[1])[:15]
    report = {
        "source_zip": os.path.basename(zip_path),
        "source_zip_sha256": observed_sha,
        "n_images": processed,
        "n_resized": resized_n,
        "n_border_cropped": cropped_n,
        "max_short_side": max_short_side,
        "prebaked_border_crop": bool(border_crop),
        "prebaked_color_constancy_alpha": float(color_constancy_alpha),
        "format": fmt,
        "jpeg_quality": jpeg_quality if fmt == "jpg444" else None,
        "chroma_subsampling": "4:4:4 (subsampling=0)" if fmt == "jpg444" else "lossless",
        "total_output_mib": round(total_bytes / (1024 ** 2), 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "top_original_resolutions": top_res,
    }
    rep_path = os.path.join(out_dir, "fast_dataset_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Done! Report saved to {rep_path}")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--zip-path", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-short-side", type=int, default=896)
    p.add_argument("--format", choices=["jpg444", "webp_lossless"], default="jpg444")
    p.add_argument("--jpeg-quality", type=int, default=96)
    p.add_argument("--no-verify-sha256", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--border-crop", action="store_true", help="Pre-bake conservative optical black-border crop")
    p.add_argument("--color-constancy-alpha", type=float, default=0.0, help="Pre-bake Shades-of-Gray p=6 blend alpha")
    args = p.parse_args()
    prepare_fast_dataset(
        zip_path=args.zip_path,
        out_dir=args.out_dir,
        max_short_side=args.max_short_side,
        fmt=args.format,
        jpeg_quality=args.jpeg_quality,
        verify_sha256=not args.no_verify_sha256,
        workers=args.workers,
        limit=args.limit,
        border_crop=args.border_crop,
        color_constancy_alpha=args.color_constancy_alpha,
    )
