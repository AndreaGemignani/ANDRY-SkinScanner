"""
ANDRY / SkinScanner V5 — Dermoscopy-Optimal Image, Geometry & Color Pipeline.

Design principles grounded in dermoscopic optics and our Step 01-02 audit:
1. NO aspect-ratio squashing by default: preserves true lesion symmetry (A) and
   globule/dot circularity instead of warping 4:3 images into 1:1 squares.
2. Conservative optical black-vignette cropping: trims uniform pitch-black
   dermoscope frames (e.g. BCN20000) without ever clipping dark pigmented lesions.
3. NO hue jitter and NO GaussianBlur:
   - Hue rotation alters diagnostic blue-white veil / gray-slate / erythema cues.
   - Gaussian blur destroys fine sub-millimeter pigment networks and dots.
4. Optional Shades-of-Gray Color Constancy (Minkowski p=6, excluding black frames
   and specular highlights) to reduce inter-center LED illuminant shortcuts
   (Barcelona vs Vienna vs MSK) while preserving internal lesion-vs-skin chromaticity.
5. Exact Dihedral D4 geometric invariance (0/90/180/270° x H-flip) in both training
   and Test-Time Augmentation (TTA), eliminating V3B's gray-filled ±15° corner artifacts.
"""

import math
import random
from typing import List, Tuple, Optional

import numpy as np
from PIL import Image

from .config import ImagePipelineConfig, IMAGE_MEAN, IMAGE_STD

try:
    import torch
except ImportError:  # Allows pure-numpy/PIL offline tests even without torch
    torch = None


def safe_dermoscopic_border_crop(
    img: Image.Image,
    luma_threshold: int = 14,
    min_preserved_ratio: float = 0.72,
    black_fraction_req: float = 0.92,
    margin_px: int = 2,
    allow_deep_diaphragm_crop: bool = False,
    deep_min_preserved_ratio: float = 0.35,
) -> Tuple[Image.Image, bool]:
    """
    Conservatively trims uniform pitch-black perimeter strips (dermoscope frame/vignette).

    A border row/column is considered dead frame ONLY if >= `black_fraction_req` of its
    pixels have max(R, G, B) <= `luma_threshold`. This prevents clipping dark melanomas
    touching an edge against lighter surrounding skin.

    When `allow_deep_diaphragm_crop=True` and ALL 4 outer edges are >= 95% pitch black
    (symmetric optical dermoscope diaphragm, e.g. small-circle BCN frames with >60% dead
    black pixels), safely allows cropping down to `deep_min_preserved_ratio` (0.35) to
    recover >2x usable resolution without clipping tissue.
    """
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return img, False

    h, w = arr.shape[:2]
    eff_luma = max(int(luma_threshold), 18) if allow_deep_diaphragm_crop else int(luma_threshold)
    eff_req = min(float(black_fraction_req), 0.90) if allow_deep_diaphragm_crop else float(black_fraction_req)
    max_rgb = arr[:, :, :3].max(axis=2)
    is_black = max_rgb <= eff_luma

    row_black_frac = is_black.mean(axis=1)
    col_black_frac = is_black.mean(axis=0)

    top = 0
    while top < h and row_black_frac[top] >= eff_req:
        top += 1
    bottom = h - 1
    while bottom > top and row_black_frac[bottom] >= eff_req:
        bottom -= 1

    left = 0
    while left < w and col_black_frac[left] >= eff_req:
        left += 1
    right = w - 1
    while right > left and col_black_frac[right] >= eff_req:
        right -= 1

    # Add safety margin back
    top = max(0, top - margin_px)
    left = max(0, left - margin_px)
    bottom = min(h - 1, bottom + margin_px)
    right = min(w - 1, right + margin_px)

    new_h = bottom - top + 1
    new_w = right - left + 1

    all4_edges_black = (
        row_black_frac[0] >= 0.95
        and row_black_frac[h - 1] >= 0.95
        and col_black_frac[0] >= 0.95
        and col_black_frac[w - 1] >= 0.95
    )
    eff_min_ratio = (
        float(deep_min_preserved_ratio)
        if (allow_deep_diaphragm_crop and all4_edges_black)
        else float(min_preserved_ratio)
    )

    # Require meaningful trim (>= 2% on at least one axis) and strict safety lower bound
    if new_h < int(h * eff_min_ratio) or new_w < int(w * eff_min_ratio):
        return img, False
    if new_h >= int(h * 0.98) and new_w >= int(w * 0.98):
        return img, False

    # For symmetric deep circular diaphragms, square the crop centered on the bright circle
    if allow_deep_diaphragm_crop and all4_edges_black:
        side = min(max(new_w, new_h), min(w, h))
        cx = 0.5 * (left + right + 1)
        cy = 0.5 * (top + bottom + 1)
        sx0 = max(0, min(w - side, int(round(cx - 0.5 * side))))
        sy0 = max(0, min(h - side, int(round(cy - 0.5 * side))))
        return img.crop((sx0, sy0, sx0 + side, sy0 + side)), True

    return img.crop((left, top, right + 1, bottom + 1)), True


def shades_of_gray_color_constancy(
    img: Image.Image,
    power: float = 6.0,
    alpha: float = 1.0,
    min_gain: float = 0.75,
    max_gain: float = 1.35,
) -> Image.Image:
    """
    Dermoscopic Shades-of-Gray color constancy (Finlayson & Trezzi / Barata et al.).

    Estimates the illuminant via Minkowski p-norm strictly on valid skin/lesion pixels
    (excluding pitch-black vignettes max<=15 and specular highlights min>=245), then
    blends linearly with raw RGB according to `alpha` in [0, 1].
    """
    if alpha <= 0.0:
        return img

    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return img
    rgb = arr[:, :, :3]

    # Mask out optical black borders & specular glare pixels from illuminant estimate
    valid = (rgb.max(axis=2) > 15.0) & (rgb.min(axis=2) < 245.0)
    if int(valid.sum()) < max(64, int(0.05 * rgb.shape[0] * rgb.shape[1])):
        return img

    pix = rgb[valid] * (1.0 / 255.0)  # (M, 3) in [0, 1] -> avoids float32 overflow at p=6
    if power == float("inf"):
        illum = pix.max(axis=0)
    elif power == 6.0:
        p2 = pix * pix
        p6 = p2 * p2 * p2
        illum = np.power(np.maximum(p6.mean(axis=0), 1e-18), 1.0 / 6.0)
    else:
        illum = np.power(np.mean(np.power(np.maximum(pix, 1e-6), power), axis=0), 1.0 / power)

    norm_e = float(np.sqrt(np.mean(illum ** 2)))
    if norm_e < 1e-3:
        return img

    gains = np.clip(norm_e / np.maximum(illum, 1e-3), min_gain, max_gain)
    # Soft blend with identity gain (1.0)
    blended_gains = 1.0 + float(alpha) * (gains - 1.0)
    corrected = np.clip(rgb * blended_gains[None, None, :], 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(corrected, mode="RGB")


def aspect_preserving_square(
    img: Image.Image,
    target_size: int = 448,
    mode: str = "aspect_crop",
    crop_box: Optional[Tuple[int, int, int, int]] = None,
) -> Image.Image:
    """
    Converts an arbitrary aspect-ratio dermoscopic image to (target_size, target_size):
    - "aspect_crop": LANCZOS resize with min(H, W) = target_size, then centered square crop.
      Preserves 1:1 geometry without black bars; trims only peripheral skin on 4:3 frames.
    - "aspect_pad_edge": LANCZOS resize with max(H, W) = target_size, then reflect-pad short
      axis to square. Preserves 100% FOV of edge-touching lesions with no dead black bars.
    - "squash_v3b": Direct bicubic warp to (target_size, target_size) (V3B control).
    """
    if crop_box is not None:
        img = img.crop(crop_box)

    w, h = img.size
    if mode == "squash_v3b":
        return img.resize((target_size, target_size), resample=Image.Resampling.BICUBIC)

    if mode == "aspect_crop":
        if w == h:
            return img.resize((target_size, target_size), resample=Image.Resampling.LANCZOS)
        scale = target_size / float(min(w, h))
        new_w = max(target_size, int(round(w * scale)))
        new_h = max(target_size, int(round(h * scale)))
        resized = img.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
        left = (new_w - target_size) // 2
        top = (new_h - target_size) // 2
        return resized.crop((left, top, left + target_size, top + target_size))

    if mode == "aspect_pad_edge":
        if w == h:
            return img.resize((target_size, target_size), resample=Image.Resampling.LANCZOS)
        scale = target_size / float(max(w, h))
        new_w = min(target_size, max(1, int(round(w * scale))))
        new_h = min(target_size, max(1, int(round(h * scale))))
        resized = img.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
        arr = np.asarray(resized, dtype=np.uint8)
        pad_h = target_size - new_h
        pad_w = target_size - new_w
        pad_top = pad_h // 2
        pad_bot = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        padded = np.pad(arr, ((pad_top, pad_bot), (pad_left, pad_right), (0, 0)), mode="reflect")
        return Image.fromarray(padded, mode="RGB")

    raise ValueError(f"Unknown geometry_mode: {mode}")


def apply_d4_transform(img: Image.Image, op_index: int) -> Image.Image:
    """Applies exact lossless element `op_index` in 0..7 of dihedral group D4."""
    rot = op_index % 4
    flip = op_index >= 4
    out = img
    if flip:
        out = out.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rot == 1:
        out = out.transpose(Image.Transpose.ROTATE_90)
    elif rot == 2:
        out = out.transpose(Image.Transpose.ROTATE_180)
    elif rot == 3:
        out = out.transpose(Image.Transpose.ROTATE_270)
    return out


def sample_conservative_rrc_box(
    w: int,
    h: int,
    scale_min: float = 0.85,
    scale_max: float = 1.00,
    ratio_min: float = 0.95,
    ratio_max: float = 1.05,
    rng: Optional[random.Random] = None,
) -> Tuple[int, int, int, int]:
    """
    Samples a lesion-preserving square-ish crop box centered within the valid square FOV.
    Never aggressively crops out lesion borders (scale >= 0.85, near-1:1 ratio).
    """
    r = rng if rng is not None else random
    base = min(w, h)
    base_area = float(base * base)
    for _ in range(10):
        target_area = base_area * r.uniform(scale_min, scale_max)
        aspect = math.exp(r.uniform(math.log(ratio_min), math.log(ratio_max)))
        cw = int(round(math.sqrt(target_area * aspect)))
        ch = int(round(math.sqrt(target_area / aspect)))
        if 1 <= cw <= w and 1 <= ch <= h:
            x0 = r.randint(0, w - cw)
            y0 = r.randint(0, h - ch)
            return (x0, y0, x0 + cw, y0 + ch)
    # Fallback centered square
    x0 = (w - base) // 2
    y0 = (h - base) // 2
    return (x0, y0, x0 + base, y0 + base)


def apply_physical_illuminant_jitter(
    img: Image.Image,
    channel_gain_delta: float = 0.03,
    gamma_delta: float = 0.07,
    contrast_delta: float = 0.06,
    rng: Optional[random.Random] = None,
) -> Image.Image:
    """
    Physically-plausible dermoscopic illuminant perturbation:
      - Mild multiplicative RGB gain (LED color temperature variation, no hue wheel twist)
      - Mild gamma/exposure curve
      - Mild global contrast
    Strictly avoids hue shifts and Gaussian blur.
    """
    r = rng if rng is not None else random

    # 1. Per-channel illuminant gain (warm/cool LED simulation)
    gains = np.array([
        r.uniform(1.0 - channel_gain_delta, 1.0 + channel_gain_delta),
        r.uniform(1.0 - channel_gain_delta * 0.5, 1.0 + channel_gain_delta * 0.5),
        r.uniform(1.0 - channel_gain_delta, 1.0 + channel_gain_delta),
    ], dtype=np.float32)

    # 2. Fast exact 256-level gamma LUT per channel (20x faster than full-image np.power)
    gamma = r.uniform(1.0 - gamma_delta, 1.0 + gamma_delta)
    c_factor = r.uniform(1.0 - contrast_delta, 1.0 + contrast_delta)
    base_lut = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    u8 = np.asarray(img, dtype=np.uint8)
    out_f = np.empty((u8.shape[0], u8.shape[1], 3), dtype=np.float32)
    for ch in range(3):
        lut_c = np.power(np.clip(base_lut * gains[ch], 1e-6, 1.0), gamma)
        out_f[:, :, ch] = lut_c[u8[:, :, ch]]

    # 3. Mild contrast around image mean
    mean_val = out_f.mean(axis=(0, 1), keepdims=True)
    out_f = (out_f - mean_val) * c_factor + mean_val

    out = np.clip(out_f * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def apply_synthetic_dermoscopic_artifacts(
    img: Image.Image,
    ruler_p: float = 0.30,
    corner_vignette_p: float = 0.25,
    hair_p: float = 0.20,
    rng: Optional[random.Random] = None,
) -> Image.Image:
    """
    V5.7 Training-only dermoscopic artifact immunization (breaks visual shortcuts observed
    in V5.6 30-case attention audit: MedSigLIP ruler fixation, ConvNeXtV2 4-corner sinks):
      1. Synthetic peripheral ruler scale ticks along a random edge (never occludes lesion center).
      2. Random soft corner vignette darkening (breaks BCN circular corner shortcut).
      3. Thin synthetic hair strands (1-2px curved arcs, zero blur).
    """
    from PIL import ImageDraw

    r = rng if rng is not None else random
    do_ruler = (ruler_p > 0.0) and (r.random() < ruler_p)
    do_corner = (corner_vignette_p > 0.0) and (r.random() < corner_vignette_p)
    do_hair = (hair_p > 0.0) and (r.random() < hair_p)
    if not (do_ruler or do_corner or do_hair):
        return img

    out = img.copy()
    w, h = out.size
    side = min(w, h)

    if do_ruler:
        draw = ImageDraw.Draw(out)
        edge = r.choice(("top", "bottom", "left", "right"))
        # Subtle dark/gray ink ticks strictly within outer 7-11% border margin
        tick_shade = r.randint(25, 95)
        col = (tick_shade, tick_shade, tick_shade)
        margin = int(round(side * r.uniform(0.03, 0.07)))
        minor_len = max(4, int(round(side * r.uniform(0.018, 0.032))))
        major_len = int(round(minor_len * 1.7))
        step = max(6, int(round(side * r.uniform(0.022, 0.042))))
        span_start = int(round(side * r.uniform(0.08, 0.22)))
        span_end = int(round(side * r.uniform(0.78, 0.92)))
        lw = 1 if side < 320 else r.choice((1, 2))

        if edge in ("top", "bottom"):
            y0 = margin if edge == "top" else (h - 1 - margin)
            sgn = 1 if edge == "top" else -1
            draw.line([(span_start, y0), (span_end, y0)], fill=col, width=lw)
            for k, x in enumerate(range(span_start, span_end + 1, step)):
                tlen = major_len if (k % 5 == 0) else minor_len
                draw.line([(x, y0), (x, y0 + sgn * tlen)], fill=col, width=lw)
        else:
            x0 = margin if edge == "left" else (w - 1 - margin)
            sgn = 1 if edge == "left" else -1
            draw.line([(x0, span_start), (x0, span_end)], fill=col, width=lw)
            for k, y in enumerate(range(span_start, span_end + 1, step)):
                tlen = major_len if (k % 5 == 0) else minor_len
                draw.line([(x0, y), (x0 + sgn * tlen, y)], fill=col, width=lw)

    if do_hair:
        draw = ImageDraw.Draw(out)
        n_hairs = r.randint(2, 5)
        for _ in range(n_hairs):
            # Pick two points on different image borders and curve softly via quadratic Bezier
            x0, y0 = r.uniform(0, w - 1), r.uniform(0, h - 1)
            angle = r.uniform(0.0, 2.0 * math.pi)
            length = side * r.uniform(0.25, 0.75)
            x2 = max(0.0, min(w - 1.0, x0 + math.cos(angle) * length))
            y2 = max(0.0, min(h - 1.0, y0 + math.sin(angle) * length))
            mx = 0.5 * (x0 + x2) + r.uniform(-0.12, 0.12) * side
            my = 0.5 * (y0 + y2) + r.uniform(-0.12, 0.12) * side
            pts = []
            for t_i in range(9):
                t = t_i / 8.0
                px = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * mx + t ** 2 * x2
                py = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * my + t ** 2 * y2
                pts.append((px, py))
            shade = r.randint(20, 75)
            col = (shade + r.randint(0, 18), shade + r.randint(0, 10), shade)
            draw.line(pts, fill=col, width=r.choice((1, 2)))

    if do_corner:
        arr = np.asarray(out, dtype=np.float32)
        inner_r = r.uniform(0.86, 0.98)
        outer_r = min(1.38, inner_r + r.uniform(0.08, 0.22))
        min_gain = r.uniform(0.0, 0.40)  # 0.0 = black corner, >0 = soft dark vignette
        mask = _get_canonical_circle_mask(h, w, inner_r=inner_r, outer_r=outer_r)
        gain = min_gain + (1.0 - min_gain) * mask
        arr = np.clip(arr * gain + 0.5, 0.0, 255.0).astype(np.uint8)
        out = Image.fromarray(arr, mode="RGB")

    return out


_CIRCLE_MASK_CACHE: dict = {}


def _get_canonical_circle_mask(h: int, w: int, inner_r: float = 0.90, outer_r: float = 0.985) -> np.ndarray:
    """Cached smooth cosine-feathered circular aperture mask in [0, 1], shape (H, W, 1)."""
    key = (int(h), int(w), round(float(inner_r), 4), round(float(outer_r), 4))
    cached = _CIRCLE_MASK_CACHE.get(key)
    if cached is not None:
        return cached

    yy, xx = np.ogrid[:h, :w]
    cy = 0.5 * (h - 1)
    cx = 0.5 * (w - 1)
    rad = max(1.0, 0.5 * min(h, w))
    r = np.sqrt(((xx - cx) / rad) ** 2 + ((yy - cy) / rad) ** 2).astype(np.float32)

    ir = float(inner_r)
    orad = max(ir + 1e-4, float(outer_r))
    t = np.clip((r - ir) / (orad - ir), 0.0, 1.0)
    mask = (0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)
    mask[r <= ir] = 1.0
    mask[r >= orad] = 0.0
    mask3 = mask[:, :, None]
    if len(_CIRCLE_MASK_CACHE) >= 32:
        _CIRCLE_MASK_CACHE.clear()
    _CIRCLE_MASK_CACHE[key] = mask3
    return mask3


def apply_canonical_circle_mask(
    img: Image.Image,
    inner_r: float = 0.90,
    outer_r: float = 0.985,
) -> Image.Image:
    """
    Applies an identical soft-feathered circular dermoscope aperture to every image,
    eliminating inter-center circular-vignette shortcuts (BCN 44% vs VIDIR/MSK 0%)
    while trimming corner ink/ruler artifacts without hard 1px edge tells.
    """
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return img
    h, w = arr.shape[:2]
    mask = _get_canonical_circle_mask(h, w, inner_r=inner_r, outer_r=outer_r)
    out = np.clip(arr[:, :, :3] * mask + 0.5, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def is_native_circular_aperture(
    img: Image.Image,
    patch_frac: float = 0.12,
    black_frac_req: float = 0.90,
    luma_thr: int = 18,
) -> bool:
    """
    True if the image is ALREADY a circular dermoscope field inside a rectangle (e.g. BCN20000):
    all 4 corner patches (patch_frac of the short side) are >= black_frac_req pitch black.
    A circle inscribed in a square never reaches these corner patches, so real tissue cannot
    trigger this; dark lesions in a corner of a full-frame image do not reach 90% pitch black
    in all 4 corners simultaneously.
    """
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return False
    h, w = arr.shape[:2]
    p = max(4, int(round(min(h, w) * float(patch_frac))))
    dark = arr[:, :, :3].max(axis=2) <= int(luma_thr)
    corners = (dark[:p, :p], dark[:p, w - p:], dark[h - p:, :p], dark[h - p:, w - p:])
    return all(float(c.mean()) >= float(black_frac_req) for c in corners)


def standardize_to_circular_aperture(
    img: Image.Image,
    inner_r: float = 0.985,
    outer_r: float = 1.0,
) -> Tuple[Image.Image, bool]:
    """
    Brings every image to the SAME optical format as BCN: circular lens field + black corners.

    - Already circular (BCN-style, black corners): returned UNTOUCHED -> zero information lost.
    - Rectangular full-frame (VIDIR/MSK/...): center-square on the short side, then keep only the
      inscribed circle (diameter = short side) and blacken the 4 corners. The feather is only
      OUTWARD (0.985 -> 1.0), so every pixel inside r<0.985 is preserved exactly.
    Returns (image, was_native_circular).
    """
    if img.mode != "RGB":
        img = img.convert("RGB")
    if is_native_circular_aperture(img):
        return img, True
    w, h = img.size
    base = min(w, h)
    x0, y0 = (w - base) // 2, (h - base) // 2
    sq = img.crop((x0, y0, x0 + base, y0 + base))
    return apply_canonical_circle_mask(sq, inner_r=inner_r, outer_r=outer_r), False


def detect_lesion_roi_box(
    img: Image.Image,
    min_scale: float = 0.38,
    max_scale: float = 0.85,
    margin_factor: float = 1.80,
    jitter: bool = False,
    rng: Optional[random.Random] = None,
    luma_thr: int = 22,
) -> Tuple[int, int, int, int]:
    """
    Fast (<1 ms) deterministic optical lesion ROI locator inside the bright
    aperture (r <= 0.96) so only the outermost rim / corner ink never pulls the crop.

    Computes perceptual melanin + erythema deviation from perilesional healthy skin
    (80th-percentile RGB), finds the robust [5%, 95%] lesion core bounding box, and
    expands it by `margin_factor` to preserve surrounding healthy skin context.
    """
    w, h = img.size
    base = min(w, h)
    # Work on a centered square matching aspect_crop geometry for clean coordinate mapping
    sq_x0 = (w - base) // 2
    sq_y0 = (h - base) // 2

    # Fast 112x112 proxy for vectorized saliency (<0.8 ms)
    proxy_n = 112
    sq_crop = img.crop((sq_x0, sq_y0, sq_x0 + base, sq_y0 + base))
    small = sq_crop.resize((proxy_n, proxy_n), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)

    yy, xx = np.ogrid[:proxy_n, :proxy_n]
    c = 0.5 * (proxy_n - 1)
    rad = 0.5 * proxy_n
    in_circle = (((xx - c) / rad) ** 2 + ((yy - c) / rad) ** 2) <= (0.96 ** 2)
    valid = in_circle & (arr.max(axis=2) > float(luma_thr))

    r_rng = rng if rng is not None else random
    fallback_side = max(32, int(round(base * min(max_scale, max(min_scale, 0.72)))))

    if int(valid.sum()) < 64:
        fx0 = sq_x0 + (base - fallback_side) // 2
        fy0 = sq_y0 + (base - fallback_side) // 2
        return (fx0, fy0, fx0 + fallback_side, fy0 + fallback_side)

    skin_rgb = np.percentile(arr[valid], 80.0, axis=0)  # (3,)
    dr = np.maximum(0.0, skin_rgb[0] - arr[:, :, 0])
    dg = np.maximum(0.0, skin_rgb[1] - arr[:, :, 1])
    db = np.maximum(0.0, skin_rgb[2] - arr[:, :, 2])
    # Extra sensitivity on Green (hemoglobin/erythema) + Blue (melanin/vascular contrast)
    sal = np.sqrt(dr * dr + 1.3 * dg * dg + 1.1 * db * db)
    sal_valid = sal[valid]

    peak = float(np.percentile(sal_valid, 99.0))
    if peak < 12.0:
        fx0 = sq_x0 + (base - fallback_side) // 2
        fy0 = sq_y0 + (base - fallback_side) // 2
        return (fx0, fy0, fx0 + fallback_side, fy0 + fallback_side)

    thr = max(24.0, 0.48 * peak)
    sel_mask = valid & (sal >= thr)
    if int(sel_mask.sum()) < 12:
        q97 = float(np.percentile(sal_valid, 97.0))
        sel_mask = valid & (sal >= q97)

    ys, xs = np.nonzero(sel_mask)
    if len(xs) < 4:
        fx0 = sq_x0 + (base - fallback_side) // 2
        fy0 = sq_y0 + (base - fallback_side) // 2
        return (fx0, fy0, fx0 + fallback_side, fy0 + fallback_side)

    x0_p, x1_p = float(np.percentile(xs, 5.0)), float(np.percentile(xs, 95.0))
    y0_p, y1_p = float(np.percentile(ys, 5.0)), float(np.percentile(ys, 95.0))
    bw = max(12.0, x1_p - x0_p)
    bh = max(12.0, y1_p - y0_p)

    scale_frac = (max(bw, bh) * float(margin_factor)) / float(proxy_n)
    if jitter:
        scale_frac *= r_rng.uniform(0.92, 1.08)
    scale_frac = max(float(min_scale), min(float(max_scale), scale_frac))

    side = max(32, min(base, int(round(base * scale_frac))))
    cx = sq_x0 + (0.5 * (x0_p + x1_p) / float(proxy_n)) * base
    cy = sq_y0 + (0.5 * (y0_p + y1_p) / float(proxy_n)) * base
    if jitter:
        cx += r_rng.uniform(-0.06, 0.06) * side
        cy += r_rng.uniform(-0.06, 0.06) * side

    rx0 = max(0, min(w - side, int(round(cx - 0.5 * side))))
    ry0 = max(0, min(h - side, int(round(cy - 0.5 * side))))
    return (rx0, ry0, rx0 + side, ry0 + side)


def pil_to_medsiglip_tensor(img: Image.Image):
    """Exact SigLIP normalization: rescale [0,1], normalize mean=0.5, std=0.5 -> CHW float32."""
    arr = np.asarray(img, dtype=np.float32) * (1.0 / 255.0)
    mean = np.array(IMAGE_MEAN, dtype=np.float32)[None, None, :]
    std = np.array(IMAGE_STD, dtype=np.float32)[None, None, :]
    normed = (arr - mean) / std
    chw = np.transpose(normed, (2, 0, 1))
    if torch is not None:
        return torch.from_numpy(np.ascontiguousarray(chw))
    return np.ascontiguousarray(chw)


def get_tta_view_weights(tta_mode: str) -> List[float]:
    """Returns normalized view weights (summing to 1.0) for each deterministic TTA policy."""
    if tta_mode == "none":
        return [1.0]
    if tta_mode == "d4_4":
        return [0.25, 0.25, 0.25, 0.25]
    if tta_mode == "d4_8":
        return [0.125] * 8
    if tta_mode == "d4_4_multiscale":
        return [1.0 / 6.0] * 6
    if tta_mode in ("d4_4_ms8020", "d4_4_roi8020"):
        return [0.20, 0.20, 0.20, 0.20, 0.10, 0.10]
    if tta_mode in ("d4_8_ms8020", "d4_8_roi8020"):
        return [0.10] * 8 + [0.10, 0.10]
    raise ValueError(f"Unknown tta_mode: {tta_mode}")


class DermoscopicTransform:
    """Unified deterministic/stochastic dermoscopic transform for V5/V5.5 training & eval."""

    def __init__(self, cfg: ImagePipelineConfig, is_train: bool = False, skip_base_preprocess: bool = False):
        self.cfg = cfg
        self.is_train = bool(is_train)
        self.skip_base_preprocess = bool(skip_base_preprocess)

    def _preprocess_base(self, img: Image.Image) -> Image.Image:
        if img.mode != "RGB":
            img = img.convert("RGB")
        if self.skip_base_preprocess:
            # Even with prebaked Shades-of-Gray cache (896px), run tight optical diaphragm
            # crop if enabled so deep small-circle frames (e.g. >60% black) are cleanly fixed
            # without double-applying color constancy.
            if self.cfg.enable_tight_optical_fov:
                img, _ = safe_dermoscopic_border_crop(
                    img,
                    luma_threshold=self.cfg.border_luma_threshold,
                    min_preserved_ratio=self.cfg.border_min_preserved_ratio,
                    allow_deep_diaphragm_crop=True,
                    deep_min_preserved_ratio=self.cfg.deep_diaphragm_min_preserved_ratio,
                )
            return self._standardize_aperture(img)
        if self.cfg.enable_border_crop or self.cfg.enable_tight_optical_fov:
            img, _ = safe_dermoscopic_border_crop(
                img,
                luma_threshold=self.cfg.border_luma_threshold,
                min_preserved_ratio=self.cfg.border_min_preserved_ratio,
                allow_deep_diaphragm_crop=self.cfg.enable_tight_optical_fov,
                deep_min_preserved_ratio=self.cfg.deep_diaphragm_min_preserved_ratio,
            )
        if self.cfg.color_constancy_alpha > 0.0:
            img = shades_of_gray_color_constancy(
                img,
                power=self.cfg.color_constancy_power,
                alpha=self.cfg.color_constancy_alpha,
            )
        return self._standardize_aperture(img)

    def _standardize_aperture(self, img: Image.Image) -> Image.Image:
        """
        V5.5b optical standardization at BASE level (before any crop/zoom/ROI/D4):
        native circular fields (BCN) stay untouched; rectangular full-frame images become
        'BCN-like' (inscribed circle + black corners). Done once so train, eval and TTA agree.
        """
        if not self.cfg.enable_canonical_circle_mask:
            return img
        out, _ = standardize_to_circular_aperture(
            img,
            inner_r=self.cfg.canonical_circle_inner_r,
            outer_r=self.cfg.canonical_circle_outer_r,
        )
        return out

    def _finalize_pil(self, sq: Image.Image) -> Image.Image:
        """Passthrough (V5.5b): the circular aperture is now standardized once in _preprocess_base."""
        return sq

    def preprocess_for_visual_audit(self, img: Image.Image) -> Image.Image:
        """Exact deterministic PIL view fed to the model at eval time (for visual attention panels)."""
        base = self._preprocess_base(img)
        sq = aspect_preserving_square(base, self.cfg.image_size, mode=self.cfg.geometry_mode)
        return self._finalize_pil(sq)

    def __call__(self, img: Image.Image):
        img = self._preprocess_base(img)
        if self.is_train:
            use_roi = (self.cfg.roi_train_prob > 0.0) and (random.random() < self.cfg.roi_train_prob)
            if use_roi:
                box = detect_lesion_roi_box(
                    img,
                    min_scale=self.cfg.roi_min_scale,
                    max_scale=self.cfg.roi_max_scale,
                    margin_factor=self.cfg.roi_margin_factor,
                    jitter=True,
                )
                sq = img.crop(box).resize((self.cfg.image_size, self.cfg.image_size), resample=Image.Resampling.LANCZOS)
            elif self.cfg.geometry_mode == "aspect_crop":
                w, h = img.size
                box = sample_conservative_rrc_box(
                    w, h,
                    scale_min=self.cfg.rrc_scale_min,
                    scale_max=self.cfg.rrc_scale_max,
                    ratio_min=self.cfg.rrc_ratio_min,
                    ratio_max=self.cfg.rrc_ratio_max,
                )
                sq = img.crop(box).resize((self.cfg.image_size, self.cfg.image_size), resample=Image.Resampling.LANCZOS)
            else:
                sq = aspect_preserving_square(img, self.cfg.image_size, mode=self.cfg.geometry_mode)

            if self.cfg.enable_d4_symmetry:
                sq = apply_d4_transform(sq, random.randint(0, 7))

            if self.cfg.enable_illuminant_jitter and random.random() < self.cfg.illuminant_jitter_p:
                sq = apply_physical_illuminant_jitter(
                    sq,
                    channel_gain_delta=self.cfg.illuminant_channel_gain_delta,
                    gamma_delta=self.cfg.illuminant_gamma_delta,
                    contrast_delta=self.cfg.illuminant_contrast_delta,
                )
            if self.cfg.enable_artifact_aug:
                sq = apply_synthetic_dermoscopic_artifacts(
                    sq,
                    ruler_p=self.cfg.artifact_ruler_p,
                    corner_vignette_p=self.cfg.artifact_corner_vignette_p,
                    hair_p=self.cfg.artifact_hair_p,
                )
            sq = self._finalize_pil(sq)
            return pil_to_medsiglip_tensor(sq)
        else:
            sq = aspect_preserving_square(img, self.cfg.image_size, mode=self.cfg.geometry_mode)
            sq = self._finalize_pil(sq)
            return pil_to_medsiglip_tensor(sq)

    def build_tta_views(self, img: Image.Image, tta_mode: Optional[str] = None) -> List:
        """Builds deterministic TTA views as a list of MedSigLIP tensors."""
        mode = tta_mode or self.cfg.eval_tta_mode
        base = self._preprocess_base(img)
        global_sq = self._finalize_pil(aspect_preserving_square(base, self.cfg.image_size, mode=self.cfg.geometry_mode))

        def _center_zoom_pair() -> List[Image.Image]:
            w, h = base.size
            s = max(32, int(round(min(w, h) * self.cfg.multiscale_zoom_ratio)))
            x0, y0 = (w - s) // 2, (h - s) // 2
            zoom_sq = self._finalize_pil(
                base.crop((x0, y0, x0 + s, y0 + s)).resize(
                    (self.cfg.image_size, self.cfg.image_size), resample=Image.Resampling.LANCZOS
                )
            )
            return [zoom_sq, apply_d4_transform(zoom_sq, 4)]

        def _guided_roi_pair() -> List[Image.Image]:
            box = detect_lesion_roi_box(
                base,
                min_scale=self.cfg.roi_min_scale,
                max_scale=self.cfg.roi_max_scale,
                margin_factor=self.cfg.roi_margin_factor,
                jitter=False,
            )
            roi_sq = self._finalize_pil(
                base.crop(box).resize(
                    (self.cfg.image_size, self.cfg.image_size), resample=Image.Resampling.LANCZOS
                )
            )
            return [roi_sq, apply_d4_transform(roi_sq, 4)]

        if mode == "none":
            views = [global_sq]
        elif mode == "d4_4":
            views = [apply_d4_transform(global_sq, k) for k in (0, 1, 2, 3)]
        elif mode == "d4_8":
            views = [apply_d4_transform(global_sq, k) for k in range(8)]
        elif mode in ("d4_4_multiscale", "d4_4_ms8020"):
            views = [apply_d4_transform(global_sq, k) for k in (0, 1, 2, 3)] + _center_zoom_pair()
        elif mode == "d4_8_ms8020":
            views = [apply_d4_transform(global_sq, k) for k in range(8)] + _center_zoom_pair()
        elif mode == "d4_4_roi8020":
            views = [apply_d4_transform(global_sq, k) for k in (0, 1, 2, 3)] + _guided_roi_pair()
        elif mode == "d4_8_roi8020":
            views = [apply_d4_transform(global_sq, k) for k in range(8)] + _guided_roi_pair()
        else:
            raise ValueError(f"Unknown tta_mode: {mode}")

        return [pil_to_medsiglip_tensor(v) for v in views]

    def build_multiview_b2_pil(self, img: Image.Image) -> List[Image.Image]:
        """
        Extracts 6 deterministic multi-scale dermoscopic views directly from native
        resolution (after conservative black-border crop + optional Shades-of-Gray):
          v0: global aspect-preserved view (full lesion + perilesional healthy skin)
          v1: center tight zoom (multiview_zoom_ratio of short side -> lesion core & borders)
          v2..v5: 2x2 overlapping high-resolution quadrant grid (preserves fine pigment
                  network, dots/globules, vascular structures, blue-white veil without
                  destructive single-pass downsampling).
        """
        base = self._preprocess_base(img)
        target = self.cfg.image_size

        # v0: global context
        v0_global = aspect_preserving_square(base, target, mode=self.cfg.geometry_mode)

        # Anchor square ROI on native image for v1 and 2x2 tiles
        w, h = base.size
        side = min(w, h)
        sq_x0 = (w - side) // 2
        sq_y0 = (h - side) // 2
        native_sq = base.crop((sq_x0, sq_y0, sq_x0 + side, sq_y0 + side))

        # v1: center tight zoom
        z_side = max(32, int(round(side * float(self.cfg.multiview_zoom_ratio))))
        zx0 = (side - z_side) // 2
        zy0 = (side - z_side) // 2
        v1_zoom = native_sq.crop((zx0, zy0, zx0 + z_side, zy0 + z_side)).resize(
            (target, target), resample=Image.Resampling.LANCZOS
        )

        # v2..v5: 2x2 overlapping high-resolution quadrant tiles
        ov = float(self.cfg.multiview_tile_overlap)
        tile_side = max(32, min(side, int(round(side * (0.5 + 0.5 * ov)))))
        coords = [
            (0, 0),
            (side - tile_side, 0),
            (0, side - tile_side),
            (side - tile_side, side - tile_side),
        ]
        tiles = [
            native_sq.crop((tx, ty, tx + tile_side, ty + tile_side)).resize(
                (target, target), resample=Image.Resampling.LANCZOS
            )
            for tx, ty in coords
        ]
        return [v0_global, v1_zoom] + tiles

    def build_multiview_b2_views(self, img: Image.Image) -> List:
        """Returns 6 MedSigLIP-normalized tensors for Stage-2 Gated Multi-View Tiling (B2)."""
        return [pil_to_medsiglip_tensor(v) for v in self.build_multiview_b2_pil(img)]


MULTIVIEW_B2_NAMES: Tuple[str, ...] = (
    "v0_global",
    "v1_center_zoom",
    "v2_tile_tl",
    "v3_tile_tr",
    "v4_tile_bl",
    "v5_tile_br",
)
