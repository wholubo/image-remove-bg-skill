#!/usr/bin/env python3
"""
Image Background Removal - AI + HSV Hybrid + Decontamination

Algorithm: InSPyReNet (AI) + HSV color segmentation + mask fusion
           + distance-transform feathering + color decontamination + pink validation

Usage:
    python remove_bg.py <input_dir> [--suffix _nobg] [--mode base] [--no-jit]

Requirements:
    pip install transparent-background opencv-python Pillow numpy
"""
import os
import sys
import time
import argparse

# --- Dependency check ---
DEPS = {
    'cv2': 'opencv-python',
    'numpy': 'numpy',
    'PIL': 'Pillow',
}
missing = []
for mod, pkg in DEPS.items():
    try:
        __import__(mod)
    except ImportError:
        missing.append(pkg)

if missing:
    print(f"[ERROR] Missing dependencies: {', '.join(missing)}")
    print(f"[FIX]   Run: pip install {', '.join(missing)}")
    sys.exit(1)

try:
    from transparent_background import Remover
except ImportError:
    print("[ERROR] Missing: transparent-background")
    print("[FIX]   Run: pip install transparent-background")
    sys.exit(1)

import cv2
import numpy as np
from PIL import Image


# =====================================================================
# Unicode-safe image reading (handles Chinese characters in paths)
# =====================================================================

def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    """OpenCV imread that handles Unicode paths on Windows."""
    with open(path, 'rb') as f:
        data = bytearray(f.read())
    return cv2.imdecode(np.asarray(data, dtype=np.uint8), flags)


# =====================================================================
# Background Color Detection
# =====================================================================

def detect_background_color(img_bgr, edge_margin_ratio=0.15):
    """
    Automatically detect background color from image edges/corners.

    Strategy: sample pixels from the outer edge band of the image,
    compute median color as background center, derive HSV range.

    Returns:
        bg_hsv_lower: np.array [H_lo, S_lo, V_lo] (uint8)
        bg_hsv_upper: np.array [H_hi, S_hi, V_hi] (uint8)
        bg_rgb:       np.array [R, G, B] (float32) - estimated center color
        bg_bgr:       np.array [B, G, R] (float32) - for OpenCV operations
    """
    h, w = img_bgr.shape[:2]
    margin = int(min(h, w) * edge_margin_ratio)

    # Collect samples from edges (top, bottom, left, right bands)
    samples = []

    # Top edge band
    for y in range(0, margin):
        for x in range(0, w, max(1, w // 50)):
            samples.append(img_bgr[y, x])

    # Bottom edge band
    for y in range(h - margin, h):
        for x in range(0, w, max(1, w // 50)):
            samples.append(img_bgr[y, x])

    # Left edge band
    for y in range(margin, h - margin, max(1, h // 50)):
        for x in range(0, margin):
            samples.append(img_bgr[y, x])

    # Right edge band
    for y in range(margin, h - margin, max(1, h // 50)):
        for x in range(w - margin, w):
            samples.append(img_bgr[y, x])

    if not samples:
        print("[WARN] No edge samples found, using fallback")
        return None

    samples = np.array(samples, dtype=np.float32)

    # Median as center color
    center_bgr = np.median(samples, axis=0)

    # Convert to HSV for range calculation
    center_px = np.array([[center_bgr]], dtype=np.uint8)
    center_hsv = cv2.cvtColor(center_px, cv2.COLOR_BGR2HSV)[0][0]

    # Derive HSV range with padding
    H_PAD = 15
    S_PAD = 60
    V_PAD = 50

    bg_hsv_lower = np.array([
        max(0, int(center_hsv[0]) - H_PAD),
        max(0, int(center_hsv[1]) - S_PAD),
        max(0, int(center_hsv[2]) - V_PAD)
    ], dtype=np.uint8)
    bg_hsv_upper = np.array([
        min(179, int(center_hsv[0]) + H_PAD),
        min(255, int(center_hsv[1]) + S_PAD),
        min(255, int(center_hsv[2]) + V_PAD)
    ], dtype=np.uint8)

    # Convert center BGR to RGB (for decontamination formula)
    center_rgb = np.array([center_bgr[2], center_bgr[1], center_bgr[0]], dtype=np.float32)

    # Report
    bg_pct = _calc_bg_pct(img_bgr, bg_hsv_lower, bg_hsv_upper)
    print(f"[BG]  Center BGR: ({center_bgr[0]:.0f}, {center_bgr[1]:.0f}, {center_bgr[2]:.0f})")
    print(f"[BG]  Center RGB: ({center_rgb[0]:.0f}, {center_rgb[1]:.0f}, {center_rgb[2]:.0f})")
    print(f"[BG]  HSV range: H[{bg_hsv_lower[0]}-{bg_hsv_upper[0]}]"
          f" S[{bg_hsv_lower[1]}-{bg_hsv_upper[1]}]"
          f" V[{bg_hsv_lower[2]}-{bg_hsv_upper[2]}]")
    print(f"[BG]  Background coverage: {bg_pct:.1f}%")

    return bg_hsv_lower, bg_hsv_upper, center_rgb, center_bgr


def _calc_bg_pct(img_bgr, hsv_lower, hsv_upper):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    bg_mask = cv2.inRange(hsv, hsv_lower, hsv_upper)
    return cv2.countNonZero(bg_mask) / (img_bgr.shape[0] * img_bgr.shape[1]) * 100


# =====================================================================
# Mask Creation
# =====================================================================

def create_hsv_mask(img_bgr, bg_hsv_lower, bg_hsv_upper):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    bg_mask = cv2.inRange(hsv, bg_hsv_lower, bg_hsv_upper)
    kernel = np.ones((7, 7), np.uint8)
    bg_mask = cv2.morphologyEx(bg_mask, cv2.MORPH_CLOSE, kernel)
    bg_mask = cv2.morphologyEx(bg_mask, cv2.MORPH_OPEN, kernel)
    return cv2.bitwise_not(bg_mask)


def feather_mask_distance(binary_mask, feather_px=4):
    dist = cv2.distanceTransform(binary_mask, cv2.DIST_L2, 5)
    alpha = np.clip(dist / feather_px, 0, 1) * 255
    alpha = alpha.astype(np.uint8)
    alpha[binary_mask > 0] = 255
    alpha[binary_mask == 0] = 0
    return alpha


# =====================================================================
# Decontamination
# =====================================================================

def defringe_and_validate(img_rgb, alpha_mask, bg_rgb, pink_threshold=80):
    """
    Color decontamination + validation.

    Pass 1: Mathematical unmixing  F = (C - B*(1-a)) / a
    Pass 2: Pink validation - pixels still close to BG after decontamination
            are set to fully transparent (they are essentially background)
    Pass 3: alpha=0 pixels -> RGB=(0,0,0)
    """
    result = img_rgb.astype(np.float32).copy()
    mask_f = alpha_mask.astype(np.float32) / 255.0

    # Pass 1: Unmixing
    fg = mask_f > 0.01
    if fg.any():
        alpha_vals = mask_f[fg]
        pixels = result[fg]
        decont = (pixels - bg_rgb[None, :] * (1.0 - alpha_vals[:, None])) / np.maximum(alpha_vals[:, None], 0.05)
        result[fg] = np.clip(decont, 0, 255)

    # Pass 2: Pink validation
    decont_fg = fg.copy()
    if decont_fg.any():
        decont_px = result[decont_fg]
        dist_to_bg = np.sqrt(np.sum((decont_px - bg_rgb[None, :]) ** 2, axis=1))
        still_pink = dist_to_bg < pink_threshold

        if still_pink.any():
            result[decont_fg][still_pink] = 0.0
            alpha_mask = alpha_mask.copy()
            fg_coords = np.where(decont_fg)
            pink_indices = np.where(still_pink)[0]
            for idx in pink_indices:
                y, x = fg_coords[0][idx], fg_coords[1][idx]
                alpha_mask[y, x] = 0

    # Pass 3: alpha=0 -> black
    zero = alpha_mask < 5
    result[zero] = 0.0

    return np.clip(result, 0, 255).astype(np.uint8), alpha_mask


# =====================================================================
# Image Processing
# =====================================================================

def detect_device():
    """Auto-detect GPU availability."""
    try:
        import torch
        if torch.cuda.is_available():
            print("[DEV] GPU detected, using CUDA")
            return 'cuda'
        else:
            print("[DEV] No CUDA GPU, using CPU")
            return 'cpu'
    except ImportError:
        print("[DEV] PyTorch not available, using CPU")
        return 'cpu'


def process_image(remover, filename, bg_hsv_lower, bg_hsv_upper, bg_rgb, suffix):
    output_name = os.path.splitext(filename)[0] + suffix + '.png'
    if os.path.exists(output_name):
        return 'skip'

    img_pil = Image.open(filename).convert('RGB')
    img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    # AI mask
    ai_result = remover.process(img_pil, type='rgba')
    ai_mask = np.array(ai_result)[:, :, 3]

    # HSV mask
    hsv_mask_binary = create_hsv_mask(img_cv, bg_hsv_lower, bg_hsv_upper)

    # HSV-extra region (elements AI missed)
    ai_fg = ai_mask > 10
    hsv_fg = hsv_mask_binary > 0
    hsv_extra = hsv_fg & ~ai_fg

    # Feather HSV-extra with distance transform
    hsv_extra_bin = (hsv_extra.astype(np.uint8)) * 255
    hsv_extra_feathered = feather_mask_distance(hsv_extra_bin, feather_px=4)

    # Final alpha = max(AI, HSV-extra)
    final_alpha = np.maximum(ai_mask, hsv_extra_feathered)
    kernel = np.ones((3, 3), np.uint8)
    final_alpha = cv2.morphologyEx(final_alpha, cv2.MORPH_CLOSE, kernel)

    # Decontamination + validation
    img_rgb = np.array(img_pil, dtype=np.float32)

    # Use local BG estimate if possible, fallback to detected center
    bg_region = final_alpha < 10
    if np.sum(bg_region) > 100:
        bg_local = np.median(img_rgb[bg_region], axis=0).astype(np.float32)
    else:
        bg_local = bg_rgb

    clean_rgb, clean_alpha = defringe_and_validate(img_rgb, final_alpha, bg_local, pink_threshold=80)

    # Compose RGBA
    result_np = np.dstack([clean_rgb, clean_alpha])
    result_np[result_np[:, :, 3] < 5] = [0, 0, 0, 0]
    result_np[result_np[:, :, 3] >= 250, 3] = 255

    Image.fromarray(result_np, 'RGBA').save(output_name)
    return 'ok'


def process_single(remover, input_path, output_path, bg_hsv_lower, bg_hsv_upper, bg_rgb):
    """Process a single image file."""
    img_pil = Image.open(input_path).convert('RGB')
    img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    ai_result = remover.process(img_pil, type='rgba')
    ai_mask = np.array(ai_result)[:, :, 3]

    hsv_mask_binary = create_hsv_mask(img_cv, bg_hsv_lower, bg_hsv_upper)

    ai_fg = ai_mask > 10
    hsv_fg = hsv_mask_binary > 0
    hsv_extra = hsv_fg & ~ai_fg

    hsv_extra_bin = (hsv_extra.astype(np.uint8)) * 255
    hsv_extra_feathered = feather_mask_distance(hsv_extra_bin, feather_px=4)

    final_alpha = np.maximum(ai_mask, hsv_extra_feathered)
    kernel = np.ones((3, 3), np.uint8)
    final_alpha = cv2.morphologyEx(final_alpha, cv2.MORPH_CLOSE, kernel)

    img_rgb = np.array(img_pil, dtype=np.float32)
    bg_region = final_alpha < 10
    if np.sum(bg_region) > 100:
        bg_local = np.median(img_rgb[bg_region], axis=0).astype(np.float32)
    else:
        bg_local = bg_rgb

    clean_rgb, clean_alpha = defringe_and_validate(img_rgb, final_alpha, bg_local, pink_threshold=80)

    result_np = np.dstack([clean_rgb, clean_alpha])
    result_np[result_np[:, :, 3] < 5] = [0, 0, 0, 0]
    result_np[result_np[:, :, 3] >= 250, 3] = 255

    Image.fromarray(result_np, 'RGBA').save(output_path)


# =====================================================================
# Main
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description='Remove image background (AI+HSV hybrid)')
    parser.add_argument('input', help='Input directory or single image file path')
    parser.add_argument('--suffix', default='_nobg', help='Output filename suffix (default: _nobg)')
    parser.add_argument('--mode', default='base', choices=['base', 'fast', 'base-nightly'],
                        help='AI model mode (default: base)')
    parser.add_argument('--no-jit', action='store_true', help='Disable JIT optimization')
    parser.add_argument('--device', default=None, choices=['cpu', 'cuda'], help='Force device')
    args = parser.parse_args()

    sep = '=' * 58
    print(sep)
    print('  Image Background Removal - AI + HSV Hybrid')
    print(f'  Mode: {args.mode}  |  JIT: {not args.no_jit}')
    print(sep)

    # Determine input type
    input_path = args.input
    is_single = os.path.isfile(input_path)
    is_dir = os.path.isdir(input_path)

    if not is_single and not is_dir:
        print(f"[ERROR] Path not found: {input_path}")
        sys.exit(1)

    # --- Step 1: Analyze background color ---
    print('\n[1/4] Analyzing background color...')
    if is_dir:
        # Use first image for BG detection
        files = sorted([f for f in os.listdir(input_path)
                        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))
                        and args.suffix not in f])
        if not files:
            print('[ERROR] No image files found')
            sys.exit(1)
        sample_file = os.path.join(input_path, files[0])
    else:
        sample_file = input_path

    sample_cv = imread_unicode(sample_file)
    if sample_cv is None:
        print(f"[ERROR] Cannot read: {sample_file}")
        sys.exit(1)

    bg_info = detect_background_color(sample_cv)
    if bg_info is None:
        print('[ERROR] Background detection failed')
        sys.exit(1)

    bg_hsv_lower, bg_hsv_upper, bg_rgb, bg_bgr = bg_info

    # --- Step 2: Load AI model ---
    print('\n[2/4] Loading AI model...')
    device = args.device or detect_device()
    use_jit = not args.no_jit
    t0 = time.time()
    remover = Remover(mode=args.mode, jit=use_jit, device=device)
    print(f'  Loaded ({time.time() - t0:.1f}s)')

    # --- Step 3: Process images ---
    print('\n[3/4] Processing...')
    total_start = time.time()
    ok = skip = fail = 0

    if is_dir:
        os.chdir(input_path)
        for i, filename in enumerate(files, 1):
            ts = time.time()
            try:
                result = process_image(remover, filename, bg_hsv_lower, bg_hsv_upper, bg_rgb, args.suffix)
                elapsed = time.time() - ts
                tag = 'OK' if result == 'ok' else 'SKIP'
                print(f'  [{i}/{len(files)}] [{tag}] {filename} ({elapsed:.1f}s)')
                if result == 'ok':
                    ok += 1
                else:
                    skip += 1
            except Exception as e:
                fail += 1
                print(f'  [{i}/{len(files)}] [FAIL] {filename}: {e}')
    else:
        # Single file
        output_path = os.path.splitext(input_path)[0] + args.suffix + '.png'
        try:
            process_single(remover, input_path, output_path, bg_hsv_lower, bg_hsv_upper, bg_rgb)
            ok += 1
            print(f'  [OK] {input_path} -> {output_path}')
        except Exception as e:
            fail += 1
            print(f'  [FAIL] {input_path}: {e}')

    # --- Step 4: Summary ---
    total_time = time.time() - total_start
    print(f'\n[4/4] Complete! {total_time:.1f}s')
    print(f'  OK: {ok}  |  Skip: {skip}  |  Fail: {fail}')
    print(sep)


if __name__ == '__main__':
    main()