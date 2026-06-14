#!/usr/bin/env python3
"""
Background Color Analyzer - Detect dominant background color of an image.

Usage:
    python analyze_bg_color.py <image_path>

Output:
    - Background center color (RGB, BGR, HSV)
    - Recommended HSV range for cv2.inRange
    - Background coverage percentage
"""
import os
import sys
import argparse

try:
    import cv2
    import numpy as np
    from PIL import Image
except ImportError as e:
    print(f"[ERROR] Missing dependency: {e.name}")
    print("[FIX]   Run: pip install opencv-python numpy Pillow")
    sys.exit(1)


def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    """OpenCV imread that handles Unicode paths on Windows."""
    with open(path, 'rb') as f:
        data = bytearray(f.read())
    return cv2.imdecode(np.asarray(data, dtype=np.uint8), flags)


def detect_background_color(img_bgr, edge_margin_ratio=0.15):
    h, w = img_bgr.shape[:2]
    margin = int(min(h, w) * edge_margin_ratio)

    samples = []
    # Top edge
    for y in range(0, margin):
        for x in range(0, w, max(1, w // 50)):
            samples.append(img_bgr[y, x])
    # Bottom edge
    for y in range(h - margin, h):
        for x in range(0, w, max(1, w // 50)):
            samples.append(img_bgr[y, x])
    # Left edge
    for y in range(margin, h - margin, max(1, h // 50)):
        for x in range(0, margin):
            samples.append(img_bgr[y, x])
    # Right edge
    for y in range(margin, h - margin, max(1, h // 50)):
        for x in range(w - margin, w):
            samples.append(img_bgr[y, x])

    if not samples:
        return None

    samples = np.array(samples, dtype=np.float32)
    center_bgr = np.median(samples, axis=0)

    center_px = np.array([[center_bgr]], dtype=np.uint8)
    center_hsv = cv2.cvtColor(center_px, cv2.COLOR_BGR2HSV)[0][0]

    H_PAD, S_PAD, V_PAD = 15, 60, 50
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

    center_rgb = np.array([center_bgr[2], center_bgr[1], center_bgr[0]], dtype=np.float32)

    return {
        'center_rgb': center_rgb,
        'center_bgr': center_bgr,
        'center_hsv': center_hsv,
        'hsv_lower': bg_hsv_lower,
        'hsv_upper': bg_hsv_upper,
        'samples_count': len(samples),
    }


def main():
    parser = argparse.ArgumentParser(description='Analyze image background color')
    parser.add_argument('image', help='Path to image file')
    parser.add_argument('--margin', type=float, default=0.15,
                        help='Edge margin ratio (default: 0.15)')
    args = parser.parse_args()

    img_cv = imread_unicode(args.image)
    if img_cv is None:
        print(f"[ERROR] Cannot read: {args.image}")
        sys.exit(1)

    result = detect_background_color(img_cv, args.margin)
    if result is None:
        print("[ERROR] Detection failed")
        sys.exit(1)

    h, w = img_cv.shape[:2]
    hsv_img = cv2.cvtColor(img_cv, cv2.COLOR_BGR2HSV)
    bg_mask = cv2.inRange(hsv_img, result['hsv_lower'], result['hsv_upper'])
    bg_pct = cv2.countNonZero(bg_mask) / (h * w) * 100

    # Also show top-5 most common edge colors
    edge_pixels = []
    margin = int(min(h, w) * args.margin)
    for y in range(0, margin):
        for x in range(0, w, max(1, w // 20)):
            edge_pixels.append(tuple(img_cv[y, x]))
    for y in range(h - margin, h):
        for x in range(0, w, max(1, w // 20)):
            edge_pixels.append(tuple(img_cv[y, x]))

    from collections import Counter
    top_colors = Counter(edge_pixels).most_common(5)

    print("=" * 50)
    print("  Background Color Analysis Report")
    print("=" * 50)
    print(f"\n  Image: {args.image}")
    print(f"  Size: {w} x {h}")
    print(f"  Edge margin: {args.margin * 100:.0f}% ({margin}px)")
    print(f"  Samples: {result['samples_count']}")

    print(f"\n[Center Color]")
    c = result['center_rgb']
    print(f"  RGB: ({c[0]:.0f}, {c[1]:.0f}, {c[2]:.0f})")
    c = result['center_bgr']
    print(f"  BGR: ({c[0]:.0f}, {c[1]:.0f}, {c[2]:.0f})")
    h, s, v = result['center_hsv']
    print(f"  HSV: ({h}, {s}, {v})")

    print(f"\n[Recommended HSV Range for cv2.inRange]")
    lo = result['hsv_lower']
    hi = result['hsv_upper']
    print(f"  lower = np.array([{lo[0]}, {lo[1]}, {lo[2]}], dtype=np.uint8)")
    print(f"  upper = np.array([{hi[0]}, {hi[1]}, {hi[2]}], dtype=np.uint8)")

    print(f"\n[Background Coverage]")
    print(f"  {bg_pct:.1f}% of image matches background color range")

    print(f"\n[Top-5 Edge Colors (BGR)]")
    for color, count in top_colors:
        b, g, r = color
        print(f"  BGR({b},{g},{r}) = RGB({r},{g},{b})  count={count}")

    # Save debug visualization
    debug_path = os.path.splitext(args.image)[0] + '_bg_debug.jpg'
    mask_viz = np.zeros_like(img_cv)
    mask_viz[bg_mask > 0] = (0, 255, 255)  # yellow = background
    overlay = cv2.addWeighted(img_cv, 0.6, mask_viz, 0.4, 0)
    cv2.imwrite(debug_path, overlay)
    print(f"\n[Debug] Visualization saved: {debug_path}")
    print("=" * 50)


if __name__ == '__main__':
    main()