# Background Removal Algorithm Detail

## Pipeline Overview

```
Input Image
    │
    ├── [AI Path] ── InSPyReNet ──→ AI Mask (soft alpha, main subject)
    │
    ├── [HSV Path] ── Color Detection ──→ HSV Mask (binary, all non-BG elements)
    │                                    │
    │                                    └─ Mask Fusion ──→ Combined Mask
    │                                    │   (AI mask UNION HSV mask)
    │                                    │   AI edges: preserved (soft alpha)
    │                                    │   HSV-extra edges: distance-transform feathered
    │
    └─ [Decontamination] ── Color Unmixing ──→ Clean RGB
                            │   F = (C - B*(1-α)) / α
                            │
                            └─ Pink Validation ──→ Final RGBA
                                (still-pink pixels → transparent)
```

## Step 1: AI Background Removal (InSPyReNet)

**Model**: InSPyReNet (ACCV 2022 paper), implemented in `transparent-background` Python package.

**What it does**:
- Uses a Swin Transformer backbone to predict a saliency map
- Outputs RGBA image with soft alpha channel (0-255 gradient at edges)
- Detects the "most salient" (prominent) foreground subject

**Limitation**: Only detects the MAIN subject. Small isolated foreground elements (coins, ribbons, floating text) that are visually separate from the main subject are classified as background and removed.

**Modes**:
| Mode | Resolution | Quality | Speed | Best For |
|------|-----------|---------|-------|----------|
| `base` | 1024x1024 | Best | Moderate | Production use |
| `fast` | 384x384 | Lower | Fast | Quick preview |
| `base-nightly` | 1024x1024 | Experimental | Moderate | Latest features |

## Step 2: HSV Color Segmentation

**Purpose**: Capture ALL foreground elements, including small isolated objects AI missed.

**Algorithm**:
1. Convert image from BGR to HSV color space
2. Detect background color from image edges/corners (median of edge pixel HSV values)
3. Create binary mask using `cv2.inRange(hsv, lower, upper)` where pixels within the BG color range are marked
4. Apply morphological operations:
   - **MORPH_CLOSE** (dilate then erode): Fill small holes in background regions
   - **MORPH_OPEN** (erode then dilate): Remove noise spots in foreground
5. Invert mask: background=0, foreground=255

**HSV Range Calculation**:
- Center HSV = median of edge pixel HSV values
- Padding: H ±15, S ±60, V ±50
- These values accommodate background color variations (shadows, gradients, slight hue shifts)

**Why HSV instead of RGB**:
HSV separates color hue from brightness, making it more robust to:
- Lighting variations across the background
- Shadows and highlights
- Slightly different background shades

## Step 3: Mask Fusion

**Strategy**: AI mask UNION HSV mask, but with different edge treatment for each.

```
Combined Mask = max(AI_mask, HSV_extra_feathered)
```

**AI mask edges**: Preserved exactly as-is (soft alpha gradient, already high quality)

**HSV-extra edges** (elements AI missed):
- Identified as: HSV foreground minus AI foreground
- Feathered using **distance transform** (`cv2.distanceTransform`)
- Each pixel's alpha = distance to nearest foreground boundary / feather_px
- Creates natural soft transition from alpha=255 (inside) to alpha=0 (outside)

**Why distance transform instead of Gaussian blur**:
- Gaussian blur on a binary mask creates a wide transition zone with unreliable alpha values
- Distance transform creates a precise, narrow feathered edge
- Alpha values are geometrically accurate (proportional to distance from boundary)

**Final cleanup**: Small morphological close operation (3x3 kernel) to fill tiny gaps.

## Step 4: Color Decontamination (Defringing)

**Problem**: Edge pixels in the original image are a MIX of foreground color and background color:
```
observed_pixel = foreground_color × alpha + background_color × (1 - alpha)
```

**Solution**: Mathematically UNMIX using the known background color:
```
foreground_color = (observed_pixel - background_color × (1 - alpha)) / alpha
```

This is the **color unmixing formula** (Chuang et al., 2001). When we know:
- The observed pixel color (C)
- The background color (B)
- The alpha value (α)

We can recover the true foreground color (F).

**Implementation**:
- Applied to all pixels where alpha > 0.01 (any foreground pixel)
- Alpha values clamped to minimum 0.05 to prevent division instability
- Result clipped to [0, 255] range

**Why this matters**: Without decontamination, edges show a "halo" of the background color mixed in. For example, pink background → pink fringe on foreground edges. The formula strips this contamination mathematically.

## Step 5: Pink Validation

**Problem**: Some pixels at the boundary of HSV-added regions (coins/ribbons) are almost entirely background color. Their original color is nearly identical to the background. Decontamination can't recover useful foreground color because there's essentially no foreground information.

**Mathematical proof**: If C ≈ B (original pixel is nearly all background), then:
```
F = (C - B*(1-α)) / α ≈ (B - B*(1-α)) / α = B*α / α = B
```
The "decontaminated" color IS STILL THE BACKGROUND COLOR. No foreground information exists.

**Solution**: After decontamination, check each pixel's distance to the background color. If distance < threshold (default: 80), the pixel is essentially background → set alpha to 0 (fully transparent).

**Threshold tuning**:
- Higher threshold (e.g., 100): More aggressive, removes more potential fringe, but may clip legitimate foreground colors that happen to be similar to background
- Lower threshold (e.g., 50): More conservative, keeps more pixels, but may leave slight color contamination
- Default 80: Good balance for most solid-color backgrounds

## Background Color Auto-Detection

**Algorithm**:
1. Define edge margin = 15% of smaller image dimension
2. Sample pixels from 4 edge bands (top, bottom, left, right) at regular intervals
3. Compute median color across all samples (robust to foreground bleed at edges)
4. Convert median to HSV
5. Derive range: H ±15, S ±60, V ±50
6. Report background coverage percentage (should be >40% for a solid background)

**Why median instead of mean**: Mean is sensitive to outlier pixels (foreground elements bleeding into the edge band). Median is robust — even if 30% of edge pixels are foreground, the median still represents the true background.

**Why edge sampling instead of full-image**: The background should dominate the edges of the image. Sampling edges avoids foreground bias from center regions.

## Parameter Tuning Guide

### HSV Padding (for background detection accuracy)

| Parameter | Default | Increase If | Decrease If |
|-----------|---------|-------------|-------------|
| H_PAD | 15 | Background has wide hue variation | Too much foreground classified as background |
| S_PAD | 60 | Background saturation varies (shadows) | Saturated foreground elements being removed |
| V_PAD | 50 | Background brightness varies (gradient) | Bright foreground being classified as background |

### Feather Width (for HSV-extra edge softness)

| Parameter | Default | Effect |
|-----------|---------|--------|
| feather_px | 4 | Narrow, precise edges. Increase for softer blend (6-8), decrease for sharper (2-3) |

### Pink Threshold (for decontamination validation)

| Parameter | Default | Effect |
|-----------|---------|--------|
| pink_threshold | 80 | Pixels within 80 color-distance of BG → transparent. Lower = more aggressive removal. Higher = more conservative |

### Morphological Kernel Sizes

| Kernel | Default | Purpose |
|--------|---------|---------|
| HSV MORPH_CLOSE/OPEN | 7x7 | Clean up HSV mask noise |
| Final MORPH_CLOSE | 3x3 | Fill tiny gaps in combined mask |

## Dependencies

| Package | Minimum Version | Purpose |
|---------|----------------|---------|
| transparent-background | 1.3+ | AI background removal (InSPyReNet) |
| opencv-python | 4.6+ | HSV segmentation, morphological ops, distance transform |
| Pillow | 9.0+ | Image I/O, RGBA compositing |
| numpy | 1.20+ | Array operations |
| torch (PyTorch) | 1.7+ | InSPyReNet model runtime (bundled with transparent-background) |

**Python version**: 3.10+ (transparent-background requires PyTorch, which supports 3.10-3.13 currently; Python 3.14+ may work if PyTorch has compatible wheels)