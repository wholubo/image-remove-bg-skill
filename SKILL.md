---
name: image-remove-bg
description: This skill should be used when the user asks to "remove image background", "make background transparent", "cut out images", "extract foreground from images", "抠图", "去除背景", "remove background color", or mentions background removal for PNG/JPG images with a uniform or solid-color background. Handles edge color contamination (defringing) and preserves all foreground elements including small isolated objects that AI-only methods may miss.
---

# Image Background Removal Skill

## Purpose

Remove the background from images with a uniform/solid-color background, producing transparent PNG output. Uses a hybrid AI + color segmentation approach that:

- Preserves ALL foreground elements (including small isolated objects like coins, ribbons, text)
- Eliminates edge color contamination (color bleeding from background into foreground edges)
- Works with any solid-color background (auto-detected from image edges)

## When to Use

Apply this skill when:
- Images have a uniform/solid-color background (product photos, game assets, illustrations)
- The user wants transparent PNG output
- AI-only background removal misses small foreground elements
- Edge color bleeding (e.g., pink/green/blue fringe) is a concern

Not ideal for: complex/natural backgrounds (outdoor scenes, gradient backgrounds).

## Workflow

### Step 1: Install Dependencies

Check and install required Python packages:

```bash
pip install transparent-background opencv-python Pillow numpy
```

If GPU acceleration is desired (NVIDIA CUDA):
```bash
pip install transparent-background[gpu] opencv-python Pillow numpy
```

The script automatically checks dependencies and reports missing packages with install commands.

### Step 2: Analyze Background Color (Optional)

For debugging or tuning, run the background color analyzer on a sample image:

```bash
python scripts/analyze_bg_color.py <image_path>
```

This reports: center background color (RGB/BGR/HSV), recommended HSV range, background coverage %, and saves a debug visualization showing detected background regions.

### Step 3: Run Background Removal

Execute the main processing script:

```bash
python scripts/remove_bg.py <input_directory_or_file> [--suffix _nobg] [--mode base] [--no-jit] [--device cpu|cuda]
```

**Parameters:**
- `input`: Directory path (batch mode) or single image file path
- `--suffix`: Output filename suffix (default: `_nobg`). Output: `original_nobg.png`
- `--mode`: AI model mode - `base` (best quality), `fast` (quick preview), `base-nightly` (experimental)
- `--no-jit`: Disable JIT optimization (slower but more compatible)
- `--device`: Force `cpu` or `cuda` (auto-detected by default)

**Batch mode**: Processes all PNG/JPG/BMP/WebP files in the directory, skipping files that already have the output suffix.

**Single file mode**: Processes one image, output saved alongside the original.

### Step 4: Verify Results

Check output images for:
- All foreground elements preserved (including small isolated objects)
- No background color fringe at edges
- Clean transparent areas (alpha=0 pixels should render as fully transparent)

If edge contamination persists, adjust the `pink_threshold` parameter in `scripts/remove_bg.py` (lower = more aggressive removal, default: 80).

## Algorithm Overview

The processing pipeline combines three techniques:

1. **AI Background Removal** (InSPyReNet) - Detects main foreground subject with soft alpha edges
2. **HSV Color Segmentation** - Detects all pixels matching the background color, captures small foreground elements AI missed
3. **Mask Fusion** - Combines AI mask + HSV mask (union), preserving AI's soft edges and HSV's complete coverage
4. **Color Decontamination** - Mathematically unmixes background color from edge pixels: F = (C - B*(1-alpha)) / alpha
5. **Pink Validation** - Pixels still close to background color after decontamination are set transparent (they are essentially background)

Background color is auto-detected from image edge/corner pixels - no manual configuration needed.

## Troubleshooting

| Problem | Cause | Fix |
|---------|-------|-----|
| "Missing dependencies" error | Python packages not installed | Run `pip install transparent-background opencv-python Pillow numpy` |
| GPU not used | No CUDA GPU or wrong PyTorch | Use `--device cpu` or install `transparent-background[gpu]` |
| Small objects still missing | Background color auto-detection inaccurate | Run `analyze_bg_color.py` to check detection, adjust HSV padding in script |
| Edge color fringe visible | Decontamination threshold too high | Lower `pink_threshold` in script (default 80, try 60 or 40) |
| Too much foreground removed | Background detection too aggressive | Increase HSV padding (H_PAD, S_PAD, V_PAD) in script |
| Model download slow | First run downloads ~175MB model | Wait for download, cached for subsequent runs |
| Python 3.14 incompatibility with rembg | onnxruntime doesn't support 3.14 | Use `transparent-background` instead (this skill already uses it) |

## Performance Notes

- Processing time: ~18-25s per image (CPU, 1254x1254), faster with GPU
- First run: Additional ~10s for model loading + ~175MB model download
- Memory: ~2-4GB RAM for 1254x1254 images
- Batch processing: Sequential (one image at a time)

## Additional Resources

### Scripts

- **`scripts/remove_bg.py`** - Main processing script (auto-detects background, processes single or batch)
- **`scripts/analyze_bg_color.py`** - Background color analyzer (standalone diagnostic tool)

### References

For detailed algorithm explanation and parameter tuning:
- **`references/algorithm-detail.md`** - Full algorithm description, math formulas, tuning guide