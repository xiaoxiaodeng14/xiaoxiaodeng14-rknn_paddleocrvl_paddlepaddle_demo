"""Image preprocessing utilities replicating C++ BuildFlattenPatches and NormalizeAndPackPatches.

Replicates the logic from:
    examples/paddleocr_vl/cpp/vision/rknn_paddleocr_vl_vision.cc
"""

import math
import cv2
import numpy as np
from typing import Tuple

PATCH_SIZE = 14


def find_best_grid(width: int, height: int, patch_num: int) -> Tuple[int, int]:
    """Find the optimal (grid_w, grid_h) that best matches the image aspect ratio.

    Searches all factor pairs of patch_num. For each pair (f, other) where
    f * other == patch_num, checks that both are divisible by 2.  Among valid
    pairs, selects the one whose width/height ratio most closely matches the
    image's width/height ratio.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.
        patch_num: Total number of patches (e.g. 36 for a 6x6 grid).

    Returns:
        (grid_w, grid_h) or (0, 0) if no valid grid is found.
    """
    if patch_num <= 0 or patch_num < 4:
        return (0, 0)

    ratio = width / height if height > 0 else 1.0

    best_diff = float("inf")
    best_gw = 0
    best_gh = 0

    max_factor = int(math.sqrt(patch_num))
    for f in range(2, max_factor + 1):
        if patch_num % f != 0:
            continue

        other = patch_num // f

        # Check (f, other)
        if f % 2 == 0 and other % 2 == 0:
            cand_ratio = f / other
            diff = abs(cand_ratio - ratio)
            if diff < best_diff:
                best_diff = diff
                best_gw = f
                best_gh = other

        # Check (other, f) — swapped assignment
        if f != other and other % 2 == 0 and f % 2 == 0:
            cand_ratio = other / f
            diff = abs(cand_ratio - ratio)
            if diff < best_diff:
                best_diff = diff
                best_gw = other
                best_gh = f

    if best_gw == 0:
        return (0, 0)

    return (best_gw, best_gh)


def preprocess_image(
    img: np.ndarray, patch_num: int
) -> Tuple[np.ndarray, int, int, bool]:
    """Prepare an image for the vision model by resizing and packing patches.

    Args:
        img: HWC uint8 RGB image from cv2.imread.
        patch_num: Expected number of patches.

    Returns:
        (flatten_patches, grid_h, grid_w, resized) where
            flatten_patches: float32 array of shape (patch_num, 3 * 14 * 14).
            grid_h: Number of patch rows in the chosen grid.
            grid_w: Number of patch columns in the chosen grid.
            resized: True if the image was resized to fit the grid.

    Raises:
        ValueError: If no valid grid can be found for the given dimensions.
    """
    src_h, src_w = img.shape[:2]

    grid_w, grid_h = find_best_grid(src_w, src_h, patch_num)
    if grid_w == 0 or grid_h == 0:
        raise ValueError(
            f"Cannot find valid grid for image {src_w}x{src_h} "
            f"with patch_num={patch_num}"
        )

    new_w = grid_w * PATCH_SIZE
    new_h = grid_h * PATCH_SIZE
    resized = not (src_w == new_w and src_h == new_h)

    if resized:
        img = _crop_and_scale_image_c(img, new_w, new_h)

    flatten_patches = _normalize_and_pack_patches(img, grid_w, grid_h)

    return (flatten_patches, grid_h, grid_w, resized)


def _crop_and_scale_image_c(
    src: np.ndarray, dst_w: int, dst_h: int
) -> np.ndarray:
    """Bilinear resize that mirrors C++ crop_and_scale_image_c exactly.

    Replicates /utils/image_utils.c:300-374 — no half-pixel offset,
    edge mirroring at the last column/row, byte output.

    C++ loop (per dst pixel):
        src_x = int(dst_x * x_ratio)
        src_y = int(dst_y * y_ratio)
        x_diff = dst_x * x_ratio - src_x
        y_diff = dst_y * y_ratio - src_y
        index2 = index1 + src_width (down); if src_y == src_h-1: index2 = index1 - src_width
        index3 = index1 + 1 (right); if src_x == src_w-1: index3 = index1 - 1
        pixel = A*(1-x)*(1-y) + B*x*(1-y) + C*y*(1-x) + D*x*y
    """
    src_h, src_w = src.shape[:2]
    channel = src.shape[2] if src.ndim == 3 else 1

    x_ratio = src_w / dst_w
    y_ratio = src_h / dst_h

    dst_x = np.arange(dst_w, dtype=np.float32)
    dst_y = np.arange(dst_h, dtype=np.float32)
    src_xf = dst_x * x_ratio
    src_yf = dst_y * y_ratio
    src_x0 = src_xf.astype(np.int32)
    src_y0 = src_yf.astype(np.int32)
    x_diff = (src_xf - src_x0)            # (dst_w,)
    y_diff = (src_yf - src_y0)            # (dst_h,)

    # Edge mirroring: at last column/row, sample the previous pixel instead
    src_x1 = src_x0 + 1
    src_x1[src_x0 == src_w - 1] = src_x0[src_x0 == src_w - 1] - 1
    src_y1 = src_y0 + 1
    src_y1[src_y0 == src_h - 1] = src_y0[src_y0 == src_h - 1] - 1

    # Clip to be safe (ratios should keep src_x0 within [0, src_w-1] already)
    src_x0 = np.clip(src_x0, 0, src_w - 1)
    src_x1 = np.clip(src_x1, 0, src_w - 1)
    src_y0 = np.clip(src_y0, 0, src_h - 1)
    src_y1 = np.clip(src_y1, 0, src_h - 1)

    # Build 2D index grids: shape (dst_h, dst_w)
    ix0, iy0 = np.meshgrid(src_x0, src_y0)
    ix1, iy1 = np.meshgrid(src_x1, src_y1)

    # Gather pixel values: src is (src_h, src_w, channel)
    A = src[iy0, ix0]   # top-left
    B = src[iy0, ix1]   # top-right
    C = src[iy1, ix0]   # bottom-left
    D = src[iy1, ix1]   # bottom-right

    # C++ computes (1-x_diff) etc. as float; the final cast to unsigned char
    # truncates toward zero. Match that to avoid off-by-one rounding diffs.
    xd = x_diff.reshape(1, dst_w, 1)        # (1, dst_w, 1)
    yd = y_diff.reshape(dst_h, 1, 1)        # (dst_h, 1, 1)

    out = (
        A * (1.0 - xd) * (1.0 - yd) +
        B * xd * (1.0 - yd) +
        C * yd * (1.0 - xd) +
        D * xd * yd
    )
    # C++ cast: (unsigned char)(float_value) — truncates toward zero
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out


def _normalize_and_pack_patches(
    img: np.ndarray, grid_w: int, grid_h: int
) -> np.ndarray:
    """Extract patches and normalize to [-1, 1] using vectorized NumPy ops.

    Replicates the five-nested-loop ordering from C++:

        for py in range(grid_h):
            for px in range(grid_w):
                for c in range(3):
                    for ph in range(14):
                        for pw in range(14):

    Produces a channel-major layout per patch:
        [ c:0 (ph:0..13, pw:0..13), c:1 (ph:0..13, pw:0..13), c:2 (ph:0..13, pw:0..13) ]

    Args:
        img: RGB image of shape (grid_h*14, grid_w*14, 3), dtype uint8, values [0, 255].
        grid_w: Number of patch columns.
        grid_h: Number of patch rows.

    Returns:
        float32 array of shape (grid_h * grid_w, 3 * 14 * 14).
    """
    # Step 1: Reshape into (grid_h, patch_h, grid_w, patch_w, 3)
    reshaped = img.reshape(grid_h, PATCH_SIZE, grid_w, PATCH_SIZE, 3)

    # Step 2: Move grid columns to position 1 -> (grid_h, grid_w, patch_h, patch_w, 3)
    transposed = reshaped.transpose(0, 2, 1, 3, 4)

    # Step 3: Move channel to position 2 -> (grid_h, grid_w, 3, patch_h, patch_w)
    channel_first = transposed.transpose(0, 1, 4, 2, 3)

    # Step 4: Flatten grid dimensions -> (grid_h*grid_w, 3, 14, 14)
    patch_num = grid_h * grid_w
    grouped = channel_first.reshape(patch_num, 3, PATCH_SIZE, PATCH_SIZE)

    # Step 5: Flatten spatial dims -> (patch_num, 3 * 14 * 14)
    flattened = grouped.reshape(patch_num, 3 * PATCH_SIZE * PATCH_SIZE)

    # Step 6: Normalize from [0, 255] uint8 to [-1, 1] float32
    flattened = flattened.astype(np.float32)
    flattened = (flattened - 127.5) / 127.5

    return flattened
