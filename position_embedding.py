"""Position embedding utilities for PaddleOCR-VL vision model on RKNN3.

Reproduces the bilinear-interpolation position embedding and RoPE embedding
logic from the C++ inference engine (rknn_paddleocr_vl_vision.cc).
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Constants (match C++ header)
# ---------------------------------------------------------------------------
POSITION_EMBED_DIM = 1152
POSITION_EMBED_GRID = 27
ROPE_DIM = 36


def generate_position_embedding(
    position_embed_path: str,
    grid_h: int,
    grid_w: int,
) -> np.ndarray:
    """Bilinearly upsample / downsample the 27×27 positional-embedding grid.

    Loads ``position_embedding_model.bin`` (FP32, shape ``(1, 1152, 27, 27)``)
    and resamples it to ``(grid_h, grid_w)`` using **clamped** bilinear
    interpolation (coordinates clamped to ``[0, GRID-1]``, *not*
    ``align_corners`` mode).

    Uses :ref:`PyTorch <torch.nn.functional.interpolate>` alignment convention
    with ``align_corners=False``:

    .. math::
        y_{src} = h_{out} \\times \\frac{GRID}{h_{out}}, \\qquad
        x_{src} = w_{out} \\times \\frac{GRID}{w_{out}}

    Special case: when ``grid_h`` (or ``grid_w``) is 1, scale is set to 1.0
    (mirrors the C++ guard ``scale_h = (grid_h > 1) ? (GRID / grid_h) : 1.0``).

    Parameters
    ----------
    position_embed_path : str
        Path to the ``.bin`` file (FP32, shape ``(1, 1152, 27, 27)``).
    grid_h : int
        Target grid height.
    grid_w : int
        Target grid width.

    Returns
    -------
    np.ndarray
        Position embeddings of shape ``(grid_h * grid_w, 1152)`` (FP32).

    Example
    -------
    >>> pos_emb = generate_position_embedding("model/position_embedding_model.bin", 32, 32)
    >>> pos_emb.shape
    (1024, 1152)
    """
    # Load raw binary data and reshape to (1, dim, GRID, GRID)
    raw = np.fromfile(position_embed_path, dtype=np.float32)
    embed = raw.reshape(1, POSITION_EMBED_DIM, POSITION_EMBED_GRID, POSITION_EMBED_GRID)

    # Scale factors (align_corners=False), special-casing size-1 to 1.0
    scale_h = (POSITION_EMBED_GRID / grid_h) if grid_h > 1 else 1.0
    scale_w = (POSITION_EMBED_GRID / grid_w) if grid_w > 1 else 1.0

    # Build output (h, w) coordinate arrays
    y_src = np.arange(grid_h, dtype=np.float32) * scale_h
    x_src = np.arange(grid_w, dtype=np.float32) * scale_w

    # Floor and ceil coordinate grids
    y0 = np.floor(y_src[:, np.newaxis])  # (grid_h, 1)
    y1 = y0 + 1.0
    x0 = np.floor(x_src[np.newaxis, :])  # (1, grid_w)
    x1 = x0 + 1.0

    # Clamp to valid input range [0, GRID-1] (NOT clamp_to_boundary)
    y0 = np.clip(y0, 0, POSITION_EMBED_GRID - 1).astype(np.intp)
    y1 = np.clip(y1, 0, POSITION_EMBED_GRID - 1).astype(np.intp)
    x0 = np.clip(x0, 0, POSITION_EMBED_GRID - 1).astype(np.intp)
    x1 = np.clip(x1, 0, POSITION_EMBED_GRID - 1).astype(np.intp)

    dy = y_src[:, np.newaxis] - y0  # (grid_h, 1)
    dx = x_src[np.newaxis, :] - x0  # (1, grid_w)

    # Gather the four corner values for every channel.
    # embed has shape (1, dim, GRID, GRID); we flatten the batch dim away.
    channel_embed = embed[0]  # (dim, GRID, GRID)

    # Bilinear interpolation using explicit loops over grid positions
    # This matches the C++ implementation more closely
    result = np.empty((grid_h * grid_w, POSITION_EMBED_DIM), dtype=np.float32)
    for h in range(grid_h):
        for w in range(grid_w):
            y0i = int(y0[h, 0]); y1i = int(y1[h, 0])
            x0i = int(x0[0, w]); x1i = int(x1[0, w])
            dh = float(dy[h, 0]); dw = float(dx[0, w])

            v00 = channel_embed[:, y0i, x0i]  # (dim,)
            v01 = channel_embed[:, y0i, x1i]
            v10 = channel_embed[:, y1i, x0i]
            v11 = channel_embed[:, y1i, x1i]

            top = v00 * (1.0 - dw) + v01 * dw
            bottom = v10 * (1.0 - dw) + v11 * dw
            result[h * grid_w + w] = top * (1.0 - dh) + bottom * dh

    return result


def generate_rope_embedding(
    grid_h: int,
    grid_w: int,
) -> np.ndarray:
    """Generate RoPE ( Rotary Position Embedding) lookup table for a grid.

    For every grid position ``(h, w)`` the output concatenates four groups of
    ``inv_freq``-scaled coordinates:

    .. code-block::

        [h * inv_freq,  w * inv_freq,  h * inv_freq,  w * inv_freq]

    each group having length ``ROPE_DIM``.

    Parameters
    ----------
    grid_h : int
        Grid height.
    grid_w : int
        Grid width.

    Returns
    -------
    np.ndarray
        RoPE embeddings of shape ``(grid_h * grid_w, ROPE_DIM * 4)`` =
        ``(grid_h * grid_w, 72)`` (FP32).

    Example
    -------
    >>> rope = generate_rope_embedding(32, 32)
    >>> rope.shape
    (1024, 72)
    """
    # inv_freq[i] = 1 / (10000 ^ (2i / rope_dim)), i in [0, rope_dim//2)
    half_dim = ROPE_DIM // 2  # 18
    i = np.arange(half_dim, dtype=np.float32)
    inv_freq = 1.0 / (10000.0 ** (2.0 * i / ROPE_DIM))

    # Broadcastable row / column coordinate arrays
    h_coords = np.arange(grid_h, dtype=np.float32)  # (grid_h,)
    w_coords = np.arange(grid_w, dtype=np.float32)  # (grid_w,)

    # h_out × w_out grid of (h, w) pairs via outer product semantics:
    # h_grid: (grid_h, grid_w), w_grid: (grid_h, grid_w)
    h_grid, w_grid = np.meshgrid(h_coords, w_coords, indexing="ij")

    # Four groups, each (grid_h * grid_w, half_dim)
    # Each group: h * inv_freq[j] or w * inv_freq[j] — no repeat, matches C++
    # which passes ROPE_DIM/2 as rope_dim and writes 4 groups of half_dim values
    vals_h = h_grid.ravel()[:, None] * inv_freq[None, :]   # (N, 18)
    vals_w = w_grid.ravel()[:, None] * inv_freq[None, :]   # (N, 18)

    N = grid_h * grid_w
    result = np.empty((N, ROPE_DIM * 2), dtype=np.float32)  # 4 * half_dim = 72
    result[:, 0:half_dim] = vals_h
    result[:, half_dim:2 * half_dim] = vals_w
    result[:, 2 * half_dim:3 * half_dim] = vals_h
    result[:, 3 * half_dim:4 * half_dim] = vals_w

    return result
