"""Rearrange vision features like C++ RearrangeImageFeature.

PaddleOCR-VL uses a 2×2 spatial pooling rearrangement: each 2×2 block
of vision tokens is concatenated into a single larger feature vector.

  Input:  (t, h, w, d=1152)   →   Output: (t, h/2, w/2, m1*m2*d=4608)
"""

import numpy as np

MLPAR_EMBED_DIM = 1152
MLPAR_M1 = 2
MLPAR_M2 = 2


def rearrange_image_feature(
    vision_feature: np.ndarray,
    grid_h: int,
    grid_w: int,
    m1: int = MLPAR_M1,
    m2: int = MLPAR_M2,
) -> np.ndarray:
    """Rearrange vision features matching C++ RearrangeImageFeature.

    Input:  (1, grid_h, grid_w, MLPAR_EMBED_DIM) FP16
    Output: (1, grid_h//m1, grid_w//m2, m1*m2*MLPAR_EMBED_DIM) FP16

    Parameters
    ----------
    vision_feature : np.ndarray, dtype=np.float16
        Vision model output reshaped to (1, grid_h, grid_w, embed_dim).
    grid_h : int
        Grid height.
    grid_w : int
        Grid width.
    m1 : int
        Height merge factor (default 2).
    m2 : int
        Width merge factor (default 2).

    Returns
    -------
    np.ndarray, dtype=np.float16
        Rearranged features of shape
        (1, grid_h//m1, grid_w//m2, m1*m2*MLPAR_EMBED_DIM).
    """
    if vision_feature.ndim != 4 or vision_feature.shape[0] != 1:
        raise ValueError(
            f"Expected input shape (1, h, w, d), got {vision_feature.shape}"
        )
    t = 1
    d = vision_feature.shape[-1]
    h_new = grid_h // m1
    w_new = grid_w // m2

    out_tokens = t * h_new * w_new
    out_dim = m1 * m2 * d

    # Vectorized: reshape (1, h, w, d) → (1, h/m1, m1, w/m2, m2, d)
    #            → transpose → reshape to (1, h/m1, w/m2, m1*m2*d)
    reshaped = vision_feature.reshape(1, h_new, m1, w_new, m2, d)
    transposed = reshaped.transpose(0, 1, 3, 2, 4, 5)
    result = transposed.reshape(1, h_new, w_new, out_dim)

    return result
