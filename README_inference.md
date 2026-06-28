# PaddleOCR-VL RKNN3Lite Inference

Board-end Python inference for PaddleOCR-VL using RKNN3 Toolkit Lite.

## Overview

This project provides a Python-based inference solution for PaddleOCR-VL on Rockchip RK1820/RK1828 coprocessors, using the RKNN3 Toolkit Lite API. It replicates the C++ reference implementation's 3-model pipeline (vision → mlpar → llm) in Python.

## Requirements

- Board: RK1820 or RK1828 (RK3588/RK3576 with Linux aarch64)
- Python: 3.9, 3.10, 3.11, or 3.12
- Packages: `rknn3_toolkit_lite`, `transformers`, `numpy`, `opencv-python`

## Model Files

You need the following model artifacts (same as C++ reference):

```
models/
├── vision/
│   ├── PaddleOCR-vision.rknn
│   ├── PaddleOCR-vision.weight
│   ├── PaddleOCR-vision.rknn.ctx
├── vision-mlp/
│   ├── PaddleOCR-vision-mlp_AR.rknn
│   ├── PaddleOCR-vision-mlp_AR.weight
│   ├── PaddleOCR-vision-mlp_AR.rknn.ctx
├── llm/
│   ├── PaddleOCR-llm.rknn
│   ├── PaddleOCR-llm.weight
│   ├── PaddleOCR-llm.rknn.ctx
│   ├── PaddleOCR-llm.embed.bin
│   └── PaddleOCR-llm.tokenizer.gguf
└── position_embedding_model.bin
```

## Usage

Push all files and models to the board, then run:

```bash
python3 inference.py \
  --vision_rknn /userdata/model/vision/PaddleOCR-vision.rknn \
  --mlpar_rknn /userdata/model/vision/PaddleOCR-vision-mlp_AR.rknn \
  --llm_rknn /userdata/model/llm/PaddleOCR-llm.rknn \
  --tokenizer_path /userdata/model/llm/PaddleOCR-llm.tokenizer.gguf \
  --embed_path /userdata/model/llm/PaddleOCR-llm.embed.bin \
  --position_embed /userdata/model/position_embedding_model.bin \
  --image /userdata/data/test.png \
  --prompt table \
  --core_mask 255
```

## Prompt Types

| Type | Prompt |
|------|--------|
| `ocr` | "OCR:" |
| `table` | "Table Recognition:" |
| `formula` | "Formula Recognition:" |
| `chart` | "Chart Recognition:" |
| `image` | "Image Recognition:" |

## Architecture

```
Original Image → FindBestGrid → Resize → Normalize & Pack Patches
  → Position Embedding + RoPE Embedding → vision.rknn
  → RearrangeImageFeature (NumPy) → mlpar.rknn
  → LLMGetEmbedCallback + session_run → llm.rknn → Streaming Output
```

## Pipeline Steps

1. **Image Preprocessing**: Resize image to best grid, normalize (pixel-127.5)/127.5, pack flatten patches
2. **Position Embedding**: Bilinear interpolation from 27×27 grid to target grid
3. **RoPE Embedding**: Compute inv_freq and generate positional embeddings
4. **Vision Inference**: Run vision.rknn with 3 inputs (patches, position, rope)
5. **Feature Rearrange**: Pool 2×2 spatial blocks, concatenate features (m1=2, m2=2)
6. **MLPAR Inference**: Run mlpar.rknn with rearranged features
7. **LLM Inference**: session_run with RKNN3Image + streaming callback
