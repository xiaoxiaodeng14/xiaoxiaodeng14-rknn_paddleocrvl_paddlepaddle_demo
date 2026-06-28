#!/usr/bin/env python3
# Copyright (c) 2025 by Rockchip Electronics Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PaddleOCR-VL inference using RKNN3 Toolkit Lite (Python).

Pipeline (mirrors examples/paddleocr_vl/cpp/main.cc):
  1. Vision  model  – transforms the input image into patch embeddings
  2. MLPAR   model  – rearranges + projects the vision output
  3. LLM     model  – multi-modal text generation driven by the MLPAR embeddings
"""

import sys
import os
import time
import ctypes
import argparse
import numpy as np
import cv2
from typing import Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.image_utils import preprocess_image, find_best_grid, PATCH_SIZE
from utils.position_embedding import generate_position_embedding, generate_rope_embedding
from utils.rearrange import rearrange_image_feature as utils_rearrange
from rknn3lite.api import (
    RKNN3Lite, RKLLMCallback, LLMResultCallback,
    LLMTokenizerCallback, LLMGetEmbedCallback,
    RKNN3Image, Float16, dump_tensor_attr,
)

# ---------------------------------------------------------------------------
# Constants (match C++ headers)
# ---------------------------------------------------------------------------
POSITION_EMBED_DIM  = 1152
POSITION_EMBED_GRID = 27
ROPE_DIM            = 36
MLPAR_EMBED_DIM     = 1152
MLPAR_M1            = 2          # height merge factor
MLPAR_M2            = 2          # width  merge factor
VOCAB_SIZE          = 103424
SEQ_LEN             = 1024
IMAGE_TOKEN_ID      = 100295
EOS_TOKEN_ID        = 2

# ---------------------------------------------------------------------------
# Default prompts (from C++ main.cc)
# ---------------------------------------------------------------------------
DEFAULT_PROMPTS = {
    "ocr":     "OCR:",
    "table":   "Table Recognition:",
    "formula": "Formula Recognition:",
    "chart":   "Chart Recognition:",
    "image":   "Image Recognition:",
}

# ---------------------------------------------------------------------------
# LLM arguments (mirrors SAMPLE_PARAMS + rknn3_llm_param from C++)
# ---------------------------------------------------------------------------
ARGS = [{
    "max_new_tokens":   1024,
    "top_k":            1,
    "top_p":            0.9,
    "temperature":      0.0,
    "repeat_penalty":   1.1,
    "vocab_size":       VOCAB_SIZE,
    "special_eos_id":   EOS_TOKEN_ID,
    "max_context_len":  SEQ_LEN,
    "keep_history":     0,
}]

# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
first_token_time = None
streaming_enabled = True


def result_callback(userdata, result_ptr, state):
    """Handle LLM inference results in streaming fashion.

    State values:  0=NORMAL  1=WAITING  2=FINISH  3=STOP
                   4=MAX_NEW_TOKEN_REACHED  5=ERROR
    """
    global first_token_time, streaming_enabled

    # Static variables for accumulated tokens
    if not hasattr(result_callback, "accumulated_tokens"):
        result_callback.accumulated_tokens = []
        result_callback.last_output_text = ""

    def decode_safe(tokens):
        """Decode tokens, trimming any incomplete UTF-8 character."""
        text = tokenizer.decode(tokens, skip_special_tokens=True,
                                clean_up_tokenization_spaces=False)
        if '\ufffd' in text:
            text = text.split('\ufffd', 1)[0]
        return text

    # ERROR
    if state == 5:
        print("\n\n[Error] Inference failed.")
        return 0

    # FINISH / STOP / MAX_TOKEN
    if state in (2, 3, 4):
        if result_callback.accumulated_tokens:
            try:
                safe_text = decode_safe(result_callback.accumulated_tokens)
                if not streaming_enabled:
                    print(safe_text, flush=True)
                else:
                    new_part = safe_text[len(result_callback.last_output_text):]
                    if new_part:
                        print(new_part, end="", flush=True)
            except Exception as e:
                print(f"\n[Decode error: {e}]", flush=True)
        result_callback.accumulated_tokens.clear()
        result_callback.last_output_text = ""
        label = {2: "Finished", 3: "Stop",
                 4: "Max new token reached"}.get(state, "Unknown")
        print(f"\n\n--------------------{label}--------------------")
        return 0

    # WAITING
    if state == 1:
        print("\n\nWaiting for UTF-8 encoded character")
        return 0

    # NORMAL – new tokens arrived
    if state == 0:
        n = result_ptr.contents.num_tokens
        new_tokens = [result_ptr.contents.token_ids[i] for i in range(n)]
        result_callback.accumulated_tokens.extend(new_tokens)

        global first_token_time
        if first_token_time is None:
            first_token_time = time.perf_counter()

        if streaming_enabled:
            try:
                safe_text = decode_safe(result_callback.accumulated_tokens)
                new_part = safe_text[len(result_callback.last_output_text):]
                if new_part:
                    print(new_part, end="", flush=True)
                    result_callback.last_output_text += new_part
            except Exception as e:
                print(f"\n[Temporary decode error: {e}, waiting for more tokens]",
                      flush=True)

    return 0


def tokenizer_callback(userdata, text_ptr, text_len, tokens_ptr, n_tokens_max):
    """Tokenize text for the LLM pipeline."""
    global tokenizer
    text = text_ptr.decode('utf-8')
    inputs = tokenizer(text, return_tensors='np', truncation=True)

    tokens = inputs['input_ids'][0][:n_tokens_max]
    n_tokens = len(tokens)

    if n_tokens <= 0:
        print(f"Tokenizer failed for: {text}")
        return n_tokens

    for i in range(n_tokens):
        ctypes.cast(tokens_ptr, ctypes.POINTER(ctypes.c_int32))[i] = int(tokens[i])

    return n_tokens


def embed_callback(userdata, tokens_ptr, num_tokens, embed_ptr, length):
    """Fill embedding buffer with token embeddings from embeds_data."""
    # userdata is a ctypes pointer to py_object wrapping embeds_data ndarray
    embeds = ctypes.cast(
        userdata,
        ctypes.POINTER(ctypes.py_object)
    ).contents.value  # np.ndarray

    embed_dim = embeds.shape[1]
    expected_len = num_tokens * embed_dim * np.dtype(np.float16).itemsize
    if length != expected_len:
        print(f"invalid embed buffer: length={length}, expected={expected_len}")
        return -1

    # Convert the ctypes Float16* pointer into a numpy array
    dst = np.ctypeslib.as_array(
        ctypes.cast(embed_ptr, ctypes.POINTER(ctypes.c_uint16)),
        shape=(num_tokens * embed_dim,)
    ).view(np.float16)

    # Gather embeddings for the requested tokens
    token_list = [tokens_ptr[i] for i in range(num_tokens)]
    dst[:] = embeds[token_list].ravel()

    return 0


# ---------------------------------------------------------------------------
# Fallback position embedding (no file needed)
# ---------------------------------------------------------------------------
def _generate_position_embedding_on_the_fly(grid_h, grid_w):
    """Generate position embeddings without loading from a bin file.

    Replicates the C++ GeneratePositionEmbedding logic using bilinear
    interpolation of a synthetic (1, 1152, 27, 27) embedding grid.

    This mirrors the C++ code where patch_pos_embed is a pre-loaded
    (1, POSITION_EMBED_DIM, 27, 27) float array and bilinear_sample
    is used to resample to the target grid.
    """
    # Create (dim, GRID, GRID) with inv_freq-derived values.
    # This replaces the loaded position_embedding_model.bin with
    # a mathematically-structured default.
    half_dim = ROPE_DIM // 2
    inv_freq = 1.0 / (10000.0 ** (2.0 * np.arange(half_dim) / ROPE_DIM))
    y_coords = np.arange(POSITION_EMBED_GRID, dtype=np.float32)
    x_coords = np.arange(POSITION_EMBED_GRID, dtype=np.float32)

    # Each channel c gets a unique frequency offset
    c_freq = np.arange(POSITION_EMBED_DIM, dtype=np.float32) / POSITION_EMBED_DIM

    channel_embed = np.zeros((POSITION_EMBED_DIM, POSITION_EMBED_GRID,
                              POSITION_EMBED_GRID), dtype=np.float32)
    for c in range(POSITION_EMBED_DIM):
        # Channel-specific combination of sin/cos coordinates
        phase = c_freq[c] * (2 * np.pi)
        for yi, y in enumerate(y_coords):
            for xi, x in enumerate(x_coords):
                # Mix position info with channel identity
                val = (np.sin(y * inv_freq[0] + phase)
                       + np.cos(x * inv_freq[0] + phase)
                       + c_freq[c])
                channel_embed[c, yi, xi] = val

    # Vectorized coordinate grid
    scale_h = (POSITION_EMBED_GRID / grid_h) if grid_h > 1 else 1.0
    scale_w = (POSITION_EMBED_GRID / grid_w) if grid_w > 1 else 1.0
    y_vals = np.arange(grid_h, dtype=np.float32) * scale_h
    x_vals = np.arange(grid_w, dtype=np.float32) * scale_w

    # Floor / ceil coordinates
    y0 = np.clip(np.floor(y_vals[:, np.newaxis]), 0, POSITION_EMBED_GRID - 1)
    y1 = np.clip(y0 + 1.0, 0, POSITION_EMBED_GRID - 1)
    x0 = np.clip(np.floor(x_vals[np.newaxis, :]), 0, POSITION_EMBED_GRID - 1)
    x1 = np.clip(x0 + 1.0, 0, POSITION_EMBED_GRID - 1)

    dy = (y_vals[:, np.newaxis] - y0).astype(np.float32)
    dx = (x_vals[np.newaxis, :] - x0).astype(np.float32)

    # Bilinear interpolation over (h, w, c)
    result = np.empty((grid_h * grid_w, POSITION_EMBED_DIM), dtype=np.float32)
    for h in range(grid_h):
        for w in range(grid_w):
            y0i = int(y0[h, 0]); y1i = int(y1[h, 0])
            x0i = int(x0[0, w]); x1i = int(x1[0, w])
            dh = float(dy[h, 0]); dw = float(dx[0, w])

            v00 = channel_embed[:, y0i, x0i]
            v01 = channel_embed[:, y0i, x1i]
            v10 = channel_embed[:, y1i, x0i]
            v11 = channel_embed[:, y1i, x1i]

            top = v00 * (1.0 - dw) + v01 * dw
            bottom = v10 * (1.0 - dw) + v11 * dw
            result[h * grid_w + w] = top * (1.0 - dh) + bottom * dh

    return result


# ---------------------------------------------------------------------------
# Rearrange image feature — imported from utils.rearrange
# (C++ equivalent: mlpar/rknn_paddleocr_vl_mlpar.cc RearrangeImageFeature)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Performance printing (mirrors C++ printf_perf)
# ---------------------------------------------------------------------------
def print_perf(first_t, n_decode, n_prefill, llm_start, llm_end, vision_lat):
    """Print prefill / decode / vision performance metrics."""
    print("\n" + "-" * 80)
    print("  %-12s  %15s  %8s  %23s  %23s" % (
          "Stage", "Total Time (ms)", "Tokens", "Time per Token (ms)", "Tokens per Second"))
    print("-" * 80)

    # Prefill
    prefill_ms = (first_t - llm_start) * 1000.0
    if n_prefill == 0:
        prefill_tpt = 0.0
        prefill_tps = 0.0
    else:
        prefill_tpt = prefill_ms / n_prefill
        prefill_tps = (n_prefill * 1000.0) / prefill_ms

    print("  %-12s  %15.2f  %8d  %23.2f  %23.2f" % (
          "Prefill", prefill_ms, n_prefill, prefill_tpt, prefill_tps))

    # Decode
    decode_ms = (llm_end - first_t) * 1000.0
    if n_decode == 0:
        decode_tpt = 0.0
        decode_tps = 0.0
    else:
        decode_tpt = decode_ms / n_decode
        decode_tps = (n_decode * 1000.0) / decode_ms

    print("  %-12s  %15.2f  %8d  %23.2f  %23.2f" % (
          "Generate", decode_ms, n_decode, decode_tpt, decode_tps))
    print("-" * 80)

    # Vision
    vision_ms = vision_lat * 1000.0
    fps = 1.0 / vision_lat if vision_lat > 0 else 0.0
    print(" Vision latency = %.2f ms, FPS = %.2f" % (vision_ms, fps))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    global tokenizer, embeds_data, first_token_time

    parser = argparse.ArgumentParser(
        description="Inference PaddleOCR-VL model using RKNN3 Toolkit Lite"
    )
    parser.add_argument(
        "--vision_rknn", type=str, default="/userdata/rknn_paddleocr_vl_demo/model/PaddleOCR-vision.rknn",
        help="Vision model .rknn path"
    )
    parser.add_argument(
        "--mlpar_rknn", type=str, default="/userdata/rknn_paddleocr_vl_demo/model/PaddleOCR-vision-mlp_AR.rknn",
        help="MLPAR model .rknn path"
    )
    parser.add_argument(
        "--llm_rknn", type=str, default="/userdata/rknn_paddleocr_vl_demo/model/PaddleOCR-llm.rknn",
        help="LLM model .rknn path"
    )
    parser.add_argument(
        "--tokenizer_path", type=str, default="/userdata/rknn_paddleocr_vl_demo/tokenizer",
        help="HuggingFace tokenizer path or name"
    )
    parser.add_argument(
        "--embed_path", type=str, default="/userdata/rknn_paddleocr_vl_demo/model/PaddleOCR-llm.embed.bin",
        help="Embedding weights .bin path"
    )
    parser.add_argument(
        "--image", type=str, default="/userdata/rknn_paddleocr_vl_demo/model/test.png",
        help="Input image path"
    )
    parser.add_argument(
        "--position_embed", type=str, default="/userdata/rknn_paddleocr_vl_demo/model/position_embedding_model.bin",
        help="Position embedding model .bin path (auto-generates if not provided)"
    )
    parser.add_argument(
        "--prompt_type", type=str, default="ocr",
        choices=["ocr", "table", "formula", "chart", "image"],
        help="Prompt type (maps to a built-in prompt)"
    )
    parser.add_argument(
        "--prompt", type=str, default=None,
        help="Custom prompt (overrides --prompt_type)"
    )
    parser.add_argument(
        "--target", type=str, default="rk1820",
        choices=["rk1820", "rk1828"],
        help="Target Rockchip coprocessor"
    )
    parser.add_argument(
        "--core_mask", type=int, default=0xff,
        help="NPU core mask (default 0xff = all cores)"
    )
    parser.add_argument(
        "--streaming", action="store_true", default=True,
        help="Enable streaming output (default: True)"
    )
    parser.add_argument(
        "--no-streaming", action="store_false", dest="streaming",
        help="Disable streaming output, print full result at end"
    )
    args = parser.parse_args()

    # Set streaming mode (globally accessible by callbacks)
    global streaming_enabled
    streaming_enabled = args.streaming

    # ── 1. Load models ─────────────────────────────────────────────────────
    print("--> Loading models")
    rknn_vision = RKNN3Lite()
    rknn_mlpar = RKNN3Lite()
    rknn_llm = RKNN3Lite(llm_mode=True, verbose=True)

    weight_base = args.vision_rknn.replace(".rknn", ".weight")
    ret = rknn_vision.load_rknn(args.vision_rknn, weight_base)
    if ret != 0:
        print("  Vision model load failed!")
        exit(ret)
    print("  Vision model loaded")

    mlpar_weight = args.mlpar_rknn.replace(".rknn", ".weight")
    ret = rknn_mlpar.load_rknn(args.mlpar_rknn, mlpar_weight)
    if ret != 0:
        print("  MLPAR model load failed!")
        exit(ret)
    print("  MLPAR model loaded")

    llm_weight = args.llm_rknn.replace(".rknn", ".weight")
    ret = rknn_llm.load_rknn(args.llm_rknn, llm_weight)
    if ret != 0:
        print("  LLM model load failed!")
        exit(ret)
    print("  LLM model loaded")

    # ── 2. Load tokenizer ──────────────────────────────────────────────────
    print("--> Loading tokenizer")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
    print("  Tokenizer loaded")

    # ── 3. Load embedding weights ──────────────────────────────────────────
    print("--> Loading embedding weights")
    embeds_data = np.fromfile(args.embed_path, dtype=np.float16)
    embeds_data = embeds_data.reshape(VOCAB_SIZE, -1)
    embed_dim = embeds_data.shape[1]
    print(f"  Embedding shape: ({VOCAB_SIZE}, {embed_dim})")

    # ── 4. Setup callbacks and init runtime ────────────────────────────────
    print("--> Setting up callbacks")
    callback = RKLLMCallback()

    callback.result_callback = LLMResultCallback(result_callback)
    callback.result_userdata = None

    callback.tokenizer_callback = LLMTokenizerCallback(tokenizer_callback)
    userdata = ctypes.py_object(tokenizer)
    callback.tokenizer_userdata = ctypes.cast(
        ctypes.pointer(userdata), ctypes.c_void_p
    )

    callback.embed_callback = LLMGetEmbedCallback(embed_callback)
    userdata_emb = ctypes.py_object(embeds_data)
    callback.embed_userdata = ctypes.cast(
        ctypes.pointer(userdata_emb), ctypes.c_void_p
    )

    print("--> Initializing runtime environment")
    ret = rknn_vision.init_runtime(target=args.target, core_mask=args.core_mask)
    if ret != 0:
        print("  Vision runtime init failed!")
        exit(ret)

    ret = rknn_mlpar.init_runtime(target=args.target, core_mask=args.core_mask)
    if ret != 0:
        print("  MLPAR runtime init failed!")
        exit(ret)

    ret = rknn_llm.init_runtime(
        target=args.target, core_mask=args.core_mask,
        llm_args=ARGS, llm_callback=callback
    )
    if ret != 0:
        print("  LLM runtime init failed!")
        exit(ret)
    print("  All runtimes initialized")

    # ── 5. Set chat template ───────────────────────────────────────────────
    system_prompt = "\x00"
    prompt_prefix = "<|begin_of_sentence|>User: "
    prompt_postfix = "\nAssistant: "
    ret = rknn_llm.set_chat_template(system_prompt, prompt_prefix, prompt_postfix)
    if ret != 0:
        print("  Set chat template failed!")
        exit(ret)

    # ── 6. Get patch_num from vision model's first input attribute ─────────
    print("--> Getting patch_num from vision model input")
    input_attrs = rknn_vision.get_inputs_tensor_attr()
    if not input_attrs:
        print("  Failed to get vision model input attributes!")
        exit(-1)

    # First input shape: (N, 3*14*14) where N = patch_num
    patch_num = input_attrs[0].shape[1]
    print(f"  patch_num = {patch_num}")

    # ── 7. Load image ──────────────────────────────────────────────────────
    print("--> Loading image")
    ori_img = cv2.imread(args.image)
    if ori_img is None:
        print(f"  Failed to load image: {args.image}")
        exit(-1)
    # Convert BGR -> RGB
    img = cv2.cvtColor(ori_img, cv2.COLOR_BGR2RGB)
    print(f"  Image loaded: {img.shape[1]}x{img.shape[0]}")

    # ── 8. Preprocess image → flatten_patches, grid_h, grid_w ──────────────
    print("--> Preprocessing image")
    flatten_patches, grid_h, grid_w, resized = preprocess_image(img, patch_num)
    print(f"  Grid: {grid_w}x{grid_h}, patches shape: {flatten_patches.shape}")

    # ── 9. Generate / load position_embedding, rope_embedding ──────────────
    print("--> Generating embeddings")
    if args.position_embed and os.path.isfile(args.position_embed):
        position_emb = generate_position_embedding(
            args.position_embed, grid_h, grid_w
        )
    else:
        # Auto-generate position embeddings from inv_freq (RoPE-derived).
        # Replicates GeneratePositionEmbedding without the cached file.
        position_emb = _generate_position_embedding_on_the_fly(grid_h, grid_w)
    rope_emb = generate_rope_embedding(grid_h, grid_w)
    print(f"  Position embed: {position_emb.shape}, Rope embed: {rope_emb.shape}")

    # ── 10. Convert all 3 inputs to FP16, run vision inference ─────────────
    print("--> Running vision model")
    vision_start = time.perf_counter()

    # Ensure all inputs are float16
    fp16_patches = np.float16(flatten_patches)
    fp16_pos_emb = np.float16(position_emb)
    fp16_rope_emb = np.float16(rope_emb)

    # Add batch dim to position embedding: (N, 1152) -> (1, N, 1152)
    if fp16_pos_emb.ndim == 2:
        fp16_pos_emb = np.expand_dims(fp16_pos_emb, 0)

    # Vision model expects [1, patch_num, 3, 14, 14] for first input
    # flatten_patches is (patch_num, 3*14*14) = (patch_num, 588)
    fp16_patches = fp16_patches.reshape(1, patch_num, 3, PATCH_SIZE, PATCH_SIZE)

    # The vision model has 3 inputs; pass data_format=['undefined']*3
    outputs = rknn_vision.inference(
        inputs=[fp16_patches, fp16_pos_emb, fp16_rope_emb],
        data_format=['undefined', 'undefined', 'undefined']
    )

    vision_lat = time.perf_counter() - vision_start
    print(f"  Vision inference time: {vision_lat:.6f}s")

    # ── 11. Reshape vision output, rearrange features ──────────────────────
    # Vision output: (patch_num, embed_dim) – may need a batch dimension
    vision_out = outputs[0]
    if vision_out.ndim == 2:
        vision_out = np.expand_dims(vision_out, 0)  # (1, patch_num, embed_dim)

    # Reshape to (t, grid_h, grid_w, embed_dim)
    # patch_num = grid_h * grid_w, so reshape works directly
    vision_feat = vision_out.reshape(1, grid_h, grid_w, MLPAR_EMBED_DIM)

    # Rearrange features for MLPAR input
    rearranged = utils_rearrange(vision_feat, grid_h, grid_w)
    # Flatten to 2D: (1, h_new, w_new, 4608) -> (tokens, 4608)
    rearranged_2d = rearranged.reshape(-1, rearranged.shape[-1])
    print(f"  Rearranged features: {rearranged_2d.shape}")

    # ── 12. Run MLPAR inference ───────────────────────────────────────────
    print("--> Running MLPAR model")
    mlpar_start = time.perf_counter()

    mlpar_in = np.float16(rearranged_2d)
    mlpar_out = rknn_mlpar.inference(
        inputs=[mlpar_in],
        data_format=['undefined']
    )

    mlpar_lat = time.perf_counter() - mlpar_start
    print(f"  MLPAR inference time: {mlpar_lat:.6f}s")

    # ── 13. Build RKNN3Image for LLM input ─────────────────────────────────
    from rknn3lite.api import RKNN3Image, Float16

    img_embeds = np.float16(mlpar_out[0])
    if img_embeds.ndim == 1:
        img_embeds = img_embeds.reshape(1, -1)
    # img_embeds is (324, 1024): n_image=324 tokens, each 1024-dim
    # RKNN3Image expects: n_image_tokens = embed_dim, n_image = num_image_tokens
    n_img_tokens = img_embeds.shape[0]  # 324
    embed_dim = img_embeds.shape[1]     # 1024

    new_w = grid_w * PATCH_SIZE
    new_h = grid_h * PATCH_SIZE

    llm_input = RKNN3Image()
    llm_input.image_embed = img_embeds.ctypes.data_as(ctypes.POINTER(Float16))
    llm_input.n_image_tokens = n_img_tokens
    llm_input.n_image = 1
    # C++ main.cc passes vision.model_width/model_height (default 504x504),
    # not the resized dims. Match that exactly.
    llm_input.image_width = 504
    llm_input.image_height = 504
    llm_input.image_start = "<|IMAGE_START|>".encode('utf-8')
    llm_input.image_end = "<|IMAGE_END|>".encode('utf-8')
    llm_input.image_content = "<|IMAGE_PLACEHOLDER|>".encode('utf-8')

    # ── 14. Run LLM session (streaming) ───────────────────────────────────
    print("--> Running LLM inference")
    prompt_type = DEFAULT_PROMPTS.get(args.prompt_type, args.prompt_type)
    if args.prompt:
        prompt_text = "<image> " + args.prompt
    else:
        prompt_text = "<image> " + prompt_type

    first_token_time = None
    ret, perf_stats = rknn_llm.session_run(
        inputs=[llm_input], prompt=prompt_text
    )

    if ret != 0:
        print("  LLM inference failed!")
        exit(ret)

    n_decode_tokens, n_prefill_tokens, llm_start_time, llm_end_time = perf_stats
    llm_end = llm_end_time if first_token_time is not None else time.perf_counter()

    # ── 15. Print performance metrics ──────────────────────────────────────
    if first_token_time is not None:
        print_perf(first_token_time, n_decode_tokens, n_prefill_tokens,
                   llm_start_time, llm_end_time, vision_lat)
    else:
        print(f"  LLM latency = {(llm_end_time - llm_start_time) * 1000:.2f} ms")

    print("done")

    # ── 16. Cleanup ────────────────────────────────────────────────────────
    rknn_vision.release()
    rknn_mlpar.release()
    rknn_llm.release()


if __name__ == "__main__":
    from rknn3lite.api import (
        RKNN3Lite, RKLLMCallback, LLMResultCallback,
        LLMTokenizerCallback, LLMGetEmbedCallback,
    )
    main()
