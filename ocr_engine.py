"""PaddleOCR-VL RKNN3Lite inference engine.

Wraps the inference.py pipeline as an OCREngine class for use by server.py.
inference.py is left untouched; this module re-uses utils/ helpers and
re-implements the orchestration with thread safety and non-streaming output.
"""

from __future__ import annotations

import ctypes
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Optional, Union

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Constants (match inference.py:46-55)
# ---------------------------------------------------------------------------
POSITION_EMBED_DIM = 1152
POSITION_EMBED_GRID = 27
ROPE_DIM = 36
MLPAR_EMBED_DIM = 1152
MLPAR_M1 = 2
MLPAR_M2 = 2
VOCAB_SIZE = 103424
SEQ_LEN = 1024
IMAGE_TOKEN_ID = 100295
EOS_TOKEN_ID = 2

# ---------------------------------------------------------------------------
# Default prompts (match inference.py:60-66)
# ---------------------------------------------------------------------------
DEFAULT_PROMPTS = {
    "ocr":     "OCR:",
    "table":   "Table Recognition:",
    "formula": "Formula Recognition:",
    "chart":   "Chart Recognition:",
    "image":   "Image Recognition:",
}

# ---------------------------------------------------------------------------
# LLM arguments (match inference.py:71-81)
# ---------------------------------------------------------------------------
ARGS = [{
    "max_new_tokens":   1024,
    "top_k":            1,
    "top_p":            0.9,
    "temperature":      0.000001,
    "repeat_penalty":   1.1,
    "vocab_size":       VOCAB_SIZE,
    "special_eos_id":   EOS_TOKEN_ID,
    "max_context_len":  SEQ_LEN,
    "keep_history":     0,
}]


# ---------------------------------------------------------------------------
# Engine configuration
# ---------------------------------------------------------------------------
@dataclass
class EngineConfig:
    """Paths and NPU settings for OCREngine. Defaults match inference.py argparse."""
    vision_rknn: str = "/userdata/rknn_paddleocr_vl_demo/model/PaddleOCR-vision.rknn"
    mlpar_rknn: str = "/userdata/rknn_paddleocr_vl_demo/model/PaddleOCR-vision-mlp_AR.rknn"
    llm_rknn: str = "/userdata/rknn_paddleocr_vl_demo/model/PaddleOCR-llm.rknn"
    tokenizer_path: str = "/userdata/rknn_paddleocr_vl_demo/tokenizer"
    embed_path: str = "/userdata/rknn_paddleocr_vl_demo/model/PaddleOCR-llm.embed.bin"
    position_embed: str = "/userdata/rknn_paddleocr_vl_demo/model/position_embedding_model.bin"
    target: str = "rk1820"
    core_mask: int = 0xff


# ---------------------------------------------------------------------------
# Position embedding fallback (mirrors inference.py:214-280)
# ---------------------------------------------------------------------------
def _generate_position_embedding_on_the_fly(grid_h: int, grid_w: int) -> np.ndarray:
    """Generate position embeddings without loading a .bin file.

    Replicates inference.py:214-280 — synthesizes a (1, 1152, 27, 27) embedding
    grid using inv_freq-derived values and bilinearly resamples to (grid_h, grid_w).
    """
    half_dim = ROPE_DIM // 2
    inv_freq = 1.0 / (10000.0 ** (2.0 * np.arange(half_dim) / ROPE_DIM))
    y_coords = np.arange(POSITION_EMBED_GRID, dtype=np.float32)
    x_coords = np.arange(POSITION_EMBED_GRID, dtype=np.float32)

    c_freq = np.arange(POSITION_EMBED_DIM, dtype=np.float32) / POSITION_EMBED_DIM

    channel_embed = np.zeros((POSITION_EMBED_DIM, POSITION_EMBED_GRID,
                              POSITION_EMBED_GRID), dtype=np.float32)
    for c in range(POSITION_EMBED_DIM):
        phase = c_freq[c] * (2 * np.pi)
        for yi, y in enumerate(y_coords):
            for xi, x in enumerate(x_coords):
                val = (np.sin(y * inv_freq[0] + phase)
                       + np.cos(x * inv_freq[0] + phase)
                       + c_freq[c])
                channel_embed[c, yi, xi] = val

    scale_h = (POSITION_EMBED_GRID / grid_h) if grid_h > 1 else 1.0
    scale_w = (POSITION_EMBED_GRID / grid_w) if grid_w > 1 else 1.0
    y_vals = np.arange(grid_h, dtype=np.float32) * scale_h
    x_vals = np.arange(grid_w, dtype=np.float32) * scale_w

    y0 = np.clip(np.floor(y_vals[:, np.newaxis]), 0, POSITION_EMBED_GRID - 1)
    y1 = np.clip(y0 + 1.0, 0, POSITION_EMBED_GRID - 1)
    x0 = np.clip(np.floor(x_vals[np.newaxis, :]), 0, POSITION_EMBED_GRID - 1)
    x1 = np.clip(x0 + 1.0, 0, POSITION_EMBED_GRID - 1)

    dy = (y_vals[:, np.newaxis] - y0).astype(np.float32)
    dx = (x_vals[np.newaxis, :] - x0).astype(np.float32)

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
# Prompt resolution
# ---------------------------------------------------------------------------
def _resolve_prompt(prompt: Optional[str], prompt_type: str) -> str:
    """Pick the prompt text and prefix with <image>.

    - If prompt_type matches a DEFAULT_PROMPTS key, use the preset.
    - Otherwise use the custom prompt, falling back to "OCR:" if neither given.
    """
    preset = DEFAULT_PROMPTS.get(prompt_type)
    text = preset if preset else (prompt or "OCR:")
    return "<image> " + text


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------
def _compute_metrics(
    vision_latency: float,
    first_token_time: Optional[float],
    perf_stats: tuple,
) -> dict:
    """Convert RKNN3Lite perf_stats into the metrics dict returned by the server.

    perf_stats layout (from inference.py:622):
        (n_decode_tokens, n_prefill_tokens, llm_start_time, llm_end_time)
    Times are seconds (time.perf_counter() values).
    """
    n_decode, n_prefill, llm_start, llm_end = perf_stats

    if first_token_time is not None:
        prefill_ms = (first_token_time - llm_start) * 1000.0
        decode_ms = (llm_end - first_token_time) * 1000.0
    else:
        # Fallback: treat entire LLM span as prefill, decode as 0
        prefill_ms = (llm_end - llm_start) * 1000.0
        decode_ms = 0.0

    total_tokens = n_prefill + n_decode
    total_ms = prefill_ms + decode_ms

    def safe_rate(tokens, ms):
        return (tokens * 1000.0 / ms) if ms > 0 else 0.0

    def safe_per_token(ms, tokens):
        return (ms / tokens) if tokens > 0 else 0.0

    return {
        "vision_latency": vision_latency * 1000.0,
        "prefill_latency": prefill_ms,
        "decode_latency": decode_ms,
        "ttft": prefill_ms,
        "prefill_tokens": int(n_prefill),
        "decode_tokens": int(n_decode),
        "tps": safe_rate(total_tokens, total_ms),
        "tpt": safe_per_token(total_ms, total_tokens),
        "prefill_tps": safe_rate(n_prefill, prefill_ms),
        "prefill_tpt": safe_per_token(prefill_ms, n_prefill),
        "decode_tps": safe_rate(n_decode, decode_ms),
        "decode_tpt": safe_per_token(decode_ms, n_decode),
    }


# ---------------------------------------------------------------------------
# OCREngine — owns RKNN3Lite instances, tokenizer, embeds, callbacks
# ---------------------------------------------------------------------------
class OCREngine:
    """Thread-safe wrapper around the 3-model PaddleOCR-VL RKNN3Lite pipeline.

    Usage:
        cfg = EngineConfig(...)
        engine = OCREngine(cfg)
        engine.init()
        result = engine.run_image("/path/to/img.png", prompt_type="ocr")
        engine.release()
    """

    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg
        self.rknn_vision = None
        self.rknn_mlpar = None
        self.rknn_llm = None
        self.tokenizer = None
        self.embeds_data = None
        self.patch_num = 0
        self._lock = threading.Lock()
        self._first_token_time: Optional[float] = None
        self._accumulated_tokens: list = []
        self._last_output_text: str = ""
        self._callback = None

    def init(self):
        """Load models, tokenizer, embeds; configure callbacks; init_runtime.

        Mirrors inference.py:399-485. Imports rknn3lite.api lazily so the
        module can be imported on non-NPU machines for unit tests.
        """
        from rknn3lite.api import (
            RKNN3Lite, RKLLMCallback,
            LLMResultCallback, LLMTokenizerCallback, LLMGetEmbedCallback,
        )
        from transformers import AutoTokenizer

        cfg = self.cfg
        print(f"[engine] Loading models (target={cfg.target}, core_mask=0x{cfg.core_mask:x})")

        # 1. Create 3 RKNN3Lite instances
        self.rknn_vision = RKNN3Lite()
        self.rknn_mlpar = RKNN3Lite()
        self.rknn_llm = RKNN3Lite(llm_mode=True, verbose=True)

        # 2. Load models
        vision_weight = cfg.vision_rknn.replace(".rknn", ".weight")
        ret = self.rknn_vision.load_rknn(cfg.vision_rknn, vision_weight)
        if ret != 0:
            raise RuntimeError(f"Vision model load failed: {ret}")

        mlpar_weight = cfg.mlpar_rknn.replace(".rknn", ".weight")
        ret = self.rknn_mlpar.load_rknn(cfg.mlpar_rknn, mlpar_weight)
        if ret != 0:
            raise RuntimeError(f"MLPAR model load failed: {ret}")

        llm_weight = cfg.llm_rknn.replace(".rknn", ".weight")
        ret = self.rknn_llm.load_rknn(cfg.llm_rknn, llm_weight)
        if ret != 0:
            raise RuntimeError(f"LLM model load failed: {ret}")
        print("[engine] All models loaded")

        # 3. Tokenizer
        print("[engine] Loading tokenizer")
        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.tokenizer_path, trust_remote_code=True
        )

        # 4. Embeds
        print("[engine] Loading embedding weights")
        self.embeds_data = np.fromfile(cfg.embed_path, dtype=np.float16)
        self.embeds_data = self.embeds_data.reshape(VOCAB_SIZE, -1)
        embed_dim = self.embeds_data.shape[1]
        print(f"[engine] Embedding shape: ({VOCAB_SIZE}, {embed_dim})")

        # 5. Callbacks
        print("[engine] Setting up callbacks")
        callback = RKLLMCallback()
        callback.result_callback = LLMResultCallback(self._result_callback)
        callback.result_userdata = None

        callback.tokenizer_callback = LLMTokenizerCallback(self._tokenizer_callback)
        tok_userdata = ctypes.py_object(self.tokenizer)
        callback.tokenizer_userdata = ctypes.cast(
            ctypes.pointer(tok_userdata), ctypes.c_void_p
        )

        callback.embed_callback = LLMGetEmbedCallback(self._embed_callback)
        emb_userdata = ctypes.py_object(self.embeds_data)
        callback.embed_userdata = ctypes.cast(
            ctypes.pointer(emb_userdata), ctypes.c_void_p
        )
        self._callback = callback

        # 6. init_runtime for all three
        print("[engine] Initializing runtimes")
        ret = self.rknn_vision.init_runtime(target=cfg.target, core_mask=cfg.core_mask)
        if ret != 0:
            raise RuntimeError(f"Vision runtime init failed: {ret}")

        ret = self.rknn_mlpar.init_runtime(target=cfg.target, core_mask=cfg.core_mask)
        if ret != 0:
            raise RuntimeError(f"MLPAR runtime init failed: {ret}")

        ret = self.rknn_llm.init_runtime(
            target=cfg.target, core_mask=cfg.core_mask,
            llm_args=ARGS, llm_callback=callback,
        )
        if ret != 0:
            raise RuntimeError(f"LLM runtime init failed: {ret}")
        print("[engine] All runtimes initialized")

        # 7. Chat template
        ret = self.rknn_llm.set_chat_template(
            system_prompt = "\x00",
            prompt_prefix="<|begin_of_sentence|>User: ",
            prompt_postfix="\nAssistant: ",
        )
        if ret != 0:
            raise RuntimeError(f"set_chat_template failed: {ret}")

        # 8. patch_num from vision input attr
        input_attrs = self.rknn_vision.get_inputs_tensor_attr()
        if not input_attrs:
            raise RuntimeError("Failed to get vision model input attributes")
        self.patch_num = input_attrs[0].shape[1]
        print(f"[engine] patch_num = {self.patch_num}")

    def release(self):
        """Release all RKNN3Lite instances. Idempotent."""
        for attr in ("rknn_vision", "rknn_mlpar", "rknn_llm"):
            inst = getattr(self, attr, None)
            if inst is not None:
                try:
                    inst.release()
                except Exception:
                    pass
                setattr(self, attr, None)

    # ------------------------------------------------------------------
    # LLM callbacks — mirror inference.py:90-208 but accumulate silently
    # ------------------------------------------------------------------
    def _result_callback(self, userdata, result_ptr, state):
        """Accumulate tokens; set first_token_time on first NORMAL batch.

        State values (inference.py:93-95):
            0=NORMAL 1=WAITING 2=FINISH 3=STOP 4=MAX_NEW_TOKEN 5=ERROR
        """
        if state == 5:
            print("[engine] LLM inference error", flush=True)
            return 0

        if state in (2, 3, 4):
            label = {2: "Finished", 3: "Stop", 4: "Max new token reached"}.get(state, "Unknown")
            print(f"[engine] LLM {label}", flush=True)
            return 0

        if state == 1:
            # Waiting for more tokens — no action
            return 0

        # state == 0: NORMAL — new tokens arrived
        n = result_ptr.contents.num_tokens
        new_tokens = [result_ptr.contents.token_ids[i] for i in range(n)]
        self._accumulated_tokens.extend(new_tokens)

        if self._first_token_time is None:
            self._first_token_time = time.perf_counter()

        return 0

    def _tokenizer_callback(self, userdata, text_ptr, text_len, tokens_ptr, n_tokens_max):
        """Tokenize text via self.tokenizer and fill tokens_ptr (int32)."""
        text = text_ptr.decode('utf-8')
        inputs = self.tokenizer(text, return_tensors='np', truncation=True)
        tokens = inputs['input_ids'][0][:n_tokens_max]
        n_tokens = len(tokens)

        if n_tokens <= 0:
            print(f"[engine] Tokenizer produced no tokens for: {text!r}", flush=True)
            return n_tokens

        for i in range(n_tokens):
            ctypes.cast(tokens_ptr, ctypes.POINTER(ctypes.c_int32))[i] = int(tokens[i])
        return n_tokens

    def _embed_callback(self, userdata, tokens_ptr, num_tokens, embed_ptr, length):
        """Fill embed_ptr with FP16 embeddings gathered from self.embeds_data."""
        embeds = ctypes.cast(
            userdata, ctypes.POINTER(ctypes.py_object)
        ).contents.value

        embed_dim = embeds.shape[1]
        expected_len = num_tokens * embed_dim * np.dtype(np.float16).itemsize
        if length != expected_len:
            print(f"[engine] invalid embed buffer: length={length}, expected={expected_len}",
                  flush=True)
            return -1

        dst = np.ctypeslib.as_array(
            ctypes.cast(embed_ptr, ctypes.POINTER(ctypes.c_uint16)),
            shape=(num_tokens * embed_dim,)
        ).view(np.float16)

        token_list = [tokens_ptr[i] for i in range(num_tokens)]
        dst[:] = embeds[token_list].ravel()
        return 0

    def _decode_accumulated(self) -> str:
        """Decode accumulated tokens, trimming any incomplete UTF-8."""
        if not self._accumulated_tokens:
            return ""
        text = self.tokenizer.decode(
            self._accumulated_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if '\ufffd' in text:
            text = text.split('\ufffd', 1)[0]
        return text

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def run_image(
        self,
        img_path_or_array: Union[str, np.ndarray],
        prompt: Optional[str] = None,
        prompt_type: str = "ocr",
    ) -> dict:
        """Run the full vision → mlpar → llm pipeline on one image.

        Thread-safe (serialized by self._lock). Returns {"text", "metrics"}.
        """
        from utils.image_utils import preprocess_image, PATCH_SIZE
        from utils.position_embedding import (
            generate_position_embedding, generate_rope_embedding,
        )
        from utils.rearrange import rearrange_image_feature as utils_rearrange
        from rknn3lite.api import RKNN3Image, Float16

        with self._lock:
            # Reset callback state
            self._accumulated_tokens = []
            self._last_output_text = ""
            self._first_token_time = None

            # 1. Load image
            if isinstance(img_path_or_array, str):
                ori = cv2.imread(img_path_or_array)
                if ori is None:
                    raise ValueError(f"Failed to load image: {img_path_or_array}")
                img = cv2.cvtColor(ori, cv2.COLOR_BGR2RGB)
            else:
                img = img_path_or_array  # assume RGB numpy array

            # 2. Preprocess
            flatten_patches, grid_h, grid_w, _ = preprocess_image(img, self.patch_num)

            # 3. Position + RoPE embeddings
            if self.cfg.position_embed and os.path.isfile(self.cfg.position_embed):
                position_emb = generate_position_embedding(
                    self.cfg.position_embed, grid_h, grid_w
                )
            else:
                position_emb = _generate_position_embedding_on_the_fly(grid_h, grid_w)
            rope_emb = generate_rope_embedding(grid_h, grid_w)

            # 4. Vision inference
            fp16_patches = np.float16(flatten_patches)
            fp16_pos_emb = np.float16(position_emb)
            fp16_rope_emb = np.float16(rope_emb)

            if fp16_pos_emb.ndim == 2:
                fp16_pos_emb = np.expand_dims(fp16_pos_emb, 0)
            fp16_patches = fp16_patches.reshape(
                1, self.patch_num, 3, PATCH_SIZE, PATCH_SIZE
            )

            vision_start = time.perf_counter()
            outputs = self.rknn_vision.inference(
                inputs=[fp16_patches, fp16_pos_emb, fp16_rope_emb],
                data_format=['undefined', 'undefined', 'undefined'],
            )
            vision_lat = time.perf_counter() - vision_start

            # 5. Reshape + rearrange
            vision_out = outputs[0]
            if vision_out.ndim == 2:
                vision_out = np.expand_dims(vision_out, 0)
            vision_feat = vision_out.reshape(1, grid_h, grid_w, MLPAR_EMBED_DIM)
            rearranged = utils_rearrange(vision_feat, grid_h, grid_w)
            rearranged_2d = rearranged.reshape(-1, rearranged.shape[-1])

            # 6. MLPAR inference
            mlpar_in = np.float16(rearranged_2d)
            mlpar_out = self.rknn_mlpar.inference(
                inputs=[mlpar_in], data_format=['undefined']
            )

            # 7. Build RKNN3Image
            img_embeds = np.float16(mlpar_out[0])
            if img_embeds.ndim == 1:
                img_embeds = img_embeds.reshape(1, -1)
            n_img_tokens = img_embeds.shape[0]
            new_w = grid_w * PATCH_SIZE
            new_h = grid_h * PATCH_SIZE

            llm_input = RKNN3Image()
            llm_input.image_embed = img_embeds.ctypes.data_as(ctypes.POINTER(Float16))
            llm_input.n_image_tokens = n_img_tokens
            llm_input.n_image = 1
            llm_input.image_width = new_w
            llm_input.image_height = new_h
            llm_input.image_start = "<|IMAGE_START|>".encode('utf-8')
            llm_input.image_end = "<|IMAGE_END|>".encode('utf-8')
            llm_input.image_content = "<|IMAGE_PLACEHOLDER|>".encode('utf-8')

            # 8. LLM session_run
            prompt_text = _resolve_prompt(prompt, prompt_type)
            ret, perf_stats = self.rknn_llm.session_run(
                inputs=[llm_input], prompt=prompt_text
            )
            if ret != 0:
                raise RuntimeError(f"LLM session_run failed: {ret}")

            llm_end = (
                perf_stats[3] if self._first_token_time is not None
                else time.perf_counter()
            )

            text = self._decode_accumulated()
            metrics = _compute_metrics(vision_lat, self._first_token_time, perf_stats)

            return {"text": text, "metrics": metrics}
