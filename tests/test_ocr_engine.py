import os
import sys
from dataclasses import dataclass

# Make rknn3lite importable when running from tests/ dir
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# These imports must work without NPU — ocr_engine.py should not import rknn3lite
# at module load time, only inside OCREngine.init().
import ocr_engine  # noqa: E402
import numpy as np


def test_constants_match_inference_py():
    assert ocr_engine.POSITION_EMBED_DIM == 1152
    assert ocr_engine.POSITION_EMBED_GRID == 27
    assert ocr_engine.ROPE_DIM == 36
    assert ocr_engine.MLPAR_EMBED_DIM == 1152
    assert ocr_engine.MLPAR_M1 == 2
    assert ocr_engine.MLPAR_M2 == 2
    assert ocr_engine.VOCAB_SIZE == 103424
    assert ocr_engine.SEQ_LEN == 1024
    assert ocr_engine.IMAGE_TOKEN_ID == 100295
    assert ocr_engine.EOS_TOKEN_ID == 2


def test_default_prompts_match_inference_py():
    expected = {
        "ocr":     "OCR:",
        "table":   "Table Recognition:",
        "formula": "Formula Recognition:",
        "chart":   "Chart Recognition:",
        "image":   "Image Recognition:",
    }
    assert ocr_engine.DEFAULT_PROMPTS == expected


def test_args_match_inference_py():
    assert isinstance(ocr_engine.ARGS, list) and len(ocr_engine.ARGS) == 1
    a = ocr_engine.ARGS[0]
    assert a["max_new_tokens"] == 1024
    assert a["top_k"] == 1
    assert a["top_p"] == 0.9
    assert abs(a["temperature"] - 0.000001) < 1e-12
    assert a["repeat_penalty"] == 1.1
    assert a["vocab_size"] == ocr_engine.VOCAB_SIZE
    assert a["special_eos_id"] == ocr_engine.EOS_TOKEN_ID
    assert a["max_context_len"] == ocr_engine.SEQ_LEN
    assert a["keep_history"] == 0


def test_engine_config_defaults_match_inference_py():
    cfg = ocr_engine.EngineConfig()
    assert cfg.vision_rknn == "/userdata/rknn_paddleocr_vl_demo/model/PaddleOCR-vision.rknn"
    assert cfg.mlpar_rknn == "/userdata/rknn_paddleocr_vl_demo/model/PaddleOCR-vision-mlp_AR.rknn"
    assert cfg.llm_rknn == "/userdata/rknn_paddleocr_vl_demo/model/PaddleOCR-llm.rknn"
    assert cfg.tokenizer_path == "/userdata/rknn_paddleocr_vl_demo/tokenizer"
    assert cfg.embed_path == "/userdata/rknn_paddleocr_vl_demo/model/PaddleOCR-llm.embed.bin"
    assert cfg.position_embed == "/userdata/rknn_paddleocr_vl_demo/model/position_embedding_model.bin"
    assert cfg.target == "rk1820"
    assert cfg.core_mask == 0xff


def test_position_embed_on_the_fly_shape():
    grid_h, grid_w = 4, 6
    emb = ocr_engine._generate_position_embedding_on_the_fly(grid_h, grid_w)
    assert emb.shape == (grid_h * grid_w, ocr_engine.POSITION_EMBED_DIM)
    assert emb.dtype == np.float32


def test_position_embed_on_the_fly_grid_1():
    emb = ocr_engine._generate_position_embedding_on_the_fly(1, 1)
    assert emb.shape == (1, ocr_engine.POSITION_EMBED_DIM)


def test_resolve_prompt_preset_ocr():
    assert ocr_engine._resolve_prompt(None, "ocr") == "<image> OCR:"


def test_resolve_prompt_preset_table():
    assert ocr_engine._resolve_prompt(None, "table") == "<image> Table Recognition:"


def test_resolve_prompt_custom_overrides_when_type_unknown():
    assert ocr_engine._resolve_prompt("translate to English", "custom") == "<image> translate to English"


def test_resolve_prompt_falls_back_to_ocr_default():
    # Unknown prompt_type and no prompt -> default to "OCR:"
    assert ocr_engine._resolve_prompt(None, "unknown") == "<image> OCR:"


def test_compute_metrics_basic():
    # prefill 100 ms (1 token), decode 1000 ms (10 tokens), vision 500 ms
    vision_lat = 0.5
    llm_start = 1000.0
    first_token_time = 1000.1   # 100 ms after llm_start
    llm_end = 1001.1            # 1000 ms after first_token
    perf_stats = (10, 1, llm_start, llm_end)  # (n_decode, n_prefill, start, end)

    m = ocr_engine._compute_metrics(vision_lat, first_token_time, perf_stats)

    assert m["vision_latency"] == 500.0
    assert abs(m["prefill_latency"] - 100.0) < 1e-3
    assert abs(m["decode_latency"] - 1000.0) < 1e-3
    assert abs(m["ttft"] - 100.0) < 1e-3
    assert m["prefill_tokens"] == 1
    assert m["decode_tokens"] == 10
    assert abs(m["prefill_tps"] - 10.0) < 1e-3          # 1 / 0.1
    assert abs(m["prefill_tpt"] - 100.0) < 1e-3         # 100 / 1
    assert abs(m["decode_tps"] - 10.0) < 1e-3           # 10 / 1.0
    assert abs(m["decode_tpt"] - 100.0) < 1e-3          # 1000 / 10
    # total: 11 tokens / 1.1 s = 10 tps
    assert abs(m["tps"] - 10.0) < 1e-3
    assert abs(m["tpt"] - 100.0) < 1e-3


def test_compute_metrics_no_first_token():
    # first_token_time None — prefill/decode fall back to llm_end-llm_start
    vision_lat = 0.5
    llm_start = 1000.0
    llm_end = 1001.1
    perf_stats = (10, 1, llm_start, llm_end)

    m = ocr_engine._compute_metrics(vision_lat, None, perf_stats)

    # prefill_latency = (llm_end - llm_start) * 1000 = 1100 ms; decode = 0
    assert abs(m["prefill_latency"] - 1100.0) < 1e-3
    assert m["decode_latency"] == 0.0
    assert m["prefill_tokens"] == 1
    assert m["decode_tokens"] == 10
    assert m["decode_tps"] == 0.0
    assert m["decode_tpt"] == 0.0


def test_compute_metrics_zero_prefill():
    # prefill_tokens=0 — prefill_tps/tpt must be 0 (no div-by-zero)
    vision_lat = 0.5
    llm_start = 1000.0
    first_token_time = 1000.1
    llm_end = 1001.1
    perf_stats = (10, 0, llm_start, llm_end)

    m = ocr_engine._compute_metrics(vision_lat, first_token_time, perf_stats)
    assert m["prefill_tps"] == 0.0
    assert m["prefill_tpt"] == 0.0
    assert m["prefill_tokens"] == 0
