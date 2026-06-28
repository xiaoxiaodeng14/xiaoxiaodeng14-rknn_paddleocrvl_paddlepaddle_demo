#!/usr/bin/env python3
"""PaddleOCR-VL RKNN3Lite HTTP server.

Unified /ocr endpoint accepts images (PNG/JPG/JPEG/BMP/WEBP) and PDFs.
PDFs are parsed server-side with PyMuPDF: each page rendered to PNG and
sent through the same OCREngine.run_image pipeline.

Usage:
    python3 server.py --port 8080
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import traceback

# Make ocr_engine importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify  # noqa: E402

import fitz  # PyMuPDF  # noqa: E402

from ocr_engine import EngineConfig, OCREngine  # noqa: E402

app = Flask(__name__)

# Module-level state — populated by init_model()
cfg: EngineConfig = None
engine: OCREngine = None
MAX_PDF_PAGES_DEFAULT = 10
PDF_DEFAULT_DPI = 200
server_max_pdf_pages = MAX_PDF_PAGES_DEFAULT


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _detect_type(filename: str, head_bytes: bytes):
    """Decide whether the upload is an image or PDF.

    Checks file extension AND magic bytes. Magic wins on conflict. Returns
    "image", "pdf", or None.
    """
    name = (filename or "").lower()
    head = head_bytes or b""

    # Magic-byte checks (head may be shorter than the full signature)
    is_pdf_magic = head.startswith(b"%PDF-")
    is_png_magic = head.startswith(b"\x89PNG\r\n\x1a\n")
    is_jpeg_magic = head.startswith(b"\xff\xd8\xff")
    is_bmp_magic = head.startswith(b"BM")
    is_webp_magic = head.startswith(b"RIFF") and b"WEBP" in head[:16]
    is_image_magic = is_png_magic or is_jpeg_magic or is_bmp_magic or is_webp_magic

    if is_pdf_magic:
        return "pdf"
    if is_image_magic:
        return "image"

    # Fall back to extension if magic didn't match
    if name.endswith(".pdf"):
        return "pdf"
    if name.endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
        return "image"

    return None


def _build_page_markdown(text: str, page_num):
    """Wrap page text with a '## Page N' header if page_num given."""
    if page_num is None:
        return text
    return f"## Page {page_num}\n\n{text}"


def _print_metrics_server(tag: str, metrics: dict):
    """Print a perf table to server stdout after each inference.

    Format mirrors inference.py:print_perf. tag is 'image' or 'pdf page N'.
    """
    if not metrics:
        return
    print(f"[server] metrics (tag={tag})")
    print("-" * 80)
    print("  %-12s  %15s  %8s  %23s  %23s" % (
        "Stage", "Total Time (ms)", "Tokens", "Time per Token (ms)", "Tokens per Second"))
    print("-" * 80)

    prefill_ms = metrics["prefill_latency"]
    prefill_tokens = int(metrics["prefill_tokens"])
    prefill_tpt = metrics["prefill_tpt"]
    prefill_tps = metrics["prefill_tps"]
    print("  %-12s  %15.2f  %8d  %23.2f  %23.2f" % (
        "Prefill", prefill_ms, prefill_tokens, prefill_tpt, prefill_tps))

    decode_ms = metrics["decode_latency"]
    decode_tokens = int(metrics["decode_tokens"])
    decode_tpt = metrics["decode_tpt"]
    decode_tps = metrics["decode_tps"]
    print("  %-12s  %15.2f  %8d  %23.2f  %23.2f" % (
        "Generate", decode_ms, decode_tokens, decode_tpt, decode_tps))
    print("-" * 80)

    vision_ms = metrics["vision_latency"]
    fps = (1000.0 / vision_ms) if vision_ms > 0 else 0.0
    print(" Vision latency = %.2f ms, FPS = %.2f" % (vision_ms, fps))


# ---------------------------------------------------------------------------
# Model init
# ---------------------------------------------------------------------------
def init_model(args):
    """Build EngineConfig from CLI args, create + init OCREngine."""
    global cfg, engine
    cfg = EngineConfig(
        vision_rknn=args.vision_rknn,
        mlpar_rknn=args.mlpar_rknn,
        llm_rknn=args.llm_rknn,
        tokenizer_path=args.tokenizer_path,
        embed_path=args.embed_path,
        position_embed=args.position_embed,
        target=args.target,
        core_mask=args.core_mask,
    )
    engine = OCREngine(cfg)
    engine.init()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/ocr", methods=["POST"])
def ocr():
    if engine is None:
        return jsonify({"error": "Model not initialized"}), 503

    if "file" not in request.files:
        return jsonify({"error": "No file provided. Use form field 'file'."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    prompt = request.form.get("prompt", "OCR:")
    prompt_type = request.form.get("prompt_type", "ocr")
    try:
        dpi = int(request.form.get("dpi", PDF_DEFAULT_DPI))
    except ValueError:
        dpi = PDF_DEFAULT_DPI
    try:
        max_pages = int(request.form.get("max_pages", server_max_pdf_pages))
    except ValueError:
        max_pages = server_max_pdf_pages
    # Clamp to server-side cap
    max_pages = min(max_pages, server_max_pdf_pages)

    # Save upload to temp (preserve extension)
    upload_tmp = None
    try:
        suffix = os.path.splitext(file.filename)[1] or ".bin"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            file.save(tmp)
            upload_tmp = tmp.name

        # Read head bytes for magic detection
        with open(upload_tmp, "rb") as f:
            head = f.read(16)

        kind = _detect_type(file.filename, head)
        if kind is None:
            return jsonify({
                "error": f"Unsupported file type: {file.filename!r}"
            }), 400

        if kind == "image":
            result = engine.run_image(upload_tmp, prompt=prompt, prompt_type=prompt_type)
            _print_metrics_server("image", result["metrics"])
            return jsonify({
                "type": "image",
                "text": result["text"],
                "markdown": result["text"],
                "metrics": result["metrics"],
                "truncated": False,
            })

        # kind == "pdf"
        return _handle_pdf(upload_tmp, prompt, prompt_type, dpi, max_pages)

    except fitz.FileDataError:
        return jsonify({"error": "Invalid or corrupted PDF file"}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    finally:
        if upload_tmp and os.path.exists(upload_tmp):
            try:
                os.unlink(upload_tmp)
            except OSError:
                pass


def _handle_pdf(pdf_path, prompt, prompt_type, dpi, max_pages):
    """Render each PDF page to PNG, run OCREngine, assemble per-page results."""
    doc = fitz.open(pdf_path)
    total = min(len(doc), max_pages)
    pages_result = []
    md_parts = []
    first_metrics = None

    for i in range(total):
        pix = doc[i].get_pixmap(dpi=dpi)
        png_bytes = pix.tobytes("png")
        page_tmp = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                tmp.write(png_bytes)
                page_tmp = tmp.name

            r = engine.run_image(page_tmp, prompt=prompt, prompt_type=prompt_type)
            _print_metrics_server(f"pdf page {i+1}", r["metrics"])
            page_md = _build_page_markdown(r["text"], i + 1)
            pages_result.append({
                "page": i + 1,
                "text": r["text"],
                "markdown": page_md,
            })
            md_parts.append(page_md)
            if i == 0:
                first_metrics = r["metrics"]
        except Exception as e:
            page_md = _build_page_markdown(f"[Error] {e}", i + 1)
            pages_result.append({
                "page": i + 1,
                "text": "",
                "markdown": page_md,
                "error": str(e),
            })
            md_parts.append(page_md)
        finally:
            if page_tmp and os.path.exists(page_tmp):
                try:
                    os.unlink(page_tmp)
                except OSError:
                    pass

    truncated = len(doc) > total
    doc.close()

    response = {
        "type": "pdf",
        "text": "\n\n".join(p["text"] for p in pages_result),
        "markdown": "\n\n---\n\n".join(md_parts),
        "metrics": first_metrics,
        "truncated": truncated,
        "total_pages": total,
        "pages": pages_result,
    }
    return jsonify(response)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok" if engine is not None else "not_ready",
        "model_dir": os.path.dirname(cfg.vision_rknn) if cfg else "",
        "target": cfg.target if cfg else "",
    })


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    global server_max_pdf_pages, PDF_DEFAULT_DPI
    parser = argparse.ArgumentParser(description="PaddleOCR-VL RKNN3Lite Server")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--vision_rknn", type=str,
                        default=EngineConfig.vision_rknn)
    parser.add_argument("--mlpar_rknn", type=str,
                        default=EngineConfig.mlpar_rknn)
    parser.add_argument("--llm_rknn", type=str,
                        default=EngineConfig.llm_rknn)
    parser.add_argument("--tokenizer_path", type=str,
                        default=EngineConfig.tokenizer_path)
    parser.add_argument("--embed_path", type=str,
                        default=EngineConfig.embed_path)
    parser.add_argument("--position_embed", type=str,
                        default=EngineConfig.position_embed)
    parser.add_argument("--target", type=str, default="rk1820",
                        choices=["rk1820", "rk1828"])
    parser.add_argument("--core_mask", type=lambda x: int(x, 0), default=0xff,
                        help="NPU core mask (default 0xff)")
    parser.add_argument("--max_pdf_pages", type=int, default=MAX_PDF_PAGES_DEFAULT,
                        help="Server-side cap on PDF pages per request")
    parser.add_argument("--default_dpi", type=int, default=PDF_DEFAULT_DPI)

    args = parser.parse_args()

    # Stash the server-side cap and DPI where route handlers can read them
    server_max_pdf_pages = args.max_pdf_pages
    PDF_DEFAULT_DPI = args.default_dpi

    print(f"[server] Initializing model (target={args.target}, "
          f"core_mask=0x{args.core_mask:x})...")
    init_model(args)
    print(f"[server] Starting on {args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=False)


if __name__ == "__main__":
    main()
