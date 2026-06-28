#!/usr/bin/env python3
"""PaddleOCR-VL RKNN3Lite client.

Sends an image or PDF to the RKNN3Lite server's /ocr endpoint and prints
the OCR result + metrics. Output format mirrors python_binding/paddleocr_vl_client.py.

Usage:
    python3 client.py --file test.png
    python3 client.py --file doc.pdf --max_pages 5 --dpi 300
    python3 client.py --server http://192.168.46.102:8080 --file test.png --prompt_type table
"""

from __future__ import annotations

import argparse
import os
import sys


try:
    import requests
except ImportError:
    print("requests library not found. Install with: pip3 install requests")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Output formatters
# ---------------------------------------------------------------------------
def _print_metrics(metrics):
    if not metrics:
        return
    print("-" * 90)
    print("  {:<12} {:>15} {:>8} {:>18} {:>18}".format(
        "Stage", "Total Time (ms)", "Tokens", "Time/Token (ms)", "Tokens/sec"))
    print("-" * 90)

    prefill_ms = metrics["prefill_latency"]
    prefill_tokens = int(metrics["prefill_tokens"])
    print("  {:<12} {:>15.2f} {:>8} {:>18.2f} {:>18.2f}".format(
        "Prefill", prefill_ms, prefill_tokens,
        metrics["prefill_tpt"], metrics["prefill_tps"]))

    decode_ms = metrics["decode_latency"]
    decode_tokens = int(metrics["decode_tokens"])
    print("  {:<12} {:>15.2f} {:>8} {:>18.2f} {:>18.2f}".format(
        "Generate", decode_ms, decode_tokens,
        metrics["decode_tpt"], metrics["decode_tps"]))

    print("-" * 90)
    print("  TTFT: {:.2f} ms".format(metrics["ttft"]))
    print("  Vision latency: {:.2f} ms".format(metrics["vision_latency"]))
    print("  Total tokens: {}".format(prefill_tokens + decode_tokens))
    print("  Overall TPS: {:.2f} tokens/s".format(metrics["tps"]))
    print("=" * 90)


def _print_image_result(result):
    print()
    print("=" * 90)
    print("OCR Result:")
    print(result["text"])
    print()
    print("-" * 90)
    print("Markdown:")
    print(result.get("markdown", result["text"]))
    print()
    _print_metrics(result.get("metrics"))


def _print_pdf_result(result):
    print()
    print("=" * 90)
    print("PDF OCR Result ({} pages)".format(result["total_pages"]))
    if result.get("truncated"):
        print("(Results limited to first {} pages)".format(result["total_pages"]))
    print("=" * 90)

    for page in result["pages"]:
        print()
        print("--- Page {} ---".format(page["page"]))
        print(page["text"])
        if "error" in page:
            print(f"[ERROR] {page['error']}")

    print()
    print("-" * 90)
    print("Full Markdown:")
    print(result["markdown"])
    print()

    if "metrics" in result and result["metrics"] is not None:
        _print_metrics(result["metrics"])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="PaddleOCR-VL RKNN3Lite Client")
    parser.add_argument("--server", type=str,
                        default="http://192.168.46.102:8080",
                        help="Server URL")
    parser.add_argument("--file", type=str, required=True,
                        help="Path to image or PDF file")
    parser.add_argument("--prompt", type=str, default="OCR:",
                        help="Custom prompt text (used when prompt_type is unknown)")
    parser.add_argument("--prompt_type", type=str, default="ocr",
                        choices=["ocr", "table", "chart", "formula", "image"],
                        help="Preset prompt type")
    parser.add_argument("--dpi", type=int, default=200,
                        help="PDF rendering DPI")
    parser.add_argument("--max_pages", type=int, default=10,
                        help="Max PDF pages to process")
    parser.add_argument("--timeout", type=int, default=600,
                        help="HTTP timeout in seconds")
    args = parser.parse_args()

    if not os.path.isfile(args.file):
        print(f"[client] Error: file not found: {args.file}")
        sys.exit(1)

    url = args.server.rstrip("/") + "/ocr"
    print(f"[client] Sending {args.file} to {url} ...")

    with open(args.file, "rb") as f:
        files = {"file": (os.path.basename(args.file), f)}
        data = {
            "prompt": args.prompt,
            "prompt_type": args.prompt_type,
            "dpi": str(args.dpi),
            "max_pages": str(args.max_pages),
        }
        try:
            resp = requests.post(url, files=files, data=data, timeout=args.timeout)
        except requests.exceptions.RequestException as e:
            print(f"[client] Request failed: {e}")
            sys.exit(1)

    if resp.status_code != 200:
        print(f"[client] Error: HTTP {resp.status_code}")
        print(resp.text)
        sys.exit(1)

    try:
        result = resp.json()
    except ValueError:
        print(f"[client] Error: invalid JSON response")
        print(resp.text[:500])
        sys.exit(1)

    if result.get("type") == "image":
        _print_image_result(result)
    elif result.get("type") == "pdf":
        _print_pdf_result(result)
    else:
        print(f"[client] Error: unknown response type: {result}")
        sys.exit(1)


if __name__ == "__main__":
    main()
