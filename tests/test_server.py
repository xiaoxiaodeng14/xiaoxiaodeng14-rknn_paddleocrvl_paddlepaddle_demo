import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import server  # noqa: E402


# ---------------------------------------------------------------------------
# _detect_type
# ---------------------------------------------------------------------------
def test_detect_pdf_by_extension_and_magic():
    head = b"%PDF-1.4\n"
    assert server._detect_type("doc.pdf", head) == "pdf"


def test_detect_png_by_extension_and_magic():
    head = b"\x89PNG\r\n\x1a\n"
    assert server._detect_type("img.png", head) == "image"


def test_detect_jpeg_by_extension_and_magic():
    head = b"\xff\xd8\xff\xe0"
    assert server._detect_type("img.jpg", head) == "image"


def test_detect_jpeg_extension_jpeg():
    head = b"\xff\xd8\xff\xe1"
    assert server._detect_type("img.jpeg", head) == "image"


def test_detect_bmp_by_extension_and_magic():
    head = b"BM6\x00\x00"
    assert server._detect_type("img.bmp", head) == "image"


def test_detect_webp_by_extension_and_magic():
    head = b"RIFF\x00\x00\x00\x00WEBP"
    assert server._detect_type("img.webp", head) == "image"


def test_detect_pdf_magic_unknown_extension():
    # Extension not recognized but magic says PDF
    head = b"%PDF-1.7"
    assert server._detect_type("file.bin", head) == "pdf"


def test_detect_image_magic_unknown_extension():
    head = b"\x89PNG\r\n\x1a\n"
    assert server._detect_type("file.bin", head) == "image"


def test_detect_type_unknown_returns_none():
    head = b"\x00\x01\x02\x03\x04"
    assert server._detect_type("file.xyz", head) is None


def test_detect_type_empty_head_unknown_ext():
    assert server._detect_type("file.xyz", b"") is None


def test_detect_type_extension_pdf_but_magic_image():
    # Conflict: trust magic
    head = b"\x89PNG\r\n\x1a\n"
    assert server._detect_type("file.pdf", head) == "image"


# ---------------------------------------------------------------------------
# _build_page_markdown
# ---------------------------------------------------------------------------
def test_build_page_markdown_no_page():
    assert server._build_page_markdown("hello", None) == "hello"


def test_build_page_markdown_with_page():
    assert server._build_page_markdown("hello", 3) == "## Page 3\n\nhello"
