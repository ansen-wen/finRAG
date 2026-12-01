"""Tests for page rendering and evidence location in the console viewer."""

import struct
import zlib

import numpy as np
import pytest

from finrag.web.pdf_view import (
    encode_png,
    fraction_boxes,
    merge_line_boxes,
    pdf_path,
    render_page,
    search_lines,
)
from tests.pdf_fixture import make_pdf

LINES = ["SampleCo annual report", "Operating income was 187.5 million dollars", "x"]


@pytest.fixture
def pdf_dir(tmp_path):
    (tmp_path / "TEST-SAMPLE-0001.pdf").write_bytes(make_pdf([LINES, ["Second page text"]]))
    return tmp_path


def test_pdf_path_finds_a_filing(pdf_dir):
    assert pdf_path(pdf_dir, "TEST-SAMPLE-0001").name == "TEST-SAMPLE-0001.pdf"


@pytest.mark.parametrize("filing_id", ["../secret", "a/b", "", ".hidden", "a..b"])
def test_pdf_path_rejects_ids_that_leave_the_folder(pdf_dir, filing_id):
    with pytest.raises(ValueError, match="Invalid filing id"):
        pdf_path(pdf_dir, filing_id)


def test_pdf_path_reports_a_missing_file(pdf_dir):
    with pytest.raises(FileNotFoundError, match="No local PDF"):
        pdf_path(pdf_dir, "MISSING")


def test_search_lines_skips_short_and_repeated_lines():
    text = "Revenue grew strongly\n 12 \nRevenue grew strongly\n\nNet income rose"
    assert search_lines(text) == ["Revenue grew strongly", "Net income rose"]


def test_fraction_boxes_use_a_top_left_origin_and_clip():
    boxes = fraction_boxes([(61.2, 712.8, 306.0, 792.0), (-10, -10, -5, -5)], 612.0, 792.0)
    assert boxes == [(0.1, 0.0, 0.4, 0.1)]


def test_encode_png_writes_a_valid_file():
    rgb = np.full((2, 3, 3), 200, dtype=np.uint8)
    png = encode_png(rgb)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    width, height = struct.unpack(">II", png[16:24])
    assert (width, height) == (3, 2)
    idat = png.index(b"IDAT")
    size = struct.unpack(">I", png[idat - 4 : idat])[0]
    assert len(zlib.decompress(png[idat + 4 : idat + 4 + size])) == 2 * (1 + 3 * 3)


def test_encode_png_rejects_other_arrays():
    with pytest.raises(ValueError, match="uint8"):
        encode_png(np.zeros((2, 2), dtype=np.uint8))


def test_render_page_highlights_the_chunk_lines(pdf_dir):
    image = render_page(
        pdf_dir / "TEST-SAMPLE-0001.pdf",
        1,
        "Operating income was 187.5 million dollars\nnot here at all",
    )
    assert image.page_count == 2
    assert image.png.startswith(b"\x89PNG")
    assert len(image.boxes) == 1
    x, y, w, h = image.boxes[0]
    assert 0.1 < x < 0.15 and 0.05 < y < 0.1 and w > 0.2 and 0 < h < 0.05


def test_render_page_without_highlight_and_out_of_range(pdf_dir):
    assert render_page(pdf_dir / "TEST-SAMPLE-0001.pdf", 2).boxes == []
    with pytest.raises(ValueError, match="outside 1..2"):
        render_page(pdf_dir / "TEST-SAMPLE-0001.pdf", 3)


def test_render_page_scale_sets_the_pixel_size(pdf_dir):
    small = render_page(pdf_dir / "TEST-SAMPLE-0001.pdf", 1, scale=1.0)
    large = render_page(pdf_dir / "TEST-SAMPLE-0001.pdf", 1, scale=3.0)
    assert (small.width, small.height) == (612, 792)
    assert (large.width, large.height) == (1836, 2376)
    with pytest.raises(ValueError, match="Scale"):
        render_page(pdf_dir / "TEST-SAMPLE-0001.pdf", 1, scale=5.0)


def test_merge_line_boxes_joins_words_on_one_line_only():
    words = [(0.30, 0.100, 0.05, 0.010), (0.10, 0.101, 0.10, 0.010), (0.21, 0.100, 0.08, 0.010)]
    far = (0.80, 0.100, 0.05, 0.010)
    below = (0.10, 0.120, 0.20, 0.010)
    merged = merge_line_boxes([*words, far, below])
    assert merged == [(0.1, 0.1, 0.25, 0.011), far, below]
