"""Render one filing page as PNG and locate a chunk's text on it, for the console viewer.

Chunks store text and page number but no coordinates (ADR 0007), so each line of the
chunk is searched on the page with PDFium; lines that are not found are skipped.
"""

import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pypdfium2

FILING_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,120}")
MIN_LINE_CHARS = 8  # shorter lines (page numbers, single figures) match too many places
MAX_LINES = 80
DEFAULT_SCALE = 2.0  # 144 dpi
MIN_SCALE, MAX_SCALE = 1.0, 4.0  # 72 to 288 dpi; the page asks for its panel width

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class PageImage:
    """A rendered page: PNG bytes, pixel size, highlight boxes and the page count."""

    png: bytes
    width: int
    height: int
    boxes: list[Box]
    page_count: int


def pdf_path(pdf_dir: Path, filing_id: str) -> Path:
    """Return the PDF of a filing inside pdf_dir. Rejects ids that could leave the folder."""
    if not FILING_ID.fullmatch(filing_id) or ".." in filing_id:
        raise ValueError(f"Invalid filing id {filing_id!r}.")
    root = pdf_dir.resolve()
    path = (root / f"{filing_id}.pdf").resolve()
    if path.parent != root:
        raise ValueError(f"Invalid filing id {filing_id!r}.")
    if not path.is_file():
        raise FileNotFoundError(f"No local PDF for filing {filing_id}.")
    return path


def search_lines(text: str) -> list[str]:
    """Return the distinct lines of a chunk worth searching for, in order."""
    lines: list[str] = []
    for raw in text.split("\n"):
        line = raw.strip()
        if len(line) >= MIN_LINE_CHARS and line not in lines:
            lines.append(line)
    return lines[:MAX_LINES]


def fraction_boxes(rects: list[Box], width: float, height: float) -> list[Box]:
    """Convert PDF rectangles (left, bottom, right, top in points) to page fractions.

    The result is (x, y, w, h) with the origin at the top left, clipped to the page.
    """
    boxes: list[Box] = []
    for left, bottom, right, top in rects:
        x0, x1 = max(0.0, left / width), min(1.0, right / width)
        y0, y1 = max(0.0, 1 - top / height), min(1.0, 1 - bottom / height)
        if x1 > x0 and y1 > y0:
            boxes.append((round(x0, 4), round(y0, 4), round(x1 - x0, 4), round(y1 - y0, 4)))
    return boxes


def _same_line(a: Box, b: Box) -> bool:
    overlap = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return overlap >= 0.5 * min(a[3], b[3])


def _join(a: Box, b: Box) -> Box:
    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
    x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
    return (round(x0, 4), round(y0, 4), round(x1 - x0, 4), round(y1 - y0, 4))


def merge_line_boxes(boxes: list[Box], gap: float = 0.02) -> list[Box]:
    """Join boxes on the same text line into one box per run of nearby words.

    Two boxes are on the same line when their vertical extents overlap by at least half of
    the smaller height; they join when the horizontal gap between them is at most gap.
    """
    lines: list[list[Box]] = []
    for box in sorted(boxes, key=lambda b: b[1]):
        line = next((ln for ln in lines if _same_line(ln[0], box)), None)
        if line is None:
            lines.append([box])
        else:
            line.append(box)
    merged: list[Box] = []
    for line in lines:
        run: list[Box] = []
        for box in sorted(line, key=lambda b: b[0]):
            if run and box[0] - (run[-1][0] + run[-1][2]) <= gap:
                run[-1] = _join(run[-1], box)
            else:
                run.append(box)
        merged.extend(run)
    return merged


def encode_png(rgb: np.ndarray) -> bytes:
    """Encode an (height, width, 3) uint8 array as a PNG file."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected an (height, width, 3) uint8 array.")
    height, width, _ = rgb.shape
    rows = np.hstack([np.zeros((height, 1), dtype=np.uint8), rgb.reshape(height, width * 3)])

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    pixels = zlib.compress(rows.tobytes(), 6)
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")
    )


def _find_rects(page: pypdfium2.PdfPage, lines: list[str]) -> list[Box]:
    textpage = page.get_textpage()
    try:
        rects: list[Box] = []
        for line in lines:
            searcher = textpage.search(line, match_case=False, match_whole_word=False)
            occurrence = searcher.get_next()
            searcher.close()
            if occurrence is None:
                continue
            index, count = occurrence
            for i in range(textpage.count_rects(index, count)):
                rects.append(tuple(float(v) for v in textpage.get_rect(i)))  # type: ignore[arg-type]
        return rects
    finally:
        textpage.close()


def render_page(
    path: Path, page_number: int, highlight: str = "", scale: float = DEFAULT_SCALE
) -> PageImage:
    """Render page page_number (1-based) of path at scale (1 = 72 dpi) and locate highlight.

    Raises ValueError for a page outside the document or a scale outside MIN_SCALE..MAX_SCALE.
    """
    if not MIN_SCALE <= scale <= MAX_SCALE:
        raise ValueError(f"Scale {scale} is outside {MIN_SCALE}..{MAX_SCALE}.")
    document = pypdfium2.PdfDocument(path)
    try:
        count = len(document)
        if not 1 <= page_number <= count:
            raise ValueError(f"Page {page_number} is outside 1..{count}.")
        page = document[page_number - 1]
        try:
            width, height = page.get_size()
            rects = _find_rects(page, search_lines(highlight)) if highlight else []
            bitmap = page.render(scale=scale, rev_byteorder=True)
            rgb = np.ascontiguousarray(bitmap.to_numpy()[:, :, :3])
            bitmap.close()
        finally:
            page.close()
        boxes = merge_line_boxes(fraction_boxes(rects, width, height))
        return PageImage(encode_png(rgb), rgb.shape[1], rgb.shape[0], boxes, count)
    finally:
        document.close()
