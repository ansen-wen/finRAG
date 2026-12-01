"""Convert the table-like pages of FinanceBench filings to Markdown with Docling.

Usage:
    python scripts/docling_convert.py --count-only
    python scripts/docling_convert.py --docs 3M_2018_10K --limit-pages 10   # timing trial
    python scripts/docling_convert.py                                       # all 84 filings

Table-like pages are chosen from the pypdfium2 text with the fixed rule in
finrag.table_pages (no question or label is read). Only those pages go to Docling, in
runs of consecutive pages (page_range). Per filing it writes
data/docling/pages/<doc_name>.jsonl (page, markdown, seconds) and <doc_name>.meta.json
(Docling version, pipeline options, device, rule, counts). A rerun converts only the pages
that have no record yet, so it resumes after an interruption. The seconds of a page are
the run time divided by the pages of its run. No database and no network, except Docling's
one-time model download. Docling is imported here only, and only when it is needed.
"""

import argparse
import importlib
import importlib.metadata
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.docling_pages import (  # noqa: E402
    PageMarkdown,
    parse_records,
    pending_pages,
    render_records,
)
from finrag.fileio import write_atomic  # noqa: E402
from finrag.pdf_text import extract_pages  # noqa: E402
from finrag.table_pages import RULE_DESCRIPTION, contiguous_ranges, table_page_numbers  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MAX_RUN_PAGES = 10


def pipeline_options(args: argparse.Namespace) -> dict[str, Any]:
    """Return the Docling settings of this run (recorded next to every filing)."""
    return {
        "do_ocr": False,
        "do_table_structure": True,
        "table_mode": args.table_mode,
        "device": args.device,
        "num_threads": args.threads,
        "max_run_pages": MAX_RUN_PAGES,
        "markdown": "export_to_markdown(page_no=page)",
    }


def make_converter(options: dict[str, Any]) -> Any:
    """Build the Docling converter for the options (imports Docling lazily)."""
    base = importlib.import_module("docling.datamodel.base_models")
    pipeline = importlib.import_module("docling.datamodel.pipeline_options")
    converter = importlib.import_module("docling.document_converter")
    pdf_options = pipeline.PdfPipelineOptions(
        do_ocr=options["do_ocr"],
        do_table_structure=options["do_table_structure"],
        accelerator_options=pipeline.AcceleratorOptions(
            device=options["device"], num_threads=options["num_threads"]
        ),
    )
    pdf_options.table_structure_options.mode = pipeline.TableFormerMode[
        options["table_mode"].upper()
    ]
    return converter.DocumentConverter(
        format_options={
            base.InputFormat.PDF: converter.PdfFormatOption(pipeline_options=pdf_options)
        }
    )


def convert_run(converter: Any, pdf: Path, first: int, last: int) -> list[PageMarkdown]:
    """Convert pages first..last (1-based, inclusive); return one record per page."""
    start = time.perf_counter()
    result = converter.convert(pdf, page_range=(first, last))
    document = result.document
    wanted = set(range(first, last + 1))
    if not set(document.pages) <= wanted:
        raise RuntimeError(f"{pdf.name}: Docling returned pages {sorted(document.pages)}")
    seconds = (time.perf_counter() - start) / len(wanted)
    return [
        PageMarkdown(page, document.export_to_markdown(page_no=page), seconds)
        for page in sorted(wanted)
    ]


def write_meta(path: Path, meta: dict[str, Any]) -> None:
    """Write the meta file atomically."""
    write_atomic(path, (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def check_meta(path: Path, options: dict[str, Any]) -> None:
    """Raise if existing output of a filing was made with other Docling settings."""
    if not path.is_file():
        return
    old = json.loads(path.read_text(encoding="utf-8"))
    if old.get("pipeline_options") != options or old.get("rule") != RULE_DESCRIPTION:
        raise RuntimeError(f"{path.name}: made with other settings; move the old output away")


def convert_filing(pdf: Path, out_dir: Path, args: argparse.Namespace, converter: Any) -> int:
    """Convert the pending table-like pages of one filing; return how many were converted."""
    options = pipeline_options(args)
    jsonl, meta_path = out_dir / f"{pdf.stem}.jsonl", out_dir / f"{pdf.stem}.meta.json"
    check_meta(meta_path, options)
    selected = table_page_numbers(extract_pages(pdf))
    target = selected[: args.limit_pages] if args.limit_pages else selected
    done = parse_records(jsonl.read_text(encoding="utf-8")) if jsonl.is_file() else {}
    todo = pending_pages(target, done)
    print(f"{pdf.stem}: {len(selected)} table-like pages, {len(done)} done, {len(todo)} to do")
    for first, last in contiguous_ranges(todo, MAX_RUN_PAGES):
        for record in convert_run(converter, pdf, first, last):
            done[record.page] = record
        write_atomic(jsonl, render_records(done.values()).encode("utf-8"))
        print(f"  pages {first}-{last}: {done[first].seconds:.1f} s per page", flush=True)
        meta = {
            "docling_version": importlib.metadata.version("docling"),
            "pipeline_options": options,
            "rule": RULE_DESCRIPTION,
            "table_like_pages": len(selected),
            "converted_pages": len(done),
            "complete": all(p in done for p in selected),
        }
        write_meta(meta_path, meta)
    return len(todo)


def count_pages(pdfs: list[Path]) -> int:
    """Print the table-like page count of every filing and return the total."""
    total = 0
    for pdf in pdfs:
        pages = extract_pages(pdf)
        found = len(table_page_numbers(pages))
        total += found
        print(f"{pdf.stem}: {found} of {len(pages)} pages")
    print(f"total: {total} table-like pages in {len(pdfs)} filings")
    return total


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pdf-dir", type=Path, default=ROOT / "data" / "financebench" / "pdfs")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "docling" / "pages")
    parser.add_argument("--docs", nargs="+", default=None, help="document names (default: all)")
    parser.add_argument("--limit-pages", type=int, default=None, help="convert at most N pages")
    parser.add_argument("--count-only", action="store_true", help="count table-like pages only")
    parser.add_argument("--device", choices=("cpu", "mps", "auto"), default="cpu")
    parser.add_argument("--table-mode", choices=("accurate", "fast"), default="accurate")
    parser.add_argument("--threads", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    """Convert (or count) the table-like pages of the selected filings."""
    args = parse_args()
    pdfs = sorted(args.pdf_dir.glob("*.pdf"))
    if args.docs:
        names = set(args.docs)
        pdfs = [p for p in pdfs if p.stem in names]
        if {p.stem for p in pdfs} != names:
            sys.exit(f"Unknown documents: {sorted(names - {p.stem for p in pdfs})}")
    if args.count_only:
        count_pages(pdfs)
        return 0
    converter = make_converter(pipeline_options(args))
    start = time.perf_counter()
    converted = sum(convert_filing(pdf, args.out_dir, args, converter) for pdf in pdfs)
    print(f"converted {converted} pages in {time.perf_counter() - start:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
