from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from doc_deskewing import (
    DocumentRectifier,
    build_output_filename,
    build_output_pdf_filename,
    decode_document_pages,
    encode_png,
)

SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def _safe_folder_name(filename: str) -> str:
    stem = build_output_filename(filename, suffix="")
    return stem or "document"


def process_directory(input_dir: Path, output_dir: Path) -> None:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    doc_paths = sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not doc_paths:
        print(f"No supported documents found in {input_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    rectifier = DocumentRectifier()
    run_summary: list[dict[str, object]] = []
    total_t0 = time.perf_counter()

    print(f"Found {len(doc_paths)} document(s) in {input_dir}", flush=True)

    for doc_path in doc_paths:
        doc_bytes = doc_path.read_bytes()
        doc_folder = output_dir / _safe_folder_name(doc_path.name)
        orig_dir = doc_folder / "original"
        deskewd_dir = doc_folder / "deskewd"
        orig_dir.mkdir(parents=True, exist_ok=True)
        deskewd_dir.mkdir(parents=True, exist_ok=True)

        # Save original document file and per-page PNG renders for side-by-side check.
        shutil.copy2(doc_path, orig_dir / doc_path.name)
        orig_pages = decode_document_pages(doc_bytes)
        for page_idx, orig_page in enumerate(orig_pages, start=1):
            (orig_dir / f"page_{page_idx}.png").write_bytes(encode_png(orig_page))

        t0 = time.perf_counter()
        if doc_path.suffix.lower() == ".pdf":
            compiled = rectifier.rectify_bulk(
                [(doc_path.name, doc_bytes)],
                compile_pdf=True,
            )[0]
            items = compiled.items
            out_pdf_name = build_output_pdf_filename(doc_path.name)
            (deskewd_dir / out_pdf_name).write_bytes(compiled.content_bytes)
        else:
            items = rectifier.rectify_bulk([(doc_path.name, doc_bytes)], compile_pdf=False)
            out_pdf_name = None

        elapsed = time.perf_counter() - t0
        pages_meta: list[dict[str, object]] = []
        for page_idx, item in enumerate(items, start=1):
            res = item.result
            (deskewd_dir / f"page_{page_idx}.png").write_bytes(
                encode_png(res.corrected_image)
            )
            pages_meta.append(
                {
                    "page": page_idx,
                    "skewed": res.skewed,
                    "rectified": res.rectified,
                    "original_angle": res.original_angle,
                    "applied_rotation": res.applied_rotation,
                    "angle_spread": res.angle_spread,
                    "rotated_angle": res.rotated_angle,
                }
            )

        doc_meta = {
            "document": doc_path.name,
            "folder": str(doc_folder),
            "page_count": len(items),
            "elapsed_seconds": round(elapsed, 3),
            "output_pdf": out_pdf_name,
            "pages": pages_meta,
        }
        (doc_folder / "results.json").write_text(json.dumps(doc_meta, indent=2))
        run_summary.append(doc_meta)

        skewed_cnt = sum(1 for p in pages_meta if p["skewed"])
        rectified_cnt = sum(1 for p in pages_meta if p["rectified"])
        print(
            f"  {doc_path.name} -> {doc_folder.name}/ "
            f"({len(items)}p, skewed={skewed_cnt}, rectified={rectified_cnt}, {elapsed:.2f}s)",
            flush=True,
        )

    total_elapsed = time.perf_counter() - total_t0
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "total_elapsed_seconds": round(total_elapsed, 3),
                "documents": run_summary,
            },
            indent=2,
        )
    )
    print(f"\nCompleted {len(doc_paths)} document(s) in {total_elapsed:.2f}s -> {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run DocumentRectifier on every document and save original/ and deskewd/ folders."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("test_docs"),
        help="Folder containing input PDF/image documents (default: test_docs).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("rectifier_outputs"),
        help="Output root folder (default: rectifier_outputs).",
    )
    args = parser.parse_args()
    process_directory(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
