from pathlib import Path

from doc_deskewing import (
    DeskewConfig,
    DocumentRectifier,
    RectificationConfig,
    deskew_images_bulk,
)

PDF_PATH = Path("test_docs/20261006163712_EC2026100616370690-08_26092911290698.pdf")
OUTPUT_DIR = Path("example_outputs")


def run_standard_deskew(pdf_path: Path, output_dir: Path) -> None:
    """Option A: Fast coarse-to-fine rigid deskewing."""
    config = DeskewConfig()
    compiled_documents = deskew_images_bulk(
        [(pdf_path.name, pdf_path.read_bytes())],
        compile_pdf=True,
        config=config,
    )
    compiled_pdf = compiled_documents[0]

    out_path = output_dir / "standard" / compiled_pdf.output_filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(compiled_pdf.content_bytes)

    print(f"[Standard] Saved {out_path} ({len(compiled_pdf.items)} pages)")
    for idx, item in enumerate(compiled_pdf.items, start=1):
        res = item.result
        print(
            f"  page {idx}: skewed={res.skewed} "
            f"orig={res.original_angle:+.2f}° applied={res.applied_rotation:+.2f}° "
            f"after={res.rotated_angle:+.2f}°"
        )


def run_document_rectifier(pdf_path: Path, output_dir: Path) -> None:
    """Option B: Adaptive rigid deskewing + perspective/curl rectification."""
    rectifier = DocumentRectifier(RectificationConfig())
    compiled_documents = rectifier.rectify_bulk(
        [(pdf_path.name, pdf_path.read_bytes())],
        compile_pdf=True,
    )
    compiled_pdf = compiled_documents[0]

    out_path = output_dir / "rectifier" / compiled_pdf.output_filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(compiled_pdf.content_bytes)

    print(f"[DocumentRectifier] Saved {out_path} ({len(compiled_pdf.items)} pages)")
    for idx, item in enumerate(compiled_pdf.items, start=1):
        res = item.result
        print(
            f"  page {idx}: skewed={res.skewed} rectified={res.rectified} "
            f"orig={res.original_angle:+.2f}° applied={res.applied_rotation:+.2f}° "
            f"spread={res.angle_spread:.2f}° after={res.rotated_angle:+.2f}°"
        )


if __name__ == "__main__":
    run_standard_deskew(PDF_PATH, OUTPUT_DIR)
    run_document_rectifier(PDF_PATH, OUTPUT_DIR)
