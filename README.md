# doc-deskewing

Internal Python package for document deskewing and geometric rectification.

## Install

```bash
pip install "git+ssh://git@github.com/Maran8394/doc_deskewing.git@feat/coarse-to-fine-deskew"
```

For local development:

```bash
pip install -e .
```

## Available Classes & Usage

The package provides two approaches depending on your document type:

1. **`DeskewConfig` + `deskew_image` / `deskew_images_bulk`** — Fast coarse-to-fine rigid rotation for standard skewed scans and PDFs.
2. **`DocumentRectifier` + `RectificationConfig`** — Two-stage adaptive rectifier that runs rigid rotation first and applies smooth band-wise unwarping (`cv2.remap`) when skew varies top-to-bottom (camera perspective or paper curl).

### 1. Standard Rigid Deskewing (`DeskewConfig`)

Single image or single-page PDF:

```python
from pathlib import Path

from doc_deskewing import DeskewConfig, deskew_image, encode_png

doc_bytes = Path("invoice.pdf").read_bytes()
result = deskew_image(doc_bytes, config=DeskewConfig())
Path("invoice_deskewed.png").write_bytes(encode_png(result.corrected_image))
```

Bulk images or multi-page PDFs (compiled back to PDF):

```python
from pathlib import Path

from doc_deskewing import deskew_images_bulk

compiled_docs = deskew_images_bulk(
    [("report.pdf", Path("report.pdf").read_bytes())],
    compile_pdf=True,
)
Path(compiled_docs[0].output_filename).write_bytes(compiled_docs[0].content_bytes)
```

### 2. Adaptive Perspective & Curl Rectification (`DocumentRectifier`)

Use `DocumentRectifier` when documents may have perspective tilt or curved lines across the page:

```python
from pathlib import Path

from doc_deskewing import DocumentRectifier, RectificationConfig, encode_png

rectifier = DocumentRectifier(RectificationConfig())

# Single image or single-page PDF
result = rectifier.rectify_image(Path("page.jpg").read_bytes())
Path("page_rectified.png").write_bytes(encode_png(result.corrected_image))

# Multi-page PDFs compiled back to PDF
compiled_docs = rectifier.rectify_bulk(
    [("report.pdf", Path("report.pdf").read_bytes())],
    compile_pdf=True,
)
Path(compiled_docs[0].output_filename).write_bytes(compiled_docs[0].content_bytes)
```

## Result Fields

`deskew_image` returns `DeskewResult`, and `DocumentRectifier` returns `RectificationResult` (which extends `DeskewResult`):

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `original_angle` | `float` | Detected global skew angle of the input page (degrees). |
| `applied_rotation` | `float` | Rigid rotation actually applied (`0.0` if below threshold). |
| `rotated_angle` | `float` | Residual skew angle measured after correction. |
| `skewed` | `bool` | `True` if rigid rotation or rectification was applied. |
| `corrected_image` | `ndarray` | Clean deskewed/rectified image preserving original color/grayscale. |
| `enhanced_image` | `ndarray` | Binarized image if `enhance=True`, otherwise same as `corrected_image`. |
| `rectified` | `bool` | *(RectificationResult only)* `True` if non-rigid band unwarping ran. |
| `angle_spread` | `float` | *(RectificationResult only)* Max minus min band angle across the page. |
| `band_angles` | `list[tuple[float, float]]` | *(RectificationResult only)* `(normalized_y, angle)` pairs per band. |

## Verification Script

Run `DocumentRectifier` against every document in `test_docs/` and save side-by-side `original/` and `deskewd/` folders per document:

```bash
python run_rectifier_test.py --input-dir test_docs --output-dir rectifier_outputs
```
