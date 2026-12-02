# doc-deskewing

Internal Python package for document deskewing and perspective/curl rectification.

## 1. Install

```bash
pip install "git+ssh://git@github.com/Maran8394/doc_deskewing.git@feat/coarse-to-fine-deskew"
```

Local install:

```bash
pip install -e .
```

---

## 2. Option A — Standard Whole-Document Deskewing (`DeskewConfig`)

Use this for fast rigid rotation on normal skewed images and PDFs.

### Step 1: Import and configure (optional)
```python
from pathlib import Path
from doc_deskewing import DeskewConfig, deskew_image, deskew_images_bulk, encode_png

config = DeskewConfig()  # defaults: skew_threshold=0.4, enhance=False, crop=False
```

### Step 2: Deskew a single image or 1-page PDF
```python
result = deskew_image(Path("invoice.pdf").read_bytes(), config=config)
Path("invoice_deskewed.png").write_bytes(encode_png(result.corrected_image))
```

### Step 3: Deskew a multi-page PDF (and compile back to PDF)
```python
compiled_docs = deskew_images_bulk(
    [("report.pdf", Path("report.pdf").read_bytes())],
    compile_pdf=True,
    config=config,
)
Path(compiled_docs[0].output_filename).write_bytes(compiled_docs[0].content_bytes)
```

---

## 3. Option B — Adaptive Perspective & Curl Rectification (`DocumentRectifier`)

Use `DocumentRectifier` when pages also have perspective tilt or curved tables/lines (e.g., top straight, bottom slanted). It runs rigid deskewing first, then applies smooth band-wise unwarping only when needed.

### Step 1: Initialize `DocumentRectifier`
```python
from pathlib import Path
from doc_deskewing import DocumentRectifier, RectificationConfig, encode_png

rectifier = DocumentRectifier(RectificationConfig())
```

### Step 2: Rectify a single image or 1-page PDF
```python
result = rectifier.rectify_image(Path("page.jpg").read_bytes())
Path("page_rectified.png").write_bytes(encode_png(result.corrected_image))
```

### Step 3: Rectify multi-page PDFs (and compile back to PDF)
```python
compiled_docs = rectifier.rectify_bulk(
    [("report.pdf", Path("report.pdf").read_bytes())],
    compile_pdf=True,
)
Path(compiled_docs[0].output_filename).write_bytes(compiled_docs[0].content_bytes)
```

---

## 4. Common Config Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `DeskewConfig.skew_threshold` | `0.4` | Minimum angle (degrees) required before rotating. |
| `DeskewConfig.enhance` | `False` | `True` applies adaptive binarization to `enhanced_image`; `False` keeps clean color/grayscale. |
| `DeskewConfig.crop` | `False` | `True` crops white borders after rotation; `False` preserves page size. |
| `DeskewConfig.pdf_jpeg_quality` | `88` | JPEG quality inside compiled PDFs (`None` embeds lossless PNG). |
| `RectificationConfig.non_uniform_threshold` | `0.45` | Band-angle spread (degrees) that triggers non-rigid unwarping. |

---

## 5. Run Verification Script on `test_docs/`

Creates one folder per document with `original/` and `deskewd/` subfolders:

```bash
python run_rectifier_test.py --input-dir test_docs --output-dir rectifier_outputs
```
