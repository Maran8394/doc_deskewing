import io
import json
import unittest
import zipfile

import cv2
import fitz
import numpy as np

from doc_deskewing import (
    DeskewConfig,
    ImageTooLargeError,
    InvalidDocumentError,
    InvalidImageError,
    build_bulk_zip,
    deskew_image,
    deskew_images_bulk,
    encode_png,
)
from doc_deskewing.service import deskew_image_bytes


def _make_text_page(
    width: int = 1200,
    height: int = 1600,
    bg: int = 250,
    fg: int = 20,
    *,
    lines: int = 24,
) -> np.ndarray:
    """Create a synthetic document page with realistic horizontal text-like rows."""
    img = np.full((height, width, 3), bg, dtype=np.uint8)
    y_positions = np.linspace(140, height - 140, lines, dtype=int)
    for idx, y in enumerate(y_positions):
        text = f"INVOICE LINE {idx + 1:02d}  DESCRIPTION ITEM CODE  123.45  MYR"
        cv2.putText(
            img,
            text,
            (90, int(y)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (fg, fg, fg),
            2,
            cv2.LINE_AA,
        )
    cv2.line(img, (80, 100), (width - 80, 100), (fg, fg, fg), 3)
    return img


def _tilt_page(img: np.ndarray, angle_deg: float, bg: int = 250) -> np.ndarray:
    """Rotate a synthetic page by -angle_deg so +angle_deg is the deskew angle."""
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -angle_deg, 1.0)
    return cv2.warpAffine(
        img,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(bg, bg, bg),
    )


def _make_pdf_bytes(images: list[np.ndarray]) -> bytes:
    pdf = fitz.open()
    try:
        for img in images:
            png = encode_png(img)
            h, w = img.shape[:2]
            page = pdf.new_page(width=float(w), height=float(h))
            page.insert_image(fitz.Rect(0, 0, float(w), float(h)), stream=png)
        return pdf.tobytes()
    finally:
        pdf.close()


class DeskewingTests(unittest.TestCase):
    def test_straight_document_is_left_untouched(self) -> None:
        img = _make_text_page()
        result = deskew_image_bytes(img)

        self.assertFalse(result.skewed)
        self.assertEqual(result.applied_rotation, 0.0)
        self.assertLess(abs(result.original_angle), 0.4)
        self.assertIs(result.corrected_image, img)
        self.assertIs(result.enhanced_image, img)

    def test_subdegree_and_one_degree_skews_are_corrected(self) -> None:
        base = _make_text_page()
        for true_skew in (0.8, -1.0, 1.3):
            tilted = _tilt_page(base, true_skew)
            result = deskew_image_bytes(tilted)
            self.assertTrue(result.skewed, f"Expected skew detection for {true_skew}°")
            self.assertAlmostEqual(result.applied_rotation, true_skew, delta=0.25)
            self.assertLessEqual(abs(result.rotated_angle), 0.3)
            self.assertEqual(result.corrected_image.shape, tilted.shape)

    def test_larger_skews_are_corrected_accurately(self) -> None:
        base = _make_text_page()
        for true_skew in (6.4, -11.2):
            tilted = _tilt_page(base, true_skew)
            result = deskew_image_bytes(tilted)
            self.assertTrue(result.skewed)
            self.assertAlmostEqual(result.applied_rotation, true_skew, delta=0.3)
            self.assertLessEqual(abs(result.rotated_angle), 0.3)

    def test_scanner_border_streaks_and_large_photo_do_not_fool_detector(self) -> None:
        base = _make_text_page()
        # Add a large dark photo/stamp block on the top-right.
        cv2.rectangle(base, (760, 180), (1080, 520), (35, 35, 35), -1)
        tilted = _tilt_page(base, 2.3)
        # Add dark vertical scanner edge strips on outer margins.
        tilted[:, :14] = 20
        tilted[:, -14:] = 20

        result = deskew_image_bytes(tilted)
        self.assertTrue(result.skewed)
        self.assertAlmostEqual(result.applied_rotation, 2.3, delta=0.3)
        # Rotated corners should stay background-bright, not smeared black.
        self.assertGreater(int(result.corrected_image[25, 25].mean()), 200)

    def test_blank_page_is_not_rotated(self) -> None:
        blank = np.full((1200, 900, 3), 255, dtype=np.uint8)
        result = deskew_image_bytes(blank)
        self.assertFalse(result.skewed)
        self.assertEqual(result.original_angle, 0.0)
        self.assertEqual(result.applied_rotation, 0.0)

    def test_inverted_dark_background_page_is_deskewed(self) -> None:
        dark_page = _make_text_page(bg=25, fg=235)
        tilted = _tilt_page(dark_page, 3.2, bg=25)
        result = deskew_image_bytes(tilted)
        self.assertTrue(result.skewed)
        self.assertAlmostEqual(result.applied_rotation, 3.2, delta=0.3)

    def test_config_enhance_and_crop_options(self) -> None:
        tilted = _tilt_page(_make_text_page(), 2.0)

        default_res = deskew_image_bytes(tilted)
        self.assertEqual(default_res.enhanced_image.ndim, 3)
        self.assertEqual(default_res.corrected_image.shape, tilted.shape)

        enhanced_res = deskew_image_bytes(
            tilted, config=DeskewConfig(enhance=True, crop=True)
        )
        self.assertEqual(enhanced_res.enhanced_image.ndim, 2)
        self.assertLessEqual(enhanced_res.corrected_image.shape[0], tilted.shape[0])
        self.assertLessEqual(enhanced_res.corrected_image.shape[1], tilted.shape[1])

    def test_bulk_compile_pdf_and_zip_outputs(self) -> None:
        p1 = _make_text_page()
        p2 = _tilt_page(_make_text_page(), 1.8)
        pdf_bytes = _make_pdf_bytes([p1, p2])

        compiled = deskew_images_bulk([("doc.pdf", pdf_bytes)], compile_pdf=True)
        self.assertEqual(len(compiled), 1)
        doc = compiled[0]
        self.assertEqual(doc.output_filename, "doc_deskewed.pdf")
        self.assertEqual(len(doc.items), 2)
        self.assertFalse(doc.items[0].result.skewed)
        self.assertTrue(doc.items[1].result.skewed)

        with fitz.open(stream=doc.content_bytes, filetype="pdf") as out_pdf:
            self.assertEqual(out_pdf.page_count, 2)

        zip_bytes = build_bulk_zip(doc.items)
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
            names = set(archive.namelist())
            self.assertIn("results.json", names)
            self.assertIn("doc_page_1_deskewed.png", names)
            self.assertIn("doc_page_2_deskewed.png", names)
            meta = json.loads(archive.read("results.json"))
            self.assertEqual(len(meta), 2)

    def test_validation_errors(self) -> None:
        with self.assertRaises(InvalidImageError):
            deskew_image(b"")
        with self.assertRaises(InvalidImageError):
            deskew_image(b"not-an-image")
        with self.assertRaises(ImageTooLargeError):
            deskew_image(b"x" * (20 * 1024 * 1024 + 1))

        two_page_pdf = _make_pdf_bytes([_make_text_page(400, 500), _make_text_page(400, 500)])
        with self.assertRaises(InvalidDocumentError):
            deskew_image(two_page_pdf)

        with self.assertRaises(InvalidDocumentError):
            deskew_images_bulk([("img.png", encode_png(_make_text_page(400, 500)))], compile_pdf=True)


if __name__ == "__main__":
    unittest.main()
