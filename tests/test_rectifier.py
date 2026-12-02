import unittest

import cv2
import fitz
import numpy as np

from doc_deskewing import (
    DeskewConfig,
    DocumentRectifier,
    InvalidDocumentError,
    RectificationConfig,
    encode_png,
)
from test_deskewing import _make_pdf_bytes, _make_text_page, _tilt_page


def _warp_perspective_pitch(
    img: np.ndarray,
    top_deg: float,
    bot_deg: float,
    bg: int = 250,
) -> np.ndarray:
    """Apply a smooth top-to-bottom non-uniform slope warp to simulate perspective/curl."""
    h, w = img.shape[:2]
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)
    angles = -(top_deg + (bot_deg - top_deg) * y_norm)
    tan_a = np.tan(np.deg2rad(angles)).astype(np.float32)

    xs = np.arange(w, dtype=np.float32) - (w / 2.0)
    ys = np.arange(h, dtype=np.float32)
    map_x = np.broadcast_to(xs[None, :] + (w / 2.0), (h, w)).copy()
    map_y = ys[:, None] + tan_a[:, None] * xs[None, :]
    return cv2.remap(
        img,
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(bg, bg, bg),
    )


class DocumentRectifierTests(unittest.TestCase):
    def test_uniform_skew_uses_rigid_path_only(self) -> None:
        tilted = _tilt_page(_make_text_page(), 1.8)
        rectifier = DocumentRectifier()
        result = rectifier.rectify_array(tilted)

        self.assertTrue(result.skewed)
        self.assertFalse(result.rectified)
        self.assertAlmostEqual(result.applied_rotation, 1.8, delta=0.25)
        self.assertLessEqual(result.angle_spread, 0.45)

    def test_non_uniform_perspective_warp_is_rectified(self) -> None:
        base = _make_text_page(width=1400, height=1800, lines=28)
        warped = _warp_perspective_pitch(base, top_deg=-0.5, bot_deg=-2.4)

        rectifier = DocumentRectifier()
        result = rectifier.rectify_array(warped)

        self.assertTrue(result.skewed)
        self.assertTrue(result.rectified)
        self.assertGreater(result.angle_spread, 0.45)
        self.assertEqual(result.corrected_image.shape, warped.shape)

        # Verify residual band spread after rectification is near zero.
        post_bands = rectifier._measure_band_angles(result.corrected_image)
        self.assertTrue(len(post_bands) >= 3)
        post_spread = max(a for _, a in post_bands) - min(a for _, a in post_bands)
        self.assertLessEqual(post_spread, 0.35)
        for _, angle in post_bands:
            self.assertLessEqual(abs(angle), 0.25)

    def test_zero_mean_opposing_warp_is_still_caught(self) -> None:
        base = _make_text_page(width=1400, height=1800, lines=28)
        warped = _warp_perspective_pitch(base, top_deg=+1.1, bot_deg=-1.1)

        rectifier = DocumentRectifier()
        result = rectifier.rectify_array(warped)

        self.assertTrue(result.skewed)
        self.assertTrue(result.rectified)
        post_bands = rectifier._measure_band_angles(result.corrected_image)
        for _, angle in post_bands:
            self.assertLessEqual(abs(angle), 0.25)

    def test_blank_page_is_untouched(self) -> None:
        blank = np.full((1200, 900, 3), 255, dtype=np.uint8)
        result = DocumentRectifier().rectify_array(blank)
        self.assertFalse(result.skewed)
        self.assertFalse(result.rectified)
        self.assertEqual(result.band_angles, [])

    def test_rectify_bulk_compile_pdf_and_enhance_option(self) -> None:
        p1 = _warp_perspective_pitch(_make_text_page(), top_deg=-0.4, bot_deg=-2.0)
        p2 = _make_text_page()
        pdf_bytes = _make_pdf_bytes([p1, p2])

        rectifier = DocumentRectifier(
            RectificationConfig(deskew=DeskewConfig(enhance=True))
        )
        compiled = rectifier.rectify_bulk([("warped.pdf", pdf_bytes)], compile_pdf=True)
        self.assertEqual(len(compiled), 1)
        doc = compiled[0]
        self.assertTrue(doc.items[0].result.rectified)
        self.assertFalse(doc.items[1].result.rectified)
        self.assertEqual(doc.items[0].result.enhanced_image.ndim, 2)

        with fitz.open(stream=doc.content_bytes, filetype="pdf") as out_pdf:
            self.assertEqual(out_pdf.page_count, 2)

        with self.assertRaises(InvalidDocumentError):
            rectifier.rectify_image(pdf_bytes)

        single = rectifier.rectify_image(encode_png(p1))
        self.assertTrue(single.rectified)


if __name__ == "__main__":
    unittest.main()
