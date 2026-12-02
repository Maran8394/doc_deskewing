from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

from .service import (
    BulkDeskewItem,
    CompiledDocument,
    DeskewConfig,
    DeskewResult,
    InvalidDocumentError,
    _estimate_background_color,
    _prepare_detection_mask,
    _search_mask_coarse_to_fine,
    build_output_filename,
    build_output_filename_for_page,
    build_output_pdf_filename,
    build_pdf_document,
    decode_document,
    decode_document_pages,
    deskew_image_bytes,
    enhance_text,
    get_pdf_page_count,
    is_pdf_bytes,
)

logger = logging.getLogger("doc_deskewing")


@dataclass(frozen=True, slots=True)
class RectificationConfig:
    """Configuration for adaptive rigid + non-rigid document rectification."""

    deskew: DeskewConfig = field(default_factory=DeskewConfig)
    num_bands: int = 7
    band_search_limit: float = 6.0
    band_min_improvement_ratio: float = 1.06
    band_min_foreground_ratio: float = 0.004
    band_min_foreground_pixels: int = 200
    non_uniform_threshold: float = 0.45
    max_band_step_delta: float = 2.0


@dataclass(slots=True)
class RectificationResult(DeskewResult):
    """Deskewing result extended with non-rigid band rectification metadata."""

    rectified: bool = False
    angle_spread: float = 0.0
    band_angles: list[tuple[float, float]] = field(default_factory=list)


def _median_smooth_angles(
    angles: list[float], max_step_delta: float
) -> list[float]:
    """Suppress isolated outlier bands while preserving smooth monotonic trends."""
    if len(angles) < 3:
        return list(angles)

    smoothed: list[float] = []
    for idx, angle in enumerate(angles):
        if idx == 0:
            neighbor = angles[1]
            smoothed.append(
                neighbor if abs(angle - neighbor) > max_step_delta else angle
            )
        elif idx == len(angles) - 1:
            neighbor = angles[-2]
            smoothed.append(
                neighbor if abs(angle - neighbor) > max_step_delta else angle
            )
        else:
            med = float(np.median([angles[idx - 1], angle, angles[idx + 1]]))
            smoothed.append(med if abs(angle - med) > max_step_delta else angle)
    return smoothed


class DocumentRectifier:
    """Adaptive two-tier rectifier for rigid skew and non-uniform perspective/curl.

    Stage 1 applies fast coarse-to-fine rigid rotation.
    Stage 2 measures horizontal projection alignment across vertical bands; if
    angles diverge beyond ``non_uniform_threshold`` (perspective keystone or
    paper curl), it applies a smooth bijective ``cv2.remap`` field so top,
    middle, and bottom table/text rows align simultaneously.
    """

    def __init__(self, config: RectificationConfig | None = None) -> None:
        self.config = config or RectificationConfig()

    def _measure_band_angles(
        self, image: np.ndarray
    ) -> list[tuple[float, float]]:
        """Estimate residual horizontal skew angles in overlapping vertical bands."""
        deskew_cfg = self.config.deskew
        mask = _prepare_detection_mask(
            image,
            max_dimension=deskew_cfg.max_detection_dimension,
            margin_trim_ratio=deskew_cfg.margin_trim_ratio,
        )
        if int(np.count_nonzero(mask)) < deskew_cfg.min_foreground_pixels:
            return []

        mh, _ = mask.shape
        band_h = max(80, mh // 4)
        if mh <= band_h:
            return []

        centers = np.linspace(
            band_h / 2.0, mh - band_h / 2.0, max(3, self.config.num_bands)
        )
        bands: list[tuple[float, float]] = []

        for y_center in centers:
            y0 = int(round(max(0.0, y_center - band_h / 2.0)))
            y1 = int(round(min(float(mh), y_center + band_h / 2.0)))
            band = mask[y0:y1, :]
            fg = int(np.count_nonzero(band))
            min_fg = max(
                self.config.band_min_foreground_pixels,
                int(round(band.size * self.config.band_min_foreground_ratio)),
            )
            if fg < min_fg:
                continue

            angle, zero_score, best_score = _search_mask_coarse_to_fine(
                band,
                search_limit=self.config.band_search_limit,
                coarse_step=deskew_cfg.coarse_step,
                fine_step=deskew_cfg.fine_step,
                min_foreground_pixels=min_fg,
            )
            if zero_score <= 0.0:
                continue
            if best_score < zero_score * self.config.band_min_improvement_ratio:
                angle = 0.0
            bands.append((round(float(y_center) / float(mh), 4), angle))

        if len(bands) < 2:
            return bands

        raw_angles = [a for _, a in bands]
        cleaned_angles = _median_smooth_angles(
            raw_angles, self.config.max_band_step_delta
        )
        return [(y, a) for (y, _), a in zip(bands, cleaned_angles)]

    def _apply_band_remap(
        self,
        image: np.ndarray,
        bands: list[tuple[float, float]],
    ) -> np.ndarray:
        """Apply a smooth, bijective vertical-shear remap derived from band angles."""
        height, width = image.shape[:2]
        y_positions = [y for y, _ in bands]
        angles = [a for _, a in bands]

        y_norm = np.linspace(0.0, 1.0, height, dtype=np.float32)
        delta_deg = np.interp(y_norm, y_positions, angles).astype(np.float32)

        kernel_h = max(31, (height // 24) | 1)
        delta_deg = cv2.GaussianBlur(
            delta_deg.reshape(-1, 1), (1, kernel_h), 0
        ).ravel()
        tan_delta = np.tan(np.deg2rad(delta_deg)).astype(np.float32)

        xs = np.arange(width, dtype=np.float32) - (width / 2.0)
        ys = np.arange(height, dtype=np.float32)
        map_x = np.broadcast_to(xs[None, :] + (width / 2.0), (height, width)).copy()
        map_y = ys[:, None] + tan_delta[:, None] * xs[None, :]

        border_value = _estimate_background_color(image)
        return cv2.remap(
            image,
            map_x,
            map_y,
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_value,
        )

    def rectify_array(self, image: np.ndarray) -> RectificationResult:
        """Rectify an already-decoded RGB/grayscale page image."""
        base_cfg = DeskewConfig(
            skew_threshold=self.config.deskew.skew_threshold,
            search_limit=self.config.deskew.search_limit,
            coarse_step=self.config.deskew.coarse_step,
            fine_step=self.config.deskew.fine_step,
            min_score_improvement_ratio=self.config.deskew.min_score_improvement_ratio,
            min_foreground_pixels=self.config.deskew.min_foreground_pixels,
            margin_trim_ratio=self.config.deskew.margin_trim_ratio,
            max_detection_dimension=self.config.deskew.max_detection_dimension,
            enhance=False,
            crop=self.config.deskew.crop,
            pdf_jpeg_quality=self.config.deskew.pdf_jpeg_quality,
        )
        rigid = deskew_image_bytes(image, config=base_cfg)
        bands = self._measure_band_angles(rigid.corrected_image)

        spread = (
            max(a for _, a in bands) - min(a for _, a in bands)
            if len(bands) >= 2
            else 0.0
        )

        rectified = False
        corrected = rigid.corrected_image
        rotated_angle = rigid.rotated_angle

        if spread > self.config.non_uniform_threshold:
            corrected = self._apply_band_remap(rigid.corrected_image, bands)
            rectified = True

            post_cfg = DeskewConfig(
                skew_threshold=base_cfg.skew_threshold,
                search_limit=min(base_cfg.search_limit, 3.0),
                coarse_step=base_cfg.coarse_step,
                fine_step=base_cfg.fine_step,
                min_score_improvement_ratio=base_cfg.min_score_improvement_ratio,
                min_foreground_pixels=base_cfg.min_foreground_pixels,
                margin_trim_ratio=base_cfg.margin_trim_ratio,
                max_detection_dimension=base_cfg.max_detection_dimension,
                enhance=False,
                crop=False,
                pdf_jpeg_quality=base_cfg.pdf_jpeg_quality,
            )
            post = deskew_image_bytes(corrected, config=post_cfg)
            rotated_angle = post.original_angle if post.skewed else 0.0

        enhanced = (
            enhance_text(corrected) if self.config.deskew.enhance else corrected
        )
        skewed = rigid.skewed or rectified

        logger.info(
            "Rectification result: skewed=%s rectified=%s orig=%.4f applied=%.4f spread=%.4f rotated=%.4f",
            skewed,
            rectified,
            rigid.original_angle,
            rigid.applied_rotation,
            spread,
            rotated_angle,
        )

        return RectificationResult(
            original_angle=rigid.original_angle,
            rotated_angle=rotated_angle,
            applied_rotation=rigid.applied_rotation,
            skewed=skewed,
            corrected_image=corrected,
            enhanced_image=enhanced,
            rectified=rectified,
            angle_spread=round(spread, 4),
            band_angles=bands,
        )

    def rectify_image(self, document_bytes: bytes) -> RectificationResult:
        """Rectify an image file or single-page PDF from raw bytes."""
        if is_pdf_bytes(document_bytes) and get_pdf_page_count(document_bytes) != 1:
            raise InvalidDocumentError(
                "rectify_image accepts image files or single-page PDFs only."
            )
        image = decode_document(document_bytes)
        return self.rectify_array(image)

    def rectify_bulk(
        self,
        files: list[tuple[str, bytes]],
        compile_pdf: bool = False,
    ) -> list[BulkDeskewItem] | list[CompiledDocument]:
        """Rectify multiple images or multi-page PDFs in bulk."""
        deskew_cfg = self.config.deskew

        if compile_pdf:
            compiled_documents: list[CompiledDocument] = []
            for original_filename, document_bytes in files:
                if not is_pdf_bytes(document_bytes):
                    raise InvalidDocumentError(
                        "compile_pdf=True is supported for PDF inputs only."
                    )

                pages = decode_document_pages(document_bytes)
                items: list[BulkDeskewItem] = []
                for page_index, page_image in enumerate(pages, start=1):
                    result = self.rectify_array(page_image)
                    items.append(
                        BulkDeskewItem(
                            original_filename=original_filename,
                            output_filename=build_output_filename_for_page(
                                original_filename, page_index
                            ),
                            result=result,
                        )
                    )

                compiled_documents.append(
                    CompiledDocument(
                        original_filename=original_filename,
                        output_filename=build_output_pdf_filename(original_filename),
                        content_bytes=build_pdf_document(
                            items,
                            jpeg_quality=deskew_cfg.pdf_jpeg_quality,
                            use_enhanced=deskew_cfg.enhance,
                        ),
                        media_type="application/pdf",
                        items=items,
                    )
                )
            return compiled_documents

        results: list[BulkDeskewItem] = []
        for original_filename, document_bytes in files:
            pages = decode_document_pages(document_bytes)
            is_multi_page_pdf = is_pdf_bytes(document_bytes) and len(pages) > 1
            for page_index, page_image in enumerate(pages, start=1):
                result = self.rectify_array(page_image)
                output_filename = (
                    build_output_filename_for_page(original_filename, page_index)
                    if is_multi_page_pdf
                    else build_output_filename(original_filename)
                )
                results.append(
                    BulkDeskewItem(
                        original_filename=original_filename,
                        output_filename=output_filename,
                        result=result,
                    )
                )
        return results
