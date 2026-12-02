from __future__ import annotations

import io
import json
import logging
import re
import zipfile
from dataclasses import dataclass
from typing import Final

import cv2
import fitz
import numpy as np
from skimage.color import rgb2gray
from skimage.feature import canny
from skimage.filters import threshold_otsu
from skimage.transform import hough_line, hough_line_peaks

MAX_IMAGE_BYTES: Final[int] = 20 * 1024 * 1024
DEFAULT_SKEW_THRESHOLD: Final[float] = 0.4
FAST_DETECTION_MAX_DIMENSION: Final[int] = 1200
FAST_SAFE_SKEW_LIMIT: Final[float] = 15.0
FAST_SEARCH_STEP: Final[float] = 0.5
FINE_SEARCH_STEP: Final[float] = 0.1
FAST_MIN_SCORE_IMPROVEMENT_RATIO: Final[float] = 1.03
MIN_FOREGROUND_PIXELS: Final[int] = 150
DETECTION_MARGIN_TRIM_RATIO: Final[float] = 0.03
DEFAULT_PDF_JPEG_QUALITY: Final[int] = 88
RESIDUAL_SEARCH_WINDOW: Final[float] = 2.0
PDF_RENDER_DPI: Final[int] = 200
logger = logging.getLogger("doc_deskewing")


class ImageProcessingError(Exception):
    """Base error for image processing failures."""


class InvalidImageError(ImageProcessingError):
    """Raised when the input image cannot be decoded or is malformed."""


class ImageTooLargeError(ImageProcessingError):
    """Raised when the uploaded image exceeds the accepted size."""


class ImageEncodingError(ImageProcessingError):
    """Raised when the processed image cannot be encoded for response."""


class InvalidDocumentError(ImageProcessingError):
    """Raised when the input document type is unsupported or malformed."""


@dataclass(frozen=True, slots=True)
class DeskewConfig:
    """Configuration options for skew detection, rotation, and output formatting."""

    skew_threshold: float = DEFAULT_SKEW_THRESHOLD
    search_limit: float = FAST_SAFE_SKEW_LIMIT
    coarse_step: float = FAST_SEARCH_STEP
    fine_step: float = FINE_SEARCH_STEP
    min_score_improvement_ratio: float = FAST_MIN_SCORE_IMPROVEMENT_RATIO
    min_foreground_pixels: int = MIN_FOREGROUND_PIXELS
    margin_trim_ratio: float = DETECTION_MARGIN_TRIM_RATIO
    max_detection_dimension: int = FAST_DETECTION_MAX_DIMENSION
    enhance: bool = False
    crop: bool = False
    pdf_jpeg_quality: int | None = DEFAULT_PDF_JPEG_QUALITY


@dataclass(slots=True)
class DeskewResult:
    original_angle: float
    rotated_angle: float
    applied_rotation: float
    skewed: bool
    corrected_image: np.ndarray
    enhanced_image: np.ndarray


@dataclass(slots=True)
class BulkDeskewItem:
    original_filename: str
    output_filename: str
    result: DeskewResult


@dataclass(slots=True)
class CompiledDocument:
    original_filename: str
    output_filename: str
    content_bytes: bytes
    media_type: str
    items: list[BulkDeskewItem]


def validate_image_size(image_bytes: bytes, max_bytes: int = MAX_IMAGE_BYTES) -> None:
    if not image_bytes:
        raise InvalidImageError("Uploaded file is empty.")
    if len(image_bytes) > max_bytes:
        raise ImageTooLargeError(
            f"Uploaded file exceeds the {max_bytes // (1024 * 1024)}MB limit."
        )


def is_pdf_bytes(document_bytes: bytes) -> bool:
    return document_bytes[:5] == b"%PDF-"


def decode_pdf_page(
    pdf_bytes: bytes, page_index: int = 0, dpi: int = PDF_RENDER_DPI
) -> np.ndarray:
    try:
        pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise InvalidDocumentError("Failed to open PDF document.") from exc

    with pdf:
        if pdf.page_count == 0:
            raise InvalidDocumentError("PDF document has no pages.")
        if page_index < 0 or page_index >= pdf.page_count:
            raise InvalidDocumentError(f"PDF page index {page_index} is out of range.")

        page = pdf.load_page(page_index)
        scale = dpi / 72.0
        matrix = fitz.Matrix(scale, scale)
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)

    buffer = np.frombuffer(pixmap.samples, dtype=np.uint8)
    image = buffer.reshape(pixmap.height, pixmap.width, pixmap.n)
    if pixmap.n == 4:
        image = image[:, :, :3]
    return image.copy()


def get_pdf_page_count(pdf_bytes: bytes) -> int:
    try:
        pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise InvalidDocumentError("Failed to open PDF document.") from exc

    with pdf:
        if pdf.page_count == 0:
            raise InvalidDocumentError("PDF document has no pages.")
        return pdf.page_count


def decode_pdf_pages(pdf_bytes: bytes, dpi: int = PDF_RENDER_DPI) -> list[np.ndarray]:
    try:
        pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise InvalidDocumentError("Failed to open PDF document.") from exc

    pages: list[np.ndarray] = []
    with pdf:
        if pdf.page_count == 0:
            raise InvalidDocumentError("PDF document has no pages.")

        scale = dpi / 72.0
        matrix = fitz.Matrix(scale, scale)

        for page_index in range(pdf.page_count):
            page = pdf.load_page(page_index)
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            buffer = np.frombuffer(pixmap.samples, dtype=np.uint8)
            image = buffer.reshape(pixmap.height, pixmap.width, pixmap.n)
            if pixmap.n == 4:
                image = image[:, :, :3]
            pages.append(image.copy())

    return pages


def decode_image(image_bytes: bytes) -> np.ndarray:
    validate_image_size(image_bytes)

    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

    if image is None or image.size == 0:
        raise InvalidImageError("Failed to decode uploaded image.")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def decode_document(document_bytes: bytes) -> np.ndarray:
    validate_image_size(document_bytes)
    if is_pdf_bytes(document_bytes):
        return decode_pdf_page(document_bytes, page_index=0)
    return decode_image(document_bytes)


def decode_document_pages(document_bytes: bytes) -> list[np.ndarray]:
    validate_image_size(document_bytes)
    if is_pdf_bytes(document_bytes):
        return decode_pdf_pages(document_bytes)
    return [decode_image(document_bytes)]


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an RGB, RGBA, or 2D grayscale image to uint8 grayscale."""
    if image.ndim == 2:
        return image
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise InvalidImageError("Expected an RGB, RGBA, or grayscale image.")
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def crop_to_content(image: np.ndarray) -> np.ndarray:
    gray = _to_grayscale(image)
    _, thresh = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)
    coords = cv2.findNonZero(thresh)

    if coords is None:
        return image

    x, y, w, h = cv2.boundingRect(coords)
    return image[y : y + h, x : x + w]


def enhance_text(image: np.ndarray) -> np.ndarray:
    gray = _to_grayscale(image)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast = clahe.apply(gray)

    return cv2.adaptiveThreshold(
        contrast,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        10,
    )


def binarize_image(rgb_image: np.ndarray) -> np.ndarray:
    if rgb_image.ndim != 3 or rgb_image.shape[2] not in (3, 4):
        raise InvalidImageError("Expected an RGB or RGBA image.")

    if rgb_image.shape[2] == 4:
        rgb_image = rgb_image[:, :, :3]

    grayscale = rgb2gray(rgb_image)
    threshold = threshold_otsu(grayscale)
    return grayscale < threshold


def find_edges(binary_image: np.ndarray) -> np.ndarray:
    return canny(binary_image)


def find_tilt_angle(image_edges: np.ndarray) -> float:
    hspace, theta, distances = hough_line(image_edges)

    if hspace.size == 0 or np.max(hspace) <= 0:
        return 0.0

    _, angles, _ = hough_line_peaks(
        hspace,
        theta,
        distances,
        threshold=0.3 * np.max(hspace),
        num_peaks=20,
    )

    if len(angles) == 0:
        return 0.0

    angle = float(np.median(np.rad2deg(angles)))
    return angle + 90 if angle < 0 else angle - 90


def is_skewed(angle: float, threshold: float = DEFAULT_SKEW_THRESHOLD) -> bool:
    return abs(angle) >= threshold


def _estimate_background_color(image: np.ndarray) -> tuple[int, ...] | int:
    """Estimate background fill value from the outer edges of the page."""
    height, width = image.shape[:2]
    strip = max(2, min(height, width) // 100)

    border_samples = [
        image[:strip, :].reshape(-1, *image.shape[2:]),
        image[-strip:, :].reshape(-1, *image.shape[2:]),
        image[:, :strip].reshape(-1, *image.shape[2:]),
        image[:, -strip:].reshape(-1, *image.shape[2:]),
    ]
    border_pixels = np.concatenate(border_samples, axis=0)

    if image.ndim == 2:
        median_val = float(np.median(border_pixels))
        fill = (
            float(np.percentile(border_pixels, 75))
            if median_val >= 128.0
            else median_val
        )
        return int(round(np.clip(fill, 0, 255)))

    median_rgb = np.median(border_pixels, axis=0)
    if float(np.mean(median_rgb)) >= 128.0:
        fill_rgb = np.percentile(border_pixels, 75, axis=0)
    else:
        fill_rgb = median_rgb
    return tuple(int(round(np.clip(c, 0, 255))) for c in fill_rgb[:3])


def rotate_image(
    rgb_image: np.ndarray,
    angle: float,
    *,
    crop: bool = False,
) -> np.ndarray:
    """Rotate image around its center using background-matched border fill."""
    height, width = rgb_image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    border_value = _estimate_background_color(rgb_image)

    rotated = cv2.warpAffine(
        rgb_image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )

    return crop_to_content(rotated) if crop else rotated


def resize_for_fast_detection(
    rgb_image: np.ndarray, max_dimension: int = FAST_DETECTION_MAX_DIMENSION
) -> np.ndarray:
    height, width = rgb_image.shape[:2]
    longest_side = max(height, width)

    if longest_side <= max_dimension:
        return rgb_image

    scale = max_dimension / float(longest_side)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    return cv2.resize(
        rgb_image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )


def normalize_angle_to_small_skew(
    angle: float, safe_limit: float = FAST_SAFE_SKEW_LIMIT
) -> float:
    candidates = (
        angle,
        angle - 90.0,
        angle + 90.0,
        angle - 180.0,
        angle + 180.0,
    )
    normalized = min(candidates, key=lambda candidate: abs(candidate))

    if abs(normalized) > safe_limit:
        return 0.0

    return normalized


def rotate_preview_image(rgb_image: np.ndarray, angle: float) -> np.ndarray:
    height, width = rgb_image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    return cv2.warpAffine(
        rgb_image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _filter_non_text_components(mask: np.ndarray) -> np.ndarray:
    """Suppress oversized non-text blocks and long vertical border streaks."""
    height, width = mask.shape
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask

    comp_w = stats[:, cv2.CC_STAT_WIDTH]
    comp_h = stats[:, cv2.CC_STAT_HEIGHT]

    # Remove huge blocks (photos, solid shadows) and tall thin vertical border lines
    # while preserving text characters and horizontal table rules.
    is_large_block = (comp_h > height * 0.15) & (comp_w > width * 0.15)
    is_vertical_streak = (comp_h > height * 0.25) & (comp_w < max(6, int(width * 0.02)))

    keep = np.ones(num_labels, dtype=np.uint8)
    keep[0] = 0
    keep[is_large_block | is_vertical_streak] = 0
    return (keep[labels] * 255).astype(np.uint8)


def _prepare_detection_mask(
    image: np.ndarray,
    max_dimension: int = FAST_DETECTION_MAX_DIMENSION,
    margin_trim_ratio: float = DETECTION_MARGIN_TRIM_RATIO,
) -> np.ndarray:
    """Build a single-channel foreground mask once for fast, border-safe projection scoring."""
    resized = resize_for_fast_detection(image, max_dimension=max_dimension)
    gray = _to_grayscale(resized)

    height, width = gray.shape
    if margin_trim_ratio > 0 and height > 40 and width > 40:
        dy = min(height // 4, max(1, int(round(height * margin_trim_ratio))))
        dx = min(width // 4, max(1, int(round(width * margin_trim_ratio))))
        gray = gray[dy : height - dy, dx : width - dx]

    # Adaptive thresholding handles uneven scanner illumination and faint text.
    mask = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        25,
        10,
    )

    fg_ratio = float(np.count_nonzero(mask)) / float(mask.size)
    if fg_ratio > 0.50:
        # Handle dark-background / inverted scans gracefully.
        mask = cv2.adaptiveThreshold(
            255 - gray,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY_INV,
            25,
            10,
        )
    elif fg_ratio < 0.001 and float(np.ptp(gray)) > 10.0:
        _, otsu_mask = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        )
        otsu_ratio = float(np.count_nonzero(otsu_mask)) / float(otsu_mask.size)
        if 0.001 <= otsu_ratio <= 0.45:
            mask = otsu_mask

    cleaned = _filter_non_text_components(mask)
    # Mild blur eliminates 0-degree vs non-zero sub-pixel interpolation bias.
    return cv2.GaussianBlur(cleaned, (3, 3), 0.7)


def _projection_sharpness_score(mask: np.ndarray) -> float:
    """Score horizontal line alignment via row-to-row projection gradient energy."""
    row_projection = mask.sum(axis=1, dtype=np.float64)
    diff = np.diff(row_projection)
    if diff.size == 0:
        return 0.0
    return float(np.mean(diff * diff))


def _score_mask_at_angle(mask: np.ndarray, angle: float) -> float:
    if angle == 0.0:
        return _projection_sharpness_score(mask)
    rotated = rotate_preview_image(mask, angle)
    return _projection_sharpness_score(rotated)


def _select_coarse_peaks(
    samples: list[tuple[float, float]], min_separation: float
) -> list[float]:
    """Pick up to two well-separated coarse peaks to guard against narrow true maxima."""
    ranked = sorted(samples, key=lambda item: item[1], reverse=True)
    peaks: list[float] = []
    for angle, _ in ranked:
        if all(abs(angle - existing) >= min_separation for existing in peaks):
            peaks.append(angle)
            if len(peaks) == 2:
                break
    return peaks


def _search_mask_coarse_to_fine(
    mask: np.ndarray,
    *,
    search_limit: float = FAST_SAFE_SKEW_LIMIT,
    coarse_step: float = FAST_SEARCH_STEP,
    fine_step: float = FINE_SEARCH_STEP,
    min_foreground_pixels: int = MIN_FOREGROUND_PIXELS,
) -> tuple[float, float, float]:
    """Run a coarse-to-fine projection alignment search on a prebuilt mask."""
    if int(np.count_nonzero(mask)) < min_foreground_pixels:
        return 0.0, 0.0, 0.0

    zero_score = _score_mask_at_angle(mask, 0.0)
    if zero_score <= 0.0:
        return 0.0, 0.0, 0.0

    coarse_angles = np.arange(-search_limit, search_limit + coarse_step / 2.0, coarse_step)
    coarse_samples: list[tuple[float, float]] = []
    for angle in coarse_angles:
        angle_f = round(float(angle), 4)
        score = zero_score if angle_f == 0.0 else _score_mask_at_angle(mask, angle_f)
        coarse_samples.append((angle_f, score))

    peaks = _select_coarse_peaks(coarse_samples, min_separation=max(1.0, 2.0 * coarse_step))

    best_rotation = 0.0
    best_score = zero_score
    evaluated_angles: set[float] = {0.0}

    for peak in peaks:
        low = max(-search_limit, peak - coarse_step)
        high = min(search_limit, peak + coarse_step)
        fine_angles = np.arange(low, high + fine_step / 2.0, fine_step)
        for angle in fine_angles:
            angle_f = round(float(angle), 2)
            if angle_f in evaluated_angles:
                continue
            evaluated_angles.add(angle_f)
            score = _score_mask_at_angle(mask, angle_f)
            if score > best_score:
                best_rotation = angle_f
                best_score = score

    return best_rotation, zero_score, best_score


def detect_tilt_angle_fast(rgb_image: np.ndarray) -> float:
    resized_image = resize_for_fast_detection(rgb_image)
    binary_image = binarize_image(resized_image)
    image_edges = find_edges(binary_image)
    raw_angle = find_tilt_angle(image_edges)
    normalized_angle = normalize_angle_to_small_skew(raw_angle)

    logger.info(
        "Fast angle detection: raw_angle=%.4f normalized_angle=%.4f",
        raw_angle,
        normalized_angle,
    )

    return normalized_angle


def horizontal_text_score(rgb_image: np.ndarray) -> float:
    binary_image = binarize_image(rgb_image)
    row_projection = np.sum(binary_image, axis=1)
    return float(np.std(row_projection))


def search_best_fast_rotation(
    rgb_image: np.ndarray,
    search_limit: float = FAST_SAFE_SKEW_LIMIT,
    step: float = FAST_SEARCH_STEP,
    *,
    fine_step: float = FINE_SEARCH_STEP,
    min_score_improvement_ratio: float = FAST_MIN_SCORE_IMPROVEMENT_RATIO,
    min_foreground_pixels: int = MIN_FOREGROUND_PIXELS,
    margin_trim_ratio: float = DETECTION_MARGIN_TRIM_RATIO,
    max_detection_dimension: int = FAST_DETECTION_MAX_DIMENSION,
) -> tuple[float, float, float]:
    """Find the optimal deskew rotation angle using coarse-to-fine projection alignment."""
    mask = _prepare_detection_mask(
        rgb_image,
        max_dimension=max_detection_dimension,
        margin_trim_ratio=margin_trim_ratio,
    )
    best_rotation, zero_score, best_score = _search_mask_coarse_to_fine(
        mask,
        search_limit=search_limit,
        coarse_step=step,
        fine_step=fine_step,
        min_foreground_pixels=min_foreground_pixels,
    )

    if zero_score <= 0.0 or best_score < zero_score * min_score_improvement_ratio:
        best_rotation = 0.0

    logger.info(
        "Projection rotation search: best_rotation=%.4f zero_score=%.4f best_score=%.4f",
        best_rotation,
        zero_score,
        best_score,
    )

    return best_rotation, zero_score, best_score


def deskew_image_bytes(
    image: np.ndarray,
    config: DeskewConfig | None = None,
) -> DeskewResult:
    """Detect skew on a decoded page image and return corrected/enhanced outputs."""
    cfg = config or DeskewConfig()
    detected_angle, zero_score, best_score = search_best_fast_rotation(
        image,
        search_limit=cfg.search_limit,
        step=cfg.coarse_step,
        fine_step=cfg.fine_step,
        min_score_improvement_ratio=cfg.min_score_improvement_ratio,
        min_foreground_pixels=cfg.min_foreground_pixels,
        margin_trim_ratio=cfg.margin_trim_ratio,
        max_detection_dimension=cfg.max_detection_dimension,
    )

    skewed = detected_angle != 0.0 and is_skewed(
        detected_angle, threshold=cfg.skew_threshold
    )
    applied_rotation = detected_angle if skewed else 0.0

    if skewed:
        corrected = rotate_image(image, applied_rotation, crop=cfg.crop)
        residual_mask = _prepare_detection_mask(
            corrected,
            max_dimension=cfg.max_detection_dimension,
            margin_trim_ratio=cfg.margin_trim_ratio,
        )
        rotated_angle, res_zero, res_best = _search_mask_coarse_to_fine(
            residual_mask,
            search_limit=min(cfg.search_limit, RESIDUAL_SEARCH_WINDOW),
            coarse_step=cfg.coarse_step,
            fine_step=cfg.fine_step,
            min_foreground_pixels=cfg.min_foreground_pixels,
        )
        if res_zero <= 0.0 or res_best < res_zero * cfg.min_score_improvement_ratio:
            rotated_angle = 0.0
    else:
        corrected = image
        rotated_angle = detected_angle

    enhanced = enhance_text(corrected) if cfg.enhance else corrected

    logger.info(
        "Deskew result: skewed=%s original_angle=%.4f applied_rotation=%.4f rotated_angle=%.4f zero_score=%.4f best_score=%.4f",
        skewed,
        detected_angle,
        applied_rotation,
        rotated_angle,
        zero_score,
        best_score,
    )

    return DeskewResult(
        original_angle=detected_angle,
        rotated_angle=rotated_angle,
        applied_rotation=applied_rotation,
        skewed=skewed,
        corrected_image=corrected,
        enhanced_image=enhanced,
    )


def deskew_image(
    document_bytes: bytes,
    config: DeskewConfig | None = None,
) -> DeskewResult:
    if is_pdf_bytes(document_bytes) and get_pdf_page_count(document_bytes) != 1:
        raise InvalidDocumentError(
            "deskew_image accepts image files or single-page PDFs only."
        )

    image = decode_document(document_bytes)
    return deskew_image_bytes(image, config=config)


def encode_png(image: np.ndarray) -> bytes:
    if image.ndim == 2:
        image_to_encode = image
    else:
        image_to_encode = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    success, encoded = cv2.imencode(".png", image_to_encode)
    if not success:
        raise ImageEncodingError("Failed to encode processed image as PNG.")

    return encoded.tobytes()


def encode_jpeg(image: np.ndarray, quality: int = DEFAULT_PDF_JPEG_QUALITY) -> bytes:
    """Encode a 2D or RGB image as JPEG bytes for compact PDF embedding."""
    if image.ndim == 2:
        image_to_encode = image
    else:
        image_to_encode = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    clamped_quality = max(1, min(100, int(quality)))
    success, encoded = cv2.imencode(
        ".jpg",
        image_to_encode,
        [cv2.IMWRITE_JPEG_QUALITY, clamped_quality],
    )
    if not success:
        raise ImageEncodingError("Failed to encode processed image as JPEG.")

    return encoded.tobytes()


def build_output_filename(filename: str, suffix: str = "_deskewed.png") -> str:
    stem = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    stem = stem.rsplit(".", 1)[0] if "." in stem else stem
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "document"
    return f"{safe_stem}{suffix}"


def build_output_filename_for_page(
    filename: str,
    page_number: int,
    suffix: str = "_page_{page_number}_deskewed.png",
) -> str:
    return build_output_filename(filename, suffix=suffix.format(page_number=page_number))


def build_output_pdf_filename(filename: str, suffix: str = "_deskewed.pdf") -> str:
    return build_output_filename(filename, suffix=suffix)


def build_pdf_document(
    items: list[BulkDeskewItem],
    *,
    jpeg_quality: int | None = DEFAULT_PDF_JPEG_QUALITY,
    use_enhanced: bool = False,
) -> bytes:
    """Assemble deskewed pages into a single PDF document."""
    pdf = fitz.open()

    try:
        for item in items:
            image = (
                item.result.enhanced_image
                if use_enhanced
                else item.result.corrected_image
            )
            height, width = image.shape[:2]
            rect = fitz.Rect(0, 0, float(width), float(height))
            page = pdf.new_page(width=rect.width, height=rect.height)

            if jpeg_quality is not None and not (image.ndim == 2 and use_enhanced):
                image_bytes = encode_jpeg(image, quality=jpeg_quality)
            else:
                image_bytes = encode_png(image)

            page.insert_image(rect, stream=image_bytes)

        return pdf.tobytes(deflate=True)
    finally:
        pdf.close()


def deskew_images_bulk(
    files: list[tuple[str, bytes]],
    compile_pdf: bool = False,
    config: DeskewConfig | None = None,
) -> list[BulkDeskewItem] | list[CompiledDocument]:
    cfg = config or DeskewConfig()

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
                result = deskew_image_bytes(page_image, config=cfg)
                items.append(
                    BulkDeskewItem(
                        original_filename=original_filename,
                        output_filename=build_output_filename_for_page(
                            original_filename,
                            page_index,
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
                        jpeg_quality=cfg.pdf_jpeg_quality,
                        use_enhanced=cfg.enhance,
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
            result = deskew_image_bytes(page_image, config=cfg)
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


def build_bulk_zip(
    items: list[BulkDeskewItem],
    *,
    use_enhanced: bool = False,
) -> bytes:
    metadata: list[dict[str, str | float | bool]] = []
    buffer = io.BytesIO()

    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for item in items:
            image = (
                item.result.enhanced_image
                if use_enhanced
                else item.result.corrected_image
            )
            archive.writestr(item.output_filename, encode_png(image))
            metadata.append(
                {
                    "input_filename": item.original_filename,
                    "output_filename": item.output_filename,
                    "original_angle": round(item.result.original_angle, 4),
                    "rotated_angle": round(item.result.rotated_angle, 4),
                    "applied_rotation": round(item.result.applied_rotation, 4),
                    "skew_corrected": item.result.skewed,
                }
            )

        archive.writestr("results.json", json.dumps(metadata, indent=2))

    return buffer.getvalue()
