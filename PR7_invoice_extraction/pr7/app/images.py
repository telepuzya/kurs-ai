import io
import os
from dataclasses import dataclass

from dotenv import load_dotenv
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError

load_dotenv()

UPLOAD_MAX_BYTES = int(float(os.getenv("UPLOAD_MAX_MB", "10")) * 1024 * 1024)
IMAGE_MAX_SIDE = int(os.getenv("IMAGE_MAX_SIDE", "1600"))
IMAGE_MIN_SIDE = int(os.getenv("IMAGE_MIN_SIDE", "320"))
IMAGE_FORMAT = os.getenv("IMAGE_FORMAT", "png").strip().lower()
JPEG_QUALITY = int(os.getenv("IMAGE_JPEG_QUALITY", "90"))
MAX_PIXELS = 30_000_000

Image.MAX_IMAGE_PIXELS = MAX_PIXELS

MIME = {"png": "image/png", "jpeg": "image/jpeg", "jpg": "image/jpeg"}


class ImageError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class PreparedImage:
    data: bytes
    mime: str
    original: dict
    sent: dict


def _sharpness(img: Image.Image) -> float:
    gray = img.convert("L").resize((min(img.width, 800), min(img.height, 800)))
    edges = gray.filter(ImageFilter.FIND_EDGES)
    pixels = list(edges.getdata())
    mean = sum(pixels) / len(pixels)
    return round((sum((p - mean) ** 2 for p in pixels) / len(pixels)) ** 0.5, 2)


def prepare(content: bytes) -> PreparedImage:
    if not content:
        raise ImageError("Файл порожній.")
    if len(content) > UPLOAD_MAX_BYTES:
        raise ImageError(
            f"Файл завеликий: максимум {UPLOAD_MAX_BYTES // (1024 * 1024)} МБ.", 413
        )

    try:
        img = Image.open(io.BytesIO(content))
        if img.width * img.height > MAX_PIXELS:
            raise ImageError("Зображення завелике в пікселях: зніміть з меншою роздільністю.", 413)
        img.load()
    except Image.DecompressionBombError as exc:
        raise ImageError("Зображення завелике в пікселях.", 413) from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageError("Файл не є зображенням або пошкоджений.") from exc

    img = ImageOps.exif_transpose(img).convert("RGB")
    original = {"width": img.width, "height": img.height, "bytes": len(content)}
    original["sharpness"] = _sharpness(img)

    if min(img.width, img.height) < IMAGE_MIN_SIDE:
        raise ImageError(
            "Знімок замалий, щоб розібрати цифри. Будь ласка, перезніміть документ ближче "
            "або надішліть оригінал.",
            422,
        )

    if max(img.width, img.height) > IMAGE_MAX_SIDE:
        scale = IMAGE_MAX_SIDE / max(img.width, img.height)
        img = img.resize(
            (max(1, round(img.width * scale)), max(1, round(img.height * scale))),
            Image.LANCZOS,
        )

    buffer = io.BytesIO()
    if IMAGE_FORMAT in ("jpeg", "jpg"):
        img.save(buffer, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    else:
        img.save(buffer, format="PNG", optimize=True)
    data = buffer.getvalue()
    fmt = "jpeg" if IMAGE_FORMAT in ("jpeg", "jpg") else "png"
    sent = {"width": img.width, "height": img.height, "bytes": len(data)}
    return PreparedImage(data=data, mime=MIME[fmt], original=original, sent=sent)
