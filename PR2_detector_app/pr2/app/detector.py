import io
import threading
import time

from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

WEIGHTS = "yolov8n.pt"
DEFAULT_CONFIDENCE = 0.25
MAX_IMAGE_BYTES = 10 * 1024 * 1024

_model = None
_lock = threading.Lock()


class DetectionError(Exception):
    status_code = 500

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class EmptyImageError(DetectionError):
    status_code = 400


class InvalidImageError(DetectionError):
    status_code = 400


class InvalidParameterError(DetectionError):
    status_code = 400


class ImageTooLargeError(DetectionError):
    status_code = 413


class ModelError(DetectionError):
    status_code = 500


def load_model():
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                try:
                    _model = YOLO(WEIGHTS)
                except Exception as exc:
                    raise ModelError("Не вдалося завантажити модель.") from exc
    return _model


def _decode(image_bytes: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidImageError("Файл не є зображенням або пошкоджений.") from exc
    return image.convert("RGB")


def detect(image_bytes: bytes, confidence: float = DEFAULT_CONFIDENCE) -> dict:
    if not image_bytes:
        raise EmptyImageError("Файл порожній.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ImageTooLargeError("Файл завеликий: максимум 10 МБ.")
    if not 0.0 <= confidence <= 1.0:
        raise InvalidParameterError("Поріг упевненості має бути від 0 до 1.")

    image = _decode(image_bytes)
    width, height = image.size
    model = load_model()

    with _lock:
        started = time.perf_counter()
        try:
            results = model.predict(image, conf=confidence, verbose=False)
        except Exception as exc:
            raise ModelError("Помилка під час розпізнавання.") from exc
        inference_ms = (time.perf_counter() - started) * 1000

    result = results[0]
    names = result.names
    objects = []
    for box in result.boxes:
        x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
        class_id = int(box.cls[0])
        objects.append(
            {
                "class": str(names[class_id]),
                "confidence": round(float(box.conf[0]), 4),
                "bbox": {
                    "x1": round(x1, 1),
                    "y1": round(y1, 1),
                    "x2": round(x2, 1),
                    "y2": round(y2, 1),
                },
            }
        )

    return {
        "count": len(objects),
        "objects": objects,
        "confidence_threshold": confidence,
        "inference_ms": round(inference_ms, 1),
        "image": {"width": width, "height": height},
    }
