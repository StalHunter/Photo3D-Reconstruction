import warnings

from datetime import datetime
from pathlib import Path

from PIL import Image, UnidentifiedImageError


PROCESSING_STATUSES = {"waiting", "processing", "completed", "error"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MIN_IMAGE_DIMENSION = 2
MAX_IMAGE_PIXELS = 50_000_000

_PIL_FORMATS_BY_EXTENSION = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP"
}

_STATUS_TRANSITIONS = {
    "waiting": {"processing"},
    "processing": {"completed", "error"},
    "completed": {"waiting", "processing"},
    "error": {"waiting", "processing"}
}


def transition_processing_status(
    project: dict,
    status: str,
    error_description: str | None = None
) -> None:
    current_status = project.get("status", "waiting")

    if not isinstance(status, str) or status not in PROCESSING_STATUSES:
        raise ValueError(f"Недопустимый статус обработки: {status}")
    if not isinstance(current_status, str):
        raise ValueError(f"Недопустимый текущий статус обработки: {current_status}")

    if status not in _STATUS_TRANSITIONS.get(current_status, set()):
        raise ValueError(
            f"Недопустимый переход статуса: {current_status} → {status}"
        )

    if status == "error" and (
        not isinstance(error_description, str) or not error_description.strip()
    ):
        raise ValueError("Для статуса error необходимо описание ошибки")
    if isinstance(error_description, str):
        error_description = error_description.strip()

    if current_status == "processing" and validate_processing_metadata(project):
        raise ValueError("Метаданные текущей обработки некорректны")

    now = datetime.now().isoformat(timespec="seconds")
    project["status"] = status

    if status == "waiting":
        project["processing_started_at"] = None
        project["processing_completed_at"] = None
        project["processing_error"] = None
    elif status == "processing":
        project["processing_started_at"] = now
        project["processing_completed_at"] = None
        project["processing_error"] = None
    else:
        project["processing_completed_at"] = now
        project["processing_error"] = (
            error_description if status == "error" else None
        )


def validate_processing_metadata(project: dict) -> list[str]:
    errors = []
    status = project.get("status", "waiting")

    if not isinstance(status, str) or status not in PROCESSING_STATUSES:
        return [f"Недопустимый статус обработки: {status}"]

    if status in {"processing", "completed", "error"}:
        started_at = project.get("processing_started_at")
        try:
            if not isinstance(started_at, str):
                raise ValueError
            datetime.fromisoformat(started_at)
        except ValueError:
            errors.append("Не указано корректное время начала обработки")

    if status in {"completed", "error"}:
        completed_at = project.get("processing_completed_at")
        try:
            if not isinstance(completed_at, str):
                raise ValueError
            datetime.fromisoformat(completed_at)
        except ValueError:
            errors.append("Не указано корректное время завершения обработки")
        error_description = project.get("processing_error")
        if status == "error" and (
            not isinstance(error_description, str) or not error_description.strip()
        ):
            errors.append("Для статуса error не указано описание ошибки")
        if status == "completed" and error_description:
            errors.append("Для статуса completed не должно быть описания ошибки")
    elif status == "processing":
        if project.get("processing_completed_at"):
            errors.append("Для статуса processing не должно быть времени завершения")
        if project.get("processing_error"):
            errors.append("Для статуса processing не должно быть описания ошибки")
    elif status == "waiting" and any(
        project.get(key)
        for key in (
            "processing_started_at",
            "processing_completed_at",
            "processing_error"
        )
    ):
        errors.append("Для статуса waiting не должно быть данных обработки")

    return errors


def validate_project(project: dict, project_path: Path) -> dict:
    errors = []
    warnings = []
    images = project.get("images")

    if not project_path.is_dir():
        return {
            "ready": False,
            "errors": ["Каталог проекта не найден"],
            "warnings": warnings,
            "total_image_count": len(images) if isinstance(images, list) else 0,
            "valid_image_count": 0,
            "invalid_image_count": len(images) if isinstance(images, list) else 0
        }

    errors.extend(validate_processing_metadata(project))

    if not isinstance(images, list) or not images:
        errors.append("В проекте нет фотографий")
        images = []

    images_path = project_path / "images"
    if images_path.is_symlink() or (
        images_path.exists()
        and images_path.resolve().parent != project_path.resolve()
    ):
        errors.append("Некорректный каталог фотографий проекта")
        return _validation_result(errors, warnings, len(images), 0, len(images))

    valid_image_count = 0
    invalid_image_count = 0

    for image in images:
        if not isinstance(image, dict):
            errors.append("Некорректная запись фотографии в метаданных")
            invalid_image_count += 1
            continue

        filename = image.get("filename")
        if (
            not isinstance(filename, str)
            or not filename
            or filename in {".", ".."}
            or Path(filename).name != filename
            or "/" in filename
            or "\\" in filename
            or "\x00" in filename
        ):
            errors.append("Обнаружено некорректное имя фотографии")
            invalid_image_count += 1
            continue

        extension = Path(filename).suffix.lower()
        if extension not in ALLOWED_IMAGE_EXTENSIONS:
            errors.append(f"Неподдерживаемый формат фотографии: {filename}")
            invalid_image_count += 1
            continue

        image_path = images_path / filename
        if (
            image_path.is_symlink()
            or not image_path.is_file()
            or image_path.resolve().parent != images_path.resolve()
        ):
            errors.append(f"Файл фотографии отсутствует: {filename}")
            invalid_image_count += 1
            continue

        image_errors = validate_image_file(image_path, extension)
        if image_errors:
            errors.extend(f"{filename}: {error}" for error in image_errors)
            invalid_image_count += 1
            continue

        valid_image_count += 1

    if 0 < valid_image_count < 3:
        warnings.append(
            "Для фотограмметрической реконструкции желательно использовать "
            "не менее трёх фотографий."
        )

    return _validation_result(
        errors,
        warnings,
        len(images),
        valid_image_count,
        invalid_image_count
    )


def validate_image_file(image_path: Path, extension: str) -> list[str]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(image_path) as image:
                expected_format = _PIL_FORMATS_BY_EXTENSION[extension]
                if image.format != expected_format:
                    return [
                        f"содержимое не соответствует расширению {extension}"
                    ]

                width, height = image.size
                if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                    return [
                        f"слишком маленькое изображение ({width}×{height}); "
                        f"минимум {MIN_IMAGE_DIMENSION}×{MIN_IMAGE_DIMENSION}"
                    ]
                if width * height > MAX_IMAGE_PIXELS:
                    return [
                        f"размер {width}×{height} превышает безопасный предел "
                        f"{MAX_IMAGE_PIXELS:,} пикселей"
                    ]

                image.verify()

            with Image.open(image_path) as image:
                image.load()
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        OSError,
        SyntaxError,
        UnidentifiedImageError
    ):
        return ["изображение повреждено или не поддерживается декодером"]

    return []


def _validation_result(
    errors: list[str],
    warnings: list[str],
    total_image_count: int,
    valid_image_count: int,
    invalid_image_count: int
) -> dict:
    return {
        "ready": not errors,
        "errors": errors,
        "warnings": warnings,
        "total_image_count": total_image_count,
        "valid_image_count": valid_image_count,
        "invalid_image_count": invalid_image_count
    }
