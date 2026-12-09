
import json
import logging
import os
import re
import shutil
import uuid

from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import Body, FastAPI, UploadFile, File, Form, HTTPException, Path as APIPath
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from monitoring import get_server_statistics
from processing import (
    ALLOWED_IMAGE_EXTENSIONS,
    transition_processing_status,
    validate_project
)
from project_locks import lock_project
from reconstruction import (
    ColmapConfigurationError,
    ColmapPipeline,
    ReconstructionError,
    ReconstructionManager,
    read_recent_logs,
    resolve_colmap_executable
)
from storage import cleanup_stale_temporary_files
from upload_limits import UploadRequestLimitMiddleware


# --------------------------------------------------
# Пути и настройки
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
PROJECTS_DIR = BASE_DIR / "data" / "projects"

TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
PROJECTS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = ALLOWED_IMAGE_EXTENSIONS
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 МБ на фотографию
MAX_UPLOAD_FILES = 250
MAX_UPLOAD_BATCH_SIZE = 500 * 1024 * 1024
MAX_MULTIPART_OVERHEAD = 2 * 1024 * 1024
MAX_UPLOAD_REQUEST_SIZE = MAX_UPLOAD_BATCH_SIZE + MAX_MULTIPART_OVERHEAD
STALE_TEMP_FILE_AGE_HOURS = 24
RECONSTRUCTION_MANAGER = ReconstructionManager()
IMAGE_CONTENT_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp"
}
logger = logging.getLogger(__name__)


@asynccontextmanager
async def app_lifespan(_app: FastAPI):
    removed_count = await run_in_threadpool(
        cleanup_stale_temporary_files,
        PROJECTS_DIR,
        STALE_TEMP_FILE_AGE_HOURS
    )
    if removed_count:
        logger.info("Удалено устаревших временных файлов: %s", removed_count)
    recover_interrupted_reconstructions()
    try:
        yield
    finally:
        await RECONSTRUCTION_MANAGER.shutdown()


# --------------------------------------------------
# Создание приложения
# --------------------------------------------------

app = FastAPI(
    title="3D Reconstruction Server",
    description="Сервер трёхмерной реконструкции объектов",
    lifespan=app_lifespan
)

app.add_middleware(
    UploadRequestLimitMiddleware,
    max_body_bytes=MAX_UPLOAD_REQUEST_SIZE
)

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static"
)


class ProjectRename(BaseModel):
    name: str = Field(
        ...,
        description="Новое название проекта.",
        example="Фотограмметрия объекта"
    )


class ProjectImageInfo(BaseModel):
    filename: str
    original_name: str | None = None
    size: int | None = None
    uploaded_at: str | None = None

    class Config:
        extra = "allow"


class ProjectInfoResponse(BaseModel):
    id: str
    name: str
    created_at: str
    status: str
    processing_started_at: str | None = None
    processing_completed_at: str | None = None
    processing_error: str | None = None
    images: list[ProjectImageInfo]

    class Config:
        extra = "allow"


class ProjectSummaryResponse(BaseModel):
    id: str
    name: str
    created_at: str
    status: str
    image_count: int


class ProjectListResponse(BaseModel):
    count: int
    projects: list[ProjectSummaryResponse]


class ProjectCreateSummary(BaseModel):
    id: str
    name: str
    image_count: int


class ProjectCreateResponse(BaseModel):
    message: str
    project: ProjectCreateSummary


class ProjectRenameResponse(BaseModel):
    message: str
    project: ProjectInfoResponse


class ProjectMessageResponse(BaseModel):
    message: str


class ImageUploadResponse(BaseModel):
    message: str
    added: int
    total: int


class ImageDeleteResponse(BaseModel):
    message: str
    image_count: int


class ProjectValidationResponse(BaseModel):
    project_id: str
    status: str
    ready: bool
    errors: list[str]
    warnings: list[str]
    total_image_count: int
    valid_image_count: int
    invalid_image_count: int


class ServerStatisticsResponse(BaseModel):
    status: str
    project_count: int
    image_count: int
    storage_bytes: int
    available_disk_bytes: int | None
    processing_project_count: int


class HealthResponse(ServerStatisticsResponse):
    message: str


# --------------------------------------------------
# Работа с проектами
# --------------------------------------------------

def get_project_path(project_id: str) -> Path:
    """Возвращает путь к проекту после проверки ID."""

    if not re.fullmatch(r"[a-f0-9]{32}", project_id):
        raise HTTPException(
            status_code=400,
            detail="Некорректный идентификатор проекта"
        )

    projects_root = PROJECTS_DIR.resolve()
    project_path = PROJECTS_DIR / project_id

    if (
        not project_path.is_dir()
        or project_path.is_symlink()
        or project_path.resolve().parent != projects_root
    ):
        raise HTTPException(
            status_code=404,
            detail="Проект не найден"
        )

    return project_path


def read_project(project_id: str) -> dict:
    """Читает информацию о проекте."""

    project_path = get_project_path(project_id)
    metadata_path = project_path / "project.json"

    if not metadata_path.is_file():
        raise HTTPException(
            status_code=500,
            detail="Файл информации о проекте отсутствует"
        )

    try:
        with metadata_path.open("r", encoding="utf-8") as file:
            project = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(
            status_code=500,
            detail="Не удалось прочитать данные проекта"
        ) from error

    if not isinstance(project, dict):
        raise HTTPException(
            status_code=500,
            detail="Некорректный файл данных проекта"
        )
    if project.get("id") != project_id:
        raise HTTPException(
            status_code=500,
            detail="Идентификатор в данных проекта не совпадает"
        )

    project.setdefault("status", "waiting")
    project.setdefault("processing_started_at", None)
    project.setdefault("processing_completed_at", None)
    project.setdefault("processing_error", None)
    project.setdefault("processing_stage", None)
    project.setdefault("processing_log_stage", None)
    project.setdefault("reconstruction_started_at", None)
    project.setdefault("reconstruction_completed_at", None)
    project.setdefault("reconstruction_run_id", None)
    project.setdefault("model_available", False)
    project.setdefault("selected_sparse_model", None)
    project.setdefault("images", [])
    if not isinstance(project["images"], list):
        raise HTTPException(
            status_code=500,
            detail="Некорректный список фотографий проекта"
        )
    return project


def save_project(project: dict) -> None:
    """Сохраняет информацию о проекте."""

    project_path = get_project_path(project["id"])
    metadata_path = project_path / "project.json"

    temporary_path = project_path / f".project-{uuid.uuid4().hex}.tmp"
    try:
        with temporary_path.open("x", encoding="utf-8") as file:
            json.dump(
                project,
                file,
                ensure_ascii=False,
                indent=4
            )
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, metadata_path)
    except OSError as error:
        raise HTTPException(
            status_code=500,
            detail="Не удалось сохранить данные проекта"
        ) from error
    finally:
        temporary_path.unlink(missing_ok=True)


def clear_reconstruction_metadata(project: dict) -> None:
    project["processing_stage"] = None
    project["processing_log_stage"] = None
    project["reconstruction_started_at"] = None
    project["reconstruction_completed_at"] = None
    project["reconstruction_run_id"] = None
    project["model_available"] = False
    project["selected_sparse_model"] = None


def get_reconstruction_model_path(project_id: str) -> Path | None:
    project_path = get_project_path(project_id)
    reconstruction_path = project_path / "reconstruction"
    dense_path = reconstruction_path / "dense"
    model_path = dense_path / "meshed-poisson.ply"
    if (
        reconstruction_path.is_symlink()
        or dense_path.is_symlink()
        or model_path.is_symlink()
    ):
        return None
    try:
        if (
            not model_path.is_file()
            or model_path.stat().st_size == 0
            or reconstruction_path.resolve().parent != project_path.resolve()
            or dense_path.resolve().parent != reconstruction_path.resolve()
            or model_path.resolve().parent != dense_path.resolve()
        ):
            return None
    except (OSError, RuntimeError):
        return None
    return model_path


def recover_interrupted_reconstructions() -> None:
    try:
        project_directories = list(PROJECTS_DIR.iterdir())
    except OSError:
        logger.exception("Не удалось проверить прерванные реконструкции")
        return

    for project_directory in project_directories:
        project_id = project_directory.name
        if (
            not re.fullmatch(r"[a-f0-9]{32}", project_id)
            or project_directory.is_symlink()
            or not project_directory.is_dir()
        ):
            continue
        try:
            project = read_project(project_id)
            if project.get("status") != "processing":
                continue
            try:
                datetime.fromisoformat(project.get("processing_started_at"))
            except (TypeError, ValueError):
                project["processing_started_at"] = datetime.now().isoformat(
                    timespec="seconds"
                )
            project["processing_completed_at"] = None
            project["processing_error"] = None
            transition_processing_status(
                project,
                "error",
                "Сервер перезапустился во время реконструкции. Запустите её повторно."
            )
            project["processing_stage"] = "error"
            project["reconstruction_completed_at"] = (
                project["processing_completed_at"]
            )
            project["model_available"] = False
            save_project(project)
        except Exception:
            logger.exception(
                "Не удалось восстановить статус реконструкции проекта %s",
                project_id
            )


def validate_image_filename(filename: str) -> None:
    if (
        not filename
        or filename in {".", ".."}
        or Path(filename).name != filename
        or "/" in filename
        or "\\" in filename
        or "\x00" in filename
    ):
        raise HTTPException(
            status_code=400,
            detail="Некорректное имя фотографии"
        )


def get_images_path(project_id: str, create: bool = False) -> Path:
    project_path = get_project_path(project_id)
    images_path = project_path / "images"

    if create:
        images_path.mkdir(parents=True, exist_ok=True)

    if images_path.is_symlink() or (
        images_path.exists()
        and images_path.resolve().parent != project_path.resolve()
    ):
        raise HTTPException(
            status_code=500,
            detail="Некорректный каталог фотографий проекта"
        )

    return images_path


def get_project_image_path(project: dict, filename: str) -> Path:
    validate_image_filename(filename)
    if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Формат фотографии не поддерживается"
        )

    if not any(
        isinstance(image, dict) and image.get("filename") == filename
        for image in project["images"]
    ):
        raise HTTPException(status_code=404, detail="Фотография не найдена")

    images_path = get_images_path(project["id"])
    image_path = images_path / filename

    if (
        image_path.is_symlink()
        or image_path.resolve().parent != images_path.resolve()
        or not image_path.is_file()
    ):
        raise HTTPException(status_code=404, detail="Фотография не найдена")

    return image_path


def make_unique_filename(directory: Path, original_name: str) -> str:
    """Создаёт уникальное имя файла."""

    extension = Path(original_name).suffix.lower()

    original_stem = Path(original_name).stem
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", original_stem)
    safe_stem = safe_stem.strip("_") or "photo"

    filename = f"{safe_stem}{extension}"
    counter = 1

    while (directory / filename).exists():
        filename = f"{safe_stem}_{counter}{extension}"
        counter += 1

    return filename


# --------------------------------------------------
# Загрузка фотографий
# --------------------------------------------------

async def save_images(
    project_id: str,
    files: list[UploadFile]
) -> list[dict]:

    images_path = get_images_path(project_id, create=True)

    saved_images = []
    written_paths = []
    temporary_paths = []
    total_size = 0

    try:
        if not files:
            raise HTTPException(
                status_code=400,
                detail="Выберите хотя бы одну фотографию"
            )
        if len(files) > MAX_UPLOAD_FILES:
            raise HTTPException(
                status_code=413,
                detail=f"В одном запросе можно загрузить не более {MAX_UPLOAD_FILES} фотографий"
            )

        for upload in files:
            if not upload.filename:
                raise HTTPException(
                    status_code=400,
                    detail="Не удалось определить имя одного из файлов"
                )

            extension = Path(upload.filename).suffix.lower()

            if extension not in ALLOWED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Неподдерживаемый формат: {upload.filename}. "
                           "Используйте JPG, PNG или WEBP."
                )

            content = await upload.read(MAX_FILE_SIZE + 1)

            if not content:
                raise HTTPException(
                    status_code=400,
                    detail=f"Файл {upload.filename} пустой"
                )

            if len(content) > MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail=f"Файл {upload.filename} превышает 50 МБ"
                )

            total_size += len(content)
            if total_size > MAX_UPLOAD_BATCH_SIZE:
                max_batch_mib = MAX_UPLOAD_BATCH_SIZE // (1024 * 1024)
                raise HTTPException(
                    status_code=413,
                    detail=f"Общий размер фотографий в запросе превышает {max_batch_mib} МиБ"
                )

            filename = make_unique_filename(
                images_path,
                upload.filename
            )

            file_path = images_path / filename
            temporary_path = images_path / f".upload-{uuid.uuid4().hex}.tmp"
            temporary_paths.append(temporary_path)
            with temporary_path.open("xb") as image_file:
                image_file.write(content)
                image_file.flush()
                os.fsync(image_file.fileno())
            temporary_path.replace(file_path)
            temporary_paths.remove(temporary_path)
            written_paths.append(file_path)

            saved_images.append({
                "filename": filename,
                "original_name": upload.filename,
                "size": len(content),
                "uploaded_at": datetime.now().isoformat(timespec="seconds")
            })

        return saved_images

    except BaseException:
        for file_path in written_paths:
            file_path.unlink(missing_ok=True)
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)
        raise

    finally:
        for upload in files:
            await upload.close()


# --------------------------------------------------
# Главная страница
# --------------------------------------------------

@app.get(
    "/",
    summary="Главная страница",
    description="Возвращает веб-панель управления сервером."
)
async def home():
    return FileResponse(TEMPLATES_DIR / "index.html")


@app.get(
    "/projects/{project_id}",
    summary="Страница проекта",
    description="Возвращает интерфейс подробной страницы проекта."
)
async def project_details_page(
    project_id: str = APIPath(..., description="32-символьный идентификатор проекта.")
):
    if not re.fullmatch(r"[a-f0-9]{32}", project_id):
        raise HTTPException(
            status_code=400,
            detail="Некорректный идентификатор проекта"
        )
    return FileResponse(TEMPLATES_DIR / "project.html")


# --------------------------------------------------
# Проверка сервера
# --------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Проверка доступности",
    description="Возвращает состояние сервера и текущие статистические показатели."
)
async def health():
    return {
        **get_server_statistics(PROJECTS_DIR),
        "message": "Сервер работает"
    }


@app.get(
    "/api/stats",
    response_model=ServerStatisticsResponse,
    summary="Статистика сервера",
    description=(
        "Читает метаданные проектов и файлы фотографий, а свободное место "
        "получает через системную информацию диска."
    )
)
async def server_statistics():
    return get_server_statistics(PROJECTS_DIR)


# --------------------------------------------------
# Получение списка проектов
# --------------------------------------------------

@app.get(
    "/api/projects",
    response_model=ProjectListResponse,
    summary="Список проектов",
    description="Возвращает проекты и число фотографий по их метаданным."
)
async def get_projects():
    projects = []

    for project_dir in PROJECTS_DIR.iterdir():
        if (
            not project_dir.is_dir()
            or project_dir.is_symlink()
            or not re.fullmatch(r"[a-f0-9]{32}", project_dir.name)
        ):
            continue

        metadata_path = project_dir / "project.json"

        if not metadata_path.is_file():
            continue

        try:
            with metadata_path.open("r", encoding="utf-8") as file:
                project = json.load(file)

            if (
                not isinstance(project, dict)
                or project.get("id") != project_dir.name
                or not isinstance(project.get("images", []), list)
            ):
                continue
            name = project.get("name")
            created_at = project.get("created_at")
            status = project.get("status", "waiting")
            if (
                not isinstance(name, str)
                or not isinstance(created_at, str)
                or not isinstance(status, str)
            ):
                continue

            projects.append({
                "id": project["id"],
                "name": name,
                "created_at": created_at,
                "status": status,
                "image_count": len(project.get("images", []))
            })

        except (OSError, json.JSONDecodeError, KeyError):
            continue

    projects.sort(
        key=lambda item: item["created_at"],
        reverse=True
    )

    return {
        "count": len(projects),
        "projects": projects
    }


# --------------------------------------------------
# Получение информации об одном проекте
# --------------------------------------------------

@app.get(
    "/api/projects/{project_id}",
    response_model=ProjectInfoResponse,
    summary="Информация о проекте",
    description="Возвращает метаданные проекта и зарегистрированные фотографии.",
    responses={
        400: {"description": "Некорректный идентификатор проекта."},
        404: {"description": "Проект не найден."},
        500: {"description": "Метаданные проекта повреждены или недоступны."}
    }
)
async def get_project(
    project_id: str = APIPath(..., description="32-символьный идентификатор проекта.")
):
    async with lock_project(project_id):
        project = read_project(project_id)
        if not isinstance(project.get("status"), str):
            raise HTTPException(
                status_code=500,
                detail="Некорректный статус обработки проекта"
            )
        return project


@app.get(
    "/api/projects/{project_id}/images/{filename}",
    response_class=StreamingResponse,
    summary="Получить фотографию",
    description=(
        "Возвращает только фотографию, зарегистрированную в метаданных проекта. "
        "Ответ передаётся потоком; Content-Type определяется по расширению."
    ),
    responses={
        200: {
            "description": "Содержимое фотографии.",
            "content": {
                "image/jpeg": {"schema": {"type": "string", "format": "binary"}},
                "image/png": {"schema": {"type": "string", "format": "binary"}},
                "image/webp": {"schema": {"type": "string", "format": "binary"}}
            }
        },
        400: {"description": "Некорректный ID или имя файла."},
        404: {"description": "Проект или фотография не найдены."},
        500: {"description": "Каталог фотографий недоступен."}
    }
)
async def get_project_image(
    project_id: str = APIPath(..., description="32-символьный идентификатор проекта."),
    filename: str = APIPath(..., description="Имя фотографии из метаданных проекта.")
):
    project_lock = lock_project(project_id)
    await project_lock.__aenter__()
    image_file = None
    try:
        project = read_project(project_id)
        image_path = get_project_image_path(project, filename)
        try:
            image_file = image_path.open("rb")
            file_size = os.fstat(image_file.fileno()).st_size
        except FileNotFoundError as error:
            raise HTTPException(
                status_code=404,
                detail="Фотография не найдена"
            ) from error
        except OSError as error:
            raise HTTPException(
                status_code=500,
                detail="Не удалось открыть фотографию"
            ) from error

        media_type = IMAGE_CONTENT_TYPES[image_path.suffix.lower()]
        lock_released = False

        async def release_project_lock():
            nonlocal lock_released
            if not lock_released:
                lock_released = True
                await project_lock.__aexit__(None, None, None)

        async def stream_image():
            try:
                while True:
                    chunk = await run_in_threadpool(image_file.read, 64 * 1024)
                    if not chunk:
                        break
                    yield chunk
            finally:
                try:
                    await run_in_threadpool(image_file.close)
                finally:
                    await release_project_lock()

        return StreamingResponse(
            stream_image(),
            media_type=media_type,
            headers={"Content-Length": str(file_size)},
            background=BackgroundTask(release_project_lock)
        )
    except BaseException:
        try:
            if image_file is not None:
                image_file.close()
        finally:
            await project_lock.__aexit__(None, None, None)
        raise


@app.patch(
    "/api/projects/{project_id}",
    response_model=ProjectRenameResponse,
    summary="Переименовать проект",
    description="Обновляет название проекта; допустимая длина — от 1 до 80 символов.",
    responses={
        400: {"description": "Название пустое после удаления пробелов."},
        404: {"description": "Проект не найден."},
        500: {"description": "Не удалось сохранить метаданные."}
    }
)
async def rename_project(
    project_id: str = APIPath(..., description="32-символьный идентификатор проекта."),
    request: ProjectRename = Body(...)
):
    async with lock_project(project_id):
        project = read_project(project_id)
        name = request.name.strip()

        if not isinstance(project.get("status"), str):
            raise HTTPException(
                status_code=500,
                detail="Некорректный статус обработки проекта"
            )
        if not name:
            raise HTTPException(status_code=400, detail="Введите название проекта")
        if len(name) > 80:
            raise HTTPException(
                status_code=400,
                detail="Название проекта не должно превышать 80 символов"
            )

        project["name"] = name
        save_project(project)
        return {"message": "Название проекта обновлено", "project": project}


@app.delete(
    "/api/projects/{project_id}",
    response_model=ProjectMessageResponse,
    summary="Удалить проект",
    description="Удаляет только каталог проекта с прошедшим проверку UUID.",
    responses={
        404: {"description": "Проект не найден."},
        409: {"description": "Проект нельзя удалить во время обработки."},
        500: {"description": "Не удалось удалить каталог проекта."}
    }
)
async def delete_project(
    project_id: str = APIPath(..., description="32-символьный идентификатор проекта.")
):
    async with lock_project(project_id):
        project = read_project(project_id)
        if project.get("status") == "processing":
            raise HTTPException(
                status_code=409,
                detail="Нельзя удалить проект во время обработки"
            )

        project_path = get_project_path(project_id)
        try:
            shutil.rmtree(project_path)
        except OSError as error:
            raise HTTPException(
                status_code=500,
                detail="Не удалось удалить проект"
            ) from error
        return {"message": "Проект удалён"}


@app.delete(
    "/api/projects/{project_id}/images/{filename}",
    response_model=ImageDeleteResponse,
    summary="Удалить фотографию",
    description="Удаляет зарегистрированное изображение и обновляет project.json.",
    responses={
        400: {"description": "Некорректное имя фотографии."},
        404: {"description": "Проект или фотография не найдены."},
        409: {"description": "Фотографии нельзя менять во время обработки."},
        500: {"description": "Файл или метаданные не удалось согласованно обновить."}
    }
)
async def delete_project_image(
    project_id: str = APIPath(..., description="32-символьный идентификатор проекта."),
    filename: str = APIPath(..., description="Имя фотографии из метаданных проекта.")
):
    async with lock_project(project_id):
        project = read_project(project_id)
        if project.get("status") == "processing":
            raise HTTPException(
                status_code=409,
                detail="Нельзя изменить фотографии во время обработки проекта"
            )

        image_path = get_project_image_path(project, filename)
        previous_project = dict(project)
        previous_project["images"] = project["images"][:]
        project["images"] = [
            image for image in project["images"]
            if not (isinstance(image, dict) and image.get("filename") == filename)
        ]
        if project.get("status") in {"completed", "error"}:
            transition_processing_status(project, "waiting")
            clear_reconstruction_metadata(project)

        save_project(project)
        try:
            image_path.unlink()
        except OSError as error:
            project.clear()
            project.update(previous_project)
            try:
                save_project(project)
            except OSError:
                raise HTTPException(
                    status_code=500,
                    detail="Не удалось удалить фотографию и восстановить метаданные"
                ) from error
            raise HTTPException(
                status_code=500,
                detail="Не удалось удалить фотографию"
            ) from error

        return {
            "message": "Фотография удалена",
            "image_count": len(project["images"])
        }


@app.post(
    "/api/projects/{project_id}/prepare",
    response_model=ProjectValidationResponse,
    summary="Проверить проект перед реконструкцией",
    description=(
        "Проверяет метаданные, наличие и декодирование файлов. Проверка не "
        "запускает реконструкцию. Максимум декодирования — 50 мегапикселей "
        "на изображение; минимальный размер — 2×2 пикселя."
    ),
    responses={
        400: {"description": "Некорректный ID проекта."},
        404: {"description": "Проект не найден."},
        500: {"description": "Метаданные проекта повреждены или недоступны."}
    }
)
async def prepare_project(
    project_id: str = APIPath(..., description="32-символьный идентификатор проекта.")
):
    async with lock_project(project_id):
        project = read_project(project_id)
        validation = await run_in_threadpool(
            validate_project,
            project,
            get_project_path(project_id)
        )
        status = project.get("status", "waiting")
        return {
            "project_id": project_id,
            "status": status if isinstance(status, str) else "invalid",
            **validation
        }


@app.post(
    "/api/projects/{project_id}/reconstruction",
    status_code=202,
    summary="Запустить COLMAP-реконструкцию",
    description=(
        "Проверяет фотографии проекта и ставит поэтапную COLMAP-реконструкцию "
        "в фоновую очередь сервера."
    ),
    responses={
        400: {"description": "Проект или фотографии не готовы к реконструкции."},
        404: {"description": "Проект не найден."},
        409: {"description": "Реконструкция уже выполняется."},
        503: {"description": "COLMAP не настроен или недоступен."}
    }
)
async def start_project_reconstruction(
    project_id: str = APIPath(..., description="32-символьный идентификатор проекта.")
):
    async with lock_project(project_id):
        project = read_project(project_id)
        if project.get("status") == "processing":
            raise HTTPException(
                status_code=409,
                detail="Реконструкция этого проекта уже выполняется."
            )
        active_project_id = RECONSTRUCTION_MANAGER.active_project_id
        if active_project_id is not None:
            raise HTTPException(
                status_code=409,
                detail=(
                    "На сервере уже выполняется другая реконструкция."
                    if active_project_id != project_id
                    else "Реконструкция этого проекта уже выполняется."
                )
            )

        validation = await run_in_threadpool(
            validate_project,
            project,
            get_project_path(project_id)
        )
        if not validation["ready"]:
            errors = "; ".join(validation["errors"])
            raise HTTPException(
                status_code=400,
                detail=f"Проект не готов к реконструкции: {errors}"
            )

        try:
            executable = resolve_colmap_executable()
        except ColmapConfigurationError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

        if not RECONSTRUCTION_MANAGER.reserve(project_id):
            raise HTTPException(
                status_code=409,
                detail="На сервере уже выполняется другая реконструкция."
            )

        run_id = uuid.uuid4().hex
        try:
            transition_processing_status(project, "processing")
            project["processing_stage"] = "queued"
            project["processing_log_stage"] = None
            project["reconstruction_started_at"] = (
                project["processing_started_at"]
            )
            project["reconstruction_completed_at"] = None
            project["reconstruction_run_id"] = run_id
            project["model_available"] = False
            project["selected_sparse_model"] = None
            save_project(project)
        except Exception:
            RECONSTRUCTION_MANAGER.release_reservation(project_id)
            raise

        async def update_stage(stage: str) -> None:
            async with lock_project(project_id):
                current = read_project(project_id)
                if current.get("status") != "processing":
                    raise ReconstructionError(
                        "Статус проекта изменился во время реконструкции."
                    )
                current["processing_stage"] = stage
                current["processing_log_stage"] = stage
                save_project(current)

        async def complete_reconstruction(result: dict) -> None:
            async with lock_project(project_id):
                current = read_project(project_id)
                if current.get("status") != "processing":
                    raise ReconstructionError(
                        "Не удалось зафиксировать завершение реконструкции."
                    )
                if get_reconstruction_model_path(project_id) is None:
                    raise ReconstructionError(
                        "Итоговая PLY-модель отсутствует или пуста."
                    )
                transition_processing_status(current, "completed")
                current["processing_stage"] = "completed"
                current["reconstruction_completed_at"] = (
                    current["processing_completed_at"]
                )
                current["model_available"] = bool(result.get("model_available"))
                current["selected_sparse_model"] = result.get(
                    "selected_sparse_model"
                )
                save_project(current)

        async def fail_reconstruction(description: str) -> None:
            async with lock_project(project_id):
                current = read_project(project_id)
                if current.get("status") != "processing":
                    return
                transition_processing_status(
                    current,
                    "error",
                    description[:2000] or "Неизвестная ошибка реконструкции."
                )
                current["processing_stage"] = "error"
                current["reconstruction_completed_at"] = (
                    current["processing_completed_at"]
                )
                current["model_available"] = False
                current["selected_sparse_model"] = None
                save_project(current)

        pipeline = ColmapPipeline(
            executable,
            get_project_path(project_id),
            run_id,
            update_stage
        )
        try:
            RECONSTRUCTION_MANAGER.launch_reserved(
                project_id,
                pipeline.run(),
                complete_reconstruction,
                fail_reconstruction
            )
        except Exception as error:
            RECONSTRUCTION_MANAGER.release_reservation(project_id)
            await fail_reconstruction(
                f"Не удалось запустить фоновую задачу реконструкции: {error}"
            )
            raise HTTPException(
                status_code=500,
                detail="Не удалось поставить реконструкцию в очередь."
            ) from error

    return {
        "project_id": project_id,
        "status": "processing",
        "stage": "queued",
        "message": "Реконструкция поставлена в очередь."
    }


@app.get(
    "/api/projects/{project_id}/reconstruction",
    summary="Статус COLMAP-реконструкции",
    description="Возвращает стадию, состояние, итоговую модель и последние строки лога."
)
async def get_project_reconstruction_status(
    project_id: str = APIPath(..., description="32-символьный идентификатор проекта.")
):
    async with lock_project(project_id):
        project = read_project(project_id)
        project_path = get_project_path(project_id)
        model_path = get_reconstruction_model_path(project_id)
        model_available = (
            project.get("status") == "completed"
            and project.get("model_available") is True
            and model_path is not None
        )
        stage = project.get("processing_stage")
        log_stage = project.get("processing_log_stage")
        recent_logs = read_recent_logs(
            project_path,
            project.get("reconstruction_run_id"),
            log_stage if isinstance(log_stage, str) else stage
        )
        return {
            "project_id": project_id,
            "status": project.get("status", "waiting"),
            "stage": stage if isinstance(stage, str) else None,
            "processing_started_at": project.get("processing_started_at"),
            "processing_completed_at": project.get("processing_completed_at"),
            "processing_error": project.get("processing_error"),
            "model_available": model_available,
            "selected_sparse_model": project.get("selected_sparse_model"),
            "active": RECONSTRUCTION_MANAGER.active_project_id == project_id,
            "recent_logs": recent_logs
        }


@app.get(
    "/api/projects/{project_id}/model",
    response_class=FileResponse,
    summary="Получить PLY-модель проекта",
    description="Возвращает готовую PLY-модель по фиксированному пути проекта."
)
async def get_project_model(
    project_id: str = APIPath(..., description="32-символьный идентификатор проекта.")
):
    async with lock_project(project_id):
        project = read_project(project_id)
        model_path = get_reconstruction_model_path(project_id)
        if (
            project.get("status") != "completed"
            or project.get("model_available") is not True
            or model_path is None
        ):
            raise HTTPException(
                status_code=404,
                detail="Готовая 3D-модель для этого проекта пока отсутствует."
            )
        return FileResponse(model_path, media_type="application/octet-stream")


# --------------------------------------------------
# Создание проекта с фотографиями
# --------------------------------------------------

@app.post(
    "/api/projects",
    response_model=ProjectCreateResponse,
    summary="Создать проект",
    description=(
        "Создаёт проект с одной или несколькими фотографиями. "
        "Формы: JPG/JPEG, PNG и WEBP; максимум 50 МБ на файл, "
        "50 фотографий и 500 МиБ суммарно на запрос."
    ),
    responses={
        400: {"description": "Пустое название, список файлов или файл."},
        413: {"description": "Превышен лимит размера файла, запроса или числа фотографий."},
        500: {"description": "Не удалось создать проект или сохранить файлы."}
    }
)
async def create_project(
    name: str = Form(..., description="Название проекта, от 1 до 80 символов."),
    files: list[UploadFile] = File(
        ...,
        description="Одна или несколько фотографий JPG, PNG или WEBP."
    )
):
    name = name.strip()

    if not name:
        raise HTTPException(
            status_code=400,
            detail="Введите название проекта"
        )

    if len(name) > 80:
        raise HTTPException(
            status_code=400,
            detail="Название проекта не должно превышать 80 символов"
        )

    if not files:
        raise HTTPException(
            status_code=400,
            detail="Добавьте хотя бы одну фотографию"
        )

    project_id = uuid.uuid4().hex
    project_path = PROJECTS_DIR / project_id

    images_path = project_path / "images"
    project_created = False
    try:
        images_path.mkdir(parents=True, exist_ok=False)
        project_created = True
        saved_images = await save_images(project_id, files)

        if not saved_images:
            raise HTTPException(
                status_code=400,
                detail="Не удалось сохранить фотографии"
            )

        project = {
            "id": project_id,
            "name": name,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "status": "waiting",
            "processing_started_at": None,
            "processing_completed_at": None,
            "processing_error": None,
            "processing_stage": None,
            "processing_log_stage": None,
            "reconstruction_started_at": None,
            "reconstruction_completed_at": None,
            "reconstruction_run_id": None,
            "model_available": False,
            "selected_sparse_model": None,
            "images": saved_images
        }

        save_project(project)

        return {
            "message": "Проект успешно создан",
            "project": {
                "id": project["id"],
                "name": project["name"],
                "image_count": len(project["images"])
            }
        }

    except BaseException:
        if project_created:
            try:
                shutil.rmtree(project_path)
            except FileNotFoundError:
                pass
            except OSError as cleanup_error:
                raise HTTPException(
                    status_code=500,
                    detail="Не удалось завершить очистку незавершённого проекта"
                ) from cleanup_error
        raise


# --------------------------------------------------
# Добавление фотографий в существующий проект
# --------------------------------------------------

@app.post(
    "/api/projects/{project_id}/images",
    response_model=ImageUploadResponse,
    summary="Добавить фотографии",
    description=(
        "Добавляет фотографии к существующему проекту. "
        "Формы: JPG/JPEG, PNG и WEBP; максимум 50 МБ на файл, "
        "50 фотографий и 500 МиБ суммарно на запрос."
    ),
    responses={
        400: {"description": "Пустой список или неподдерживаемый/пустой файл."},
        404: {"description": "Проект не найден."},
        409: {"description": "Нельзя менять фотографии во время обработки."},
        413: {"description": "Превышен лимит размера файла, запроса или числа фотографий."},
        500: {"description": "Не удалось сохранить файлы или метаданные."}
    }
)
async def add_project_images(
    project_id: str = APIPath(..., description="32-символьный идентификатор проекта."),
    files: list[UploadFile] = File(
        ...,
        description="Одна или несколько фотографий JPG, PNG или WEBP."
    )
):
    if not files:
        raise HTTPException(
            status_code=400,
            detail="Выберите фотографии"
        )

    async with lock_project(project_id):
        project = read_project(project_id)

        if project.get("status") == "processing":
            raise HTTPException(
                status_code=409,
                detail="Нельзя изменить фотографии во время обработки проекта"
            )

        saved_images = await save_images(project_id, files)

        if not saved_images:
            raise HTTPException(
                status_code=400,
                detail="Не удалось сохранить фотографии"
            )

        project["images"].extend(saved_images)
        if project.get("status") in {"completed", "error"}:
            transition_processing_status(project, "waiting")
            clear_reconstruction_metadata(project)

        try:
            save_project(project)
        except BaseException:
            project["images"] = project["images"][:-len(saved_images)]
            for image in saved_images:
                (get_images_path(project_id) / image["filename"]).unlink(missing_ok=True)
            raise

        return {
            "message": "Фотографии успешно добавлены",
            "added": len(saved_images),
            "total": len(project["images"])
        }
