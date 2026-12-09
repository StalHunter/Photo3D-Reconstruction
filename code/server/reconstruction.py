import asyncio
import logging
import os
import shutil
import subprocess
import threading
import uuid

from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable


logger = logging.getLogger(__name__)
WINDOWS = os.name == "nt"

RECONSTRUCTION_STAGES = (
    "feature_extraction",
    "feature_matching",
    "sparse_reconstruction",
    "image_undistortion",
    "patch_match_stereo",
    "stereo_fusion",
    "poisson_meshing"
)

STAGE_LOG_NAMES = {
    "feature_extraction": "feature_extraction.log",
    "feature_matching": "feature_matching.log",
    "sparse_reconstruction": "sparse_reconstruction.log",
    "image_undistortion": "image_undistortion.log",
    "patch_match_stereo": "patch_match_stereo.log",
    "stereo_fusion": "stereo_fusion.log",
    "poisson_meshing": "poisson_meshing.log"
}


class ReconstructionError(RuntimeError):
    pass


class ColmapConfigurationError(ReconstructionError):
    pass


@dataclass(frozen=True)
class SparseModelSelection:
    directory: str
    registered_images: int
    points: int

    def as_dict(self) -> dict:
        return {
            "directory": self.directory,
            "registered_images": self.registered_images,
            "points": self.points
        }


def resolve_colmap_executable(value: str | None = None) -> str:
    configured = value if value is not None else os.environ.get("COLMAP_EXECUTABLE")
    if not isinstance(configured, str) or not configured.strip():
        raise ColmapConfigurationError(
            "COLMAP не настроен. Укажите путь к colmap.exe или COLMAP.bat "
            "в переменной окружения COLMAP_EXECUTABLE."
        )

    configured = configured.strip().strip('"')
    located = shutil.which(configured)
    if located:
        return str(Path(located).resolve())

    executable_path = Path(configured).expanduser()
    if executable_path.is_file():
        return str(executable_path.resolve())

    raise ColmapConfigurationError(
        "Не удалось найти COLMAP_EXECUTABLE. Проверьте путь к colmap.exe "
        "или COLMAP.bat."
    )


def build_colmap_command(executable: str, arguments: list[str]) -> list[str]:
    suffix = Path(executable).suffix.lower()
    if WINDOWS and suffix in {".bat", ".cmd"}:
        command_line = subprocess.list2cmdline([executable, *arguments])
        return [
            os.environ.get("COMSPEC", "cmd.exe"),
            "/d",
            "/s",
            "/c",
            command_line
        ]
    return [executable, *arguments]


def _read_binary_count(path: Path) -> int:
    try:
        with path.open("rb") as file:
            data = file.read(8)
    except OSError as error:
        raise ReconstructionError(
            f"Не удалось прочитать файл модели COLMAP: {path.name}"
        ) from error
    if len(data) != 8:
        raise ReconstructionError(
            f"Некорректный бинарный файл модели COLMAP: {path.name}"
        )
    return int.from_bytes(data, byteorder="little", signed=False)


def select_sparse_model(sparse_directory: Path) -> SparseModelSelection:
    candidates = []
    try:
        directories = sorted(sparse_directory.iterdir(), key=lambda path: path.name)
    except OSError as error:
        raise ReconstructionError(
            "COLMAP не создал каталог разреженной реконструкции."
        ) from error

    for model_directory in directories:
        if (
            model_directory.is_symlink()
            or not model_directory.is_dir()
            or any(
                not (model_directory / filename).is_file()
                or (model_directory / filename).is_symlink()
                for filename in ("cameras.bin", "images.bin", "points3D.bin")
            )
        ):
            continue

        try:
            registered_images = _read_binary_count(model_directory / "images.bin")
            points = _read_binary_count(model_directory / "points3D.bin")
        except ReconstructionError:
            logger.warning("Пропускается повреждённая sparse-модель %s", model_directory)
            continue
        candidates.append(SparseModelSelection(
            directory=model_directory.name,
            registered_images=registered_images,
            points=points
        ))

    usable = [
        candidate
        for candidate in candidates
        if candidate.registered_images >= 2 and candidate.points > 0
    ]
    if not usable:
        raise ReconstructionError(
            "COLMAP не создал пригодную разреженную модель: требуется не менее "
            "двух зарегистрированных фотографий и хотя бы одна 3D-точка."
        )

    selected = max(
        usable,
        key=lambda candidate: (
            candidate.registered_images,
            candidate.points,
            candidate.directory
        )
    )
    logger.info(
        "Для dense-реконструкции выбрана sparse-модель %s: %s фото, %s точек",
        selected.directory,
        selected.registered_images,
        selected.points
    )
    return selected


def _safe_prepare_workspace(project_path: Path, run_id: str) -> tuple[Path, Path, Path]:
    reconstruction_directory = project_path / "reconstruction"
    if reconstruction_directory.is_symlink():
        raise ReconstructionError("Каталог реконструкции не должен быть ссылкой.")
    reconstruction_directory.mkdir(parents=True, exist_ok=True)
    if reconstruction_directory.resolve().parent != project_path.resolve():
        raise ReconstructionError("Некорректный каталог реконструкции проекта.")

    for name in ("database.db", "sparse", "dense"):
        output_path = reconstruction_directory / name
        if output_path.is_symlink():
            raise ReconstructionError(
                f"Небезопасный путь вывода реконструкции: {name}"
            )
        if (
            output_path.exists()
            and output_path.resolve().parent != reconstruction_directory.resolve()
        ):
            raise ReconstructionError(
                f"Путь вывода реконструкции выходит за пределы проекта: {name}"
            )
        if output_path.is_dir():
            shutil.rmtree(output_path)
        elif output_path.exists():
            output_path.unlink()

    logs_directory = reconstruction_directory / "logs"
    if logs_directory.is_symlink():
        raise ReconstructionError("Каталог логов реконструкции не должен быть ссылкой.")
    if logs_directory.exists() and logs_directory.resolve().parent != reconstruction_directory.resolve():
        raise ReconstructionError("Каталог логов выходит за пределы реконструкции.")
    logs_directory.mkdir(exist_ok=True)
    run_logs_directory = logs_directory / run_id
    if (
        run_logs_directory.exists()
        and run_logs_directory.resolve().parent != logs_directory.resolve()
    ):
        raise ReconstructionError("Каталог журнала выходит за пределы реконструкции.")
    run_logs_directory.mkdir(exist_ok=False)

    images_directory = project_path / "images"
    if (
        images_directory.is_symlink()
        or not images_directory.is_dir()
        or images_directory.resolve().parent != project_path.resolve()
    ):
        raise ReconstructionError("Каталог исходных фотографий недоступен.")

    return reconstruction_directory, run_logs_directory, images_directory


async def run_colmap_stage(
    executable: str,
    stage: str,
    arguments: list[str],
    working_directory: Path,
    log_path: Path
) -> None:
    command = build_colmap_command(executable, arguments)
    logger.info("Запуск этапа COLMAP %s", stage)
    with log_path.open("ab") as log_file:
        log_file.write(
            ("Команда: " + subprocess.list2cmdline(command) + "\n").encode(
                "utf-8",
                errors="replace"
            )
        )
        log_file.flush()
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=str(working_directory),
                stdout=log_file,
                stderr=subprocess.STDOUT
            )
        except (OSError, ValueError) as error:
            log_file.write(
                f"Не удалось запустить процесс: {error}\n".encode(
                    "utf-8",
                    errors="replace"
                )
            )
            raise ReconstructionError(
                f"Не удалось запустить COLMAP на этапе «{stage}»: {error}"
            ) from error

        try:
            exit_code = await process.wait()
        except asyncio.CancelledError:
            if process.returncode is None:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(process.wait(), timeout=10)
                except asyncio.TimeoutError:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                    await process.wait()
            raise

        log_file.write(f"\nCOLMAP завершился с кодом {exit_code}.\n".encode("utf-8"))
        log_file.flush()

    if exit_code != 0:
        raise ReconstructionError(
            f"Этап COLMAP «{stage}» завершился с кодом {exit_code}. "
            "Подробности доступны в журнале этапа."
        )


class ColmapPipeline:
    def __init__(
        self,
        executable: str,
        project_path: Path,
        run_id: str,
        stage_callback: Callable[[str], Awaitable[None]]
    ):
        self.executable = executable
        self.project_path = project_path
        self.run_id = run_id
        self.stage_callback = stage_callback

    async def _run_stage(
        self,
        stage: str,
        arguments: list[str],
        reconstruction_directory: Path,
        logs_directory: Path
    ) -> None:
        await self.stage_callback(stage)
        await run_colmap_stage(
            self.executable,
            stage,
            arguments,
            self.project_path,
            logs_directory / STAGE_LOG_NAMES[stage]
        )

    async def run(self) -> dict:
        reconstruction_directory, logs_directory, images_directory = (
            _safe_prepare_workspace(self.project_path, self.run_id)
        )
        database_path = reconstruction_directory / "database.db"
        sparse_directory = reconstruction_directory / "sparse"
        dense_directory = reconstruction_directory / "dense"
        fused_path = dense_directory / "fused.ply"
        model_path = dense_directory / "meshed-poisson.ply"

        await self._run_stage(
            "feature_extraction",
            [
                "feature_extractor",
                "--database_path", str(database_path),
                "--image_path", str(images_directory)
            ],
            reconstruction_directory,
            logs_directory
        )
        if not database_path.is_file() or database_path.stat().st_size == 0:
            raise ReconstructionError(
                "COLMAP не создал базу данных после извлечения признаков."
            )

        await self._run_stage(
            "feature_matching",
            ["exhaustive_matcher", "--database_path", str(database_path)],
            reconstruction_directory,
            logs_directory
        )

        sparse_directory.mkdir()
        await self._run_stage(
            "sparse_reconstruction",
            [
                "mapper",
                "--database_path", str(database_path),
                "--image_path", str(images_directory),
                "--output_path", str(sparse_directory)
            ],
            reconstruction_directory,
            logs_directory
        )
        selection = select_sparse_model(sparse_directory)
        selection_log = logs_directory / "sparse_model_selection.log"
        selection_log.write_text(
            f"Выбрана модель {selection.directory}: "
            f"{selection.registered_images} зарегистрированных фотографий, "
            f"{selection.points} 3D-точек.\n",
            encoding="utf-8"
        )

        dense_directory.mkdir()
        selected_model_path = sparse_directory / selection.directory
        await self._run_stage(
            "image_undistortion",
            [
                "image_undistorter",
                "--image_path", str(images_directory),
                "--input_path", str(selected_model_path),
                "--output_path", str(dense_directory),
                "--output_type", "COLMAP"
            ],
            reconstruction_directory,
            logs_directory
        )
        if (
            not (dense_directory / "images").is_dir()
            or not (dense_directory / "sparse").is_dir()
        ):
            raise ReconstructionError(
                "Image undistortion не создал каталоги dense/images и dense/sparse."
            )

        await self._run_stage(
            "patch_match_stereo",
            [
                "patch_match_stereo",
                "--workspace_path", str(dense_directory),
                "--workspace_format", "COLMAP",
                "--PatchMatchStereo.geom_consistency", "true"
            ],
            reconstruction_directory,
            logs_directory
        )
        depth_maps = dense_directory / "stereo" / "depth_maps"
        if (
            not depth_maps.is_dir()
            or not any(path.is_file() for path in depth_maps.iterdir())
        ):
            raise ReconstructionError(
                "Patch Match Stereo не создал карты глубины."
            )

        await self._run_stage(
            "stereo_fusion",
            [
                "stereo_fusion",
                "--workspace_path", str(dense_directory),
                "--workspace_format", "COLMAP",
                "--input_type", "geometric",
                "--output_path", str(fused_path)
            ],
            reconstruction_directory,
            logs_directory
        )
        if not fused_path.is_file() or fused_path.stat().st_size == 0:
            raise ReconstructionError(
                "Stereo Fusion не создал непустую fused point cloud."
            )

        await self._run_stage(
            "poisson_meshing",
            [
                "poisson_mesher",
                "--input_path", str(fused_path),
                "--output_path", str(model_path)
            ],
            reconstruction_directory,
            logs_directory
        )
        if not model_path.is_file() or model_path.stat().st_size == 0:
            raise ReconstructionError(
                "Poisson meshing не создал итоговый PLY-файл."
            )

        return {
            "model_available": True,
            "selected_sparse_model": selection.as_dict()
        }


class ReconstructionManager:
    def __init__(self):
        self._guard = threading.Lock()
        self._active_project_id: str | None = None
        self._task: asyncio.Task | None = None

    def reserve(self, project_id: str) -> bool:
        with self._guard:
            if self._active_project_id is not None:
                return False
            self._active_project_id = project_id
            return True

    def launch_reserved(
        self,
        project_id: str,
        worker: Awaitable,
        on_complete: Callable[[dict], Awaitable[None]],
        on_error: Callable[[str], Awaitable[None]]
    ) -> None:
        with self._guard:
            if self._active_project_id != project_id:
                raise RuntimeError("Реконструкция не была зарезервирована.")
            if self._task is not None:
                raise RuntimeError("Фоновая задача реконструкции уже существует.")
            try:
                self._task = asyncio.create_task(
                    self._run_worker(project_id, worker, on_complete, on_error)
                )
            except BaseException:
                self._active_project_id = None
                raise

    def release_reservation(self, project_id: str) -> None:
        with self._guard:
            if self._active_project_id == project_id and self._task is None:
                self._active_project_id = None

    @property
    def active_project_id(self) -> str | None:
        with self._guard:
            return self._active_project_id

    async def _run_worker(
        self,
        project_id: str,
        worker: Awaitable,
        on_complete: Callable[[dict], Awaitable[None]],
        on_error: Callable[[str], Awaitable[None]]
    ) -> None:
        try:
            result = await worker
            await on_complete(result)
        except asyncio.CancelledError:
            try:
                await on_error(
                    "Реконструкция остановлена при завершении работы сервера."
                )
            except Exception:
                logger.exception(
                    "Не удалось обновить статус отменённой реконструкции проекта %s",
                    project_id
                )
            raise
        except Exception as error:
            logger.exception("Ошибка реконструкции проекта %s", project_id)
            try:
                await on_error(str(error) or "Неизвестная ошибка реконструкции.")
            except Exception:
                logger.exception(
                    "Не удалось сохранить ошибку реконструкции проекта %s",
                    project_id
                )
        finally:
            with self._guard:
                if self._active_project_id == project_id:
                    self._active_project_id = None
                    self._task = None

    async def shutdown(self) -> None:
        with self._guard:
            task = self._task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def read_recent_logs(
    project_path: Path,
    run_id: object,
    stage: object,
    max_bytes: int = 12 * 1024
) -> list[str]:
    if (
        not isinstance(run_id, str)
        or len(run_id) != 32
        or any(character not in "0123456789abcdef" for character in run_id)
        or not isinstance(stage, str)
        or stage not in STAGE_LOG_NAMES
    ):
        return []

    reconstruction_directory = project_path / "reconstruction"
    logs_directory = reconstruction_directory / "logs"
    run_logs_directory = logs_directory / run_id
    log_path = run_logs_directory / STAGE_LOG_NAMES[stage]
    if (
        reconstruction_directory.is_symlink()
        or logs_directory.is_symlink()
        or run_logs_directory.is_symlink()
        or log_path.is_symlink()
        or not log_path.is_file()
        or reconstruction_directory.resolve().parent != project_path.resolve()
        or reconstruction_directory.resolve().parent != project_path.resolve()
        or logs_directory.resolve().parent != reconstruction_directory.resolve()
        or run_logs_directory.resolve().parent != logs_directory.resolve()
        or log_path.resolve().parent != run_logs_directory.resolve()
    ):
        return []

    try:
        with log_path.open("rb") as log_file:
            log_file.seek(0, os.SEEK_END)
            size = log_file.tell()
            log_file.seek(max(0, size - max_bytes))
            content = log_file.read(max_bytes).decode("utf-8", errors="replace")
    except OSError:
        logger.warning("Не удалось прочитать журнал этапа реконструкции", exc_info=True)
        return []
    return content.splitlines()[-40:]


__all__ = [
    "ColmapConfigurationError",
    "ColmapPipeline",
    "RECONSTRUCTION_STAGES",
    "ReconstructionError",
    "ReconstructionManager",
    "build_colmap_command",
    "read_recent_logs",
    "resolve_colmap_executable",
    "run_colmap_stage",
    "select_sparse_model"
]
