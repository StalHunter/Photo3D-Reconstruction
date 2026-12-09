import logging
import re
import time

from pathlib import Path


logger = logging.getLogger(__name__)

_PROJECT_ID_PATTERN = re.compile(r"[a-f0-9]{32}")
_PROJECT_TEMP_PATTERN = re.compile(r"\.project-[a-f0-9]{32}\.tmp")
_UPLOAD_TEMP_PATTERN = re.compile(r"\.upload-[a-f0-9]{32}\.tmp")


def cleanup_stale_temporary_files(
    projects_dir: Path,
    older_than_hours: int,
    now: float | None = None
) -> int:
    if older_than_hours <= 0:
        raise ValueError("Возраст временных файлов должен быть положительным")

    cutoff = (time.time() if now is None else now) - older_than_hours * 60 * 60
    removed_count = 0

    try:
        project_dirs = list(projects_dir.iterdir())
    except OSError:
        logger.warning(
            "Не удалось просмотреть каталог проектов для очистки временных файлов: %s",
            projects_dir,
            exc_info=True
        )
        return 0

    for project_dir in project_dirs:
        if (
            not _PROJECT_ID_PATTERN.fullmatch(project_dir.name)
            or project_dir.is_symlink()
            or not project_dir.is_dir()
        ):
            continue

        for directory, pattern in (
            (project_dir, _PROJECT_TEMP_PATTERN),
            (project_dir / "images", _UPLOAD_TEMP_PATTERN)
        ):
            if directory.is_symlink() or not directory.is_dir():
                continue

            try:
                temporary_files = list(directory.iterdir())
            except OSError:
                logger.warning(
                    "Не удалось просмотреть каталог временных файлов: %s",
                    directory,
                    exc_info=True
                )
                continue

            for temporary_file in temporary_files:
                if (
                    not pattern.fullmatch(temporary_file.name)
                    or temporary_file.is_symlink()
                    or not temporary_file.is_file()
                ):
                    continue

                try:
                    if temporary_file.stat().st_mtime > cutoff:
                        continue
                    temporary_file.unlink()
                    removed_count += 1
                except FileNotFoundError:
                    continue
                except OSError:
                    logger.warning(
                        "Не удалось удалить устаревший временный файл: %s",
                        temporary_file,
                        exc_info=True
                    )

    return removed_count
