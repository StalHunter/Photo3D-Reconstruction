import json
import re
import shutil
from pathlib import Path


PROJECT_ID_PATTERN = re.compile(r"[a-f0-9]{32}")


def get_server_statistics(projects_dir: Path) -> dict:
    project_count = 0
    image_count = 0
    storage_bytes = 0
    processing_projects = 0

    try:
        project_dirs = list(projects_dir.iterdir())
    except OSError:
        project_dirs = []

    for project_dir in project_dirs:
        if (
            not project_dir.is_dir()
            or project_dir.is_symlink()
            or project_dir.resolve().parent != projects_dir.resolve()
            or not PROJECT_ID_PATTERN.fullmatch(project_dir.name)
        ):
            continue

        metadata_path = project_dir / "project.json"
        try:
            with metadata_path.open("r", encoding="utf-8") as file:
                project = json.load(file)
        except (OSError, json.JSONDecodeError):
            continue

        if not isinstance(project, dict) or project.get("id") != project_dir.name:
            continue

        images = project.get("images", [])
        if not isinstance(images, list):
            images = []

        project_count += 1
        image_count += len(images)
        if project.get("status", "waiting") == "processing":
            processing_projects += 1

        images_dir = project_dir / "images"
        if images_dir.is_symlink() or (
            images_dir.exists()
            and images_dir.resolve().parent != project_dir.resolve()
        ):
            continue

        for image in images:
            if not isinstance(image, dict):
                continue
            filename = image.get("filename")
            if (
                not isinstance(filename, str)
                or not filename
                or Path(filename).name != filename
                or "/" in filename
                or "\\" in filename
            ):
                continue
            image_path = images_dir / filename
            try:
                if (
                    not image_path.is_symlink()
                    and image_path.is_file()
                    and image_path.resolve().parent == images_dir.resolve()
                ):
                    storage_bytes += image_path.stat().st_size
            except OSError:
                continue

    try:
        available_disk_bytes = shutil.disk_usage(projects_dir).free
    except OSError:
        available_disk_bytes = None

    return {
        "status": "online",
        "project_count": project_count,
        "image_count": image_count,
        "storage_bytes": storage_bytes,
        "available_disk_bytes": available_disk_bytes,
        "processing_project_count": processing_projects
    }
