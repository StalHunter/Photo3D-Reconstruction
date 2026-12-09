import asyncio
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from PIL import Image
from starlette.datastructures import Headers

import main
from processing import transition_processing_status, validate_processing_metadata


def make_upload(filename: str, content: bytes) -> main.UploadFile:
    return main.UploadFile(
        filename=filename,
        file=io.BytesIO(content),
        headers=Headers({"content-type": "application/octet-stream"})
    )


def make_image_bytes(image_format: str = "JPEG", size=(8, 8)) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", size, color=(30, 80, 120)).save(output, format=image_format)
    return output.getvalue()


class ServerFeatureTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.projects_dir = self.root / "projects"
        self.projects_dir.mkdir()
        self.projects_patch = patch.object(main, "PROJECTS_DIR", self.projects_dir)
        self.projects_patch.start()
        self.addCleanup(self.projects_patch.stop)
        self.addCleanup(self.temp_dir.cleanup)

    async def create_project(self, files=None):
        return await main.create_project(
            name="Тестовый проект",
            files=files or [
                make_upload("front.jpg", make_image_bytes("JPEG")),
                make_upload("side.png", make_image_bytes("PNG"))
            ]
        )

    def project_path(self, project_id):
        return self.projects_dir / project_id

    async def test_project_rename_and_delete_photo_keep_metadata_consistent(self):
        created = await self.create_project()
        project_id = created["project"]["id"]

        for invalid_name in ("   ", "a" * 81):
            with self.subTest(name_length=len(invalid_name)):
                with self.assertRaises(HTTPException) as raised:
                    await main.rename_project(
                        project_id,
                        main.ProjectRename(name=invalid_name)
                    )
                self.assertEqual(raised.exception.status_code, 400)

        renamed = await main.rename_project(
            project_id,
            main.ProjectRename(name="  Новое имя  ")
        )
        self.assertEqual(renamed["project"]["name"], "Новое имя")

        filename = renamed["project"]["images"][0]["filename"]
        result = await main.delete_project_image(project_id, filename)
        project = main.read_project(project_id)
        self.assertEqual(result["image_count"], 1)
        self.assertEqual(len(project["images"]), 1)
        self.assertFalse((self.project_path(project_id) / "images" / filename).exists())
        self.assertEqual((await main.get_projects())["projects"][0]["image_count"], 1)

    async def test_delete_project_removes_only_its_directory(self):
        created = await self.create_project()
        project_id = created["project"]["id"]
        unrelated = self.root / "unrelated.txt"
        unrelated.write_text("keep", encoding="utf-8")

        result = await main.delete_project(project_id)
        self.assertEqual(result["message"], "Проект удалён")
        self.assertFalse(self.project_path(project_id).exists())
        self.assertEqual(unrelated.read_text(encoding="utf-8"), "keep")

    async def test_project_delete_failure_preserves_project(self):
        created = await self.create_project()
        project_id = created["project"]["id"]

        with patch("main.shutil.rmtree", side_effect=OSError("access denied")):
            with self.assertRaises(HTTPException) as raised:
                await main.delete_project(project_id)

        self.assertEqual(raised.exception.status_code, 500)
        self.assertTrue(self.project_path(project_id).is_dir())

    async def test_photo_delete_failure_restores_metadata(self):
        created = await self.create_project()
        project_id = created["project"]["id"]
        project = main.read_project(project_id)
        filename = project["images"][0]["filename"]
        image_path = self.project_path(project_id) / "images" / filename
        metadata_path = self.project_path(project_id) / "project.json"
        original_metadata = metadata_path.read_bytes()
        original_unlink = Path.unlink

        def fail_targeted_image(path, *args, **kwargs):
            if path == image_path:
                raise OSError("access denied")
            return original_unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", fail_targeted_image):
            with self.assertRaises(HTTPException) as raised:
                await main.delete_project_image(project_id, filename)

        self.assertEqual(raised.exception.status_code, 500)
        self.assertTrue(image_path.is_file())
        self.assertEqual(metadata_path.read_bytes(), original_metadata)

    async def test_project_cannot_be_deleted_while_processing(self):
        created = await self.create_project()
        project_id = created["project"]["id"]
        project = main.read_project(project_id)
        transition_processing_status(project, "processing")
        main.save_project(project)

        with self.assertRaises(HTTPException) as raised:
            await main.delete_project(project_id)
        self.assertEqual(raised.exception.status_code, 409)
        self.assertTrue(self.project_path(project_id).is_dir())

    async def test_missing_projects_and_photos_are_reported(self):
        missing_id = "0" * 32
        with self.assertRaises(HTTPException) as missing_project:
            main.read_project(missing_id)
        self.assertEqual(missing_project.exception.status_code, 404)

        created = await self.create_project()
        project_id = created["project"]["id"]
        with self.assertRaises(HTTPException) as missing_photo:
            await main.get_project_image(project_id, "missing.jpg")
        self.assertEqual(missing_photo.exception.status_code, 404)
        with self.assertRaises(HTTPException) as delete_missing:
            await main.delete_project_image(project_id, "missing.jpg")
        self.assertEqual(delete_missing.exception.status_code, 404)

    async def test_image_route_returns_correct_type_and_rejects_bad_paths(self):
        created = await self.create_project()
        project_id = created["project"]["id"]
        metadata = main.read_project(project_id)
        filename = next(
            item["filename"] for item in metadata["images"]
            if item["filename"].endswith(".png")
        )

        response = await main.get_project_image(project_id, filename)
        self.assertEqual(response.media_type, "image/png")
        body = b"".join([chunk async for chunk in response.body_iterator])
        self.assertEqual(body, make_image_bytes("PNG"))

        for invalid_filename in ("../project.json", "..\\project.json", ""):
            with self.subTest(filename=invalid_filename):
                with self.assertRaises(HTTPException) as raised:
                    await main.get_project_image(project_id, invalid_filename)
                self.assertEqual(raised.exception.status_code, 400)

        with self.assertRaises(HTTPException) as invalid_project:
            await main.get_project_image("../" + project_id, filename)
        self.assertEqual(invalid_project.exception.status_code, 400)

    async def test_photo_deletion_waits_until_image_stream_finishes(self):
        created = await self.create_project()
        project_id = created["project"]["id"]
        project = main.read_project(project_id)
        filename = project["images"][0]["filename"]

        response = await main.get_project_image(project_id, filename)
        delete_task = asyncio.create_task(
            main.delete_project_image(project_id, filename)
        )
        await asyncio.sleep(0)
        self.assertFalse(delete_task.done())

        body = b"".join([chunk async for chunk in response.body_iterator])
        deleted = await delete_task

        self.assertTrue(body)
        self.assertEqual(deleted["image_count"], 1)

    async def test_duplicate_filenames_are_preserved_with_unique_storage_names(self):
        created = await self.create_project([
            make_upload("same.jpg", b"first"),
            make_upload("same.jpg", b"second")
        ])
        project = main.read_project(created["project"]["id"])

        self.assertEqual(len(project["images"]), 2)
        filenames = [image["filename"] for image in project["images"]]
        self.assertEqual(len(set(filenames)), 2)
        self.assertEqual(
            sorted((self.project_path(project["id"]) / "images" / name).read_bytes()
                   for name in filenames),
            [b"first", b"second"]
        )

    async def test_empty_project_creation_is_rejected_without_creating_data(self):
        with self.assertRaises(HTTPException) as raised:
            await main.create_project(name="Пустой", files=[])

        self.assertEqual(raised.exception.status_code, 400)
        self.assertEqual(list(self.projects_dir.iterdir()), [])

    async def test_prepare_reports_empty_valid_missing_and_unsupported_images(self):
        empty_id = "a" * 32
        empty_path = self.project_path(empty_id)
        (empty_path / "images").mkdir(parents=True)
        empty_project = {
            "id": empty_id,
            "name": "Пустой",
            "created_at": "2026-01-01T00:00:00",
            "status": "waiting",
            "images": []
        }
        main.save_project(empty_project)
        empty_validation = await main.prepare_project(empty_id)
        self.assertFalse(empty_validation["ready"])
        self.assertIn("В проекте нет фотографий", empty_validation["errors"])

        created = await self.create_project([
            make_upload("photo.jpg", make_image_bytes("JPEG"))
        ])
        project_id = created["project"]["id"]
        valid = await main.prepare_project(project_id)
        self.assertTrue(valid["ready"])
        self.assertTrue(valid["warnings"])
        self.assertEqual(valid["total_image_count"], 1)
        self.assertEqual(valid["valid_image_count"], 1)
        self.assertEqual(valid["invalid_image_count"], 0)

        project = main.read_project(project_id)
        existing_filename = project["images"][0]["filename"]
        (self.project_path(project_id) / "images" / existing_filename).unlink()
        missing = await main.prepare_project(project_id)
        self.assertFalse(missing["ready"])
        self.assertTrue(any("отсутствует" in item for item in missing["errors"]))

        project["images"][0]["filename"] = "photo.gif"
        main.save_project(project)
        unsupported = await main.prepare_project(project_id)
        self.assertFalse(unsupported["ready"])
        self.assertTrue(any("Неподдерживаемый формат" in item for item in unsupported["errors"]))

    async def test_prepare_detects_corrupt_images_and_reports_counts(self):
        created = await self.create_project([
            make_upload("valid.jpg", make_image_bytes("JPEG")),
            make_upload("broken.png", b"not an image")
        ])

        validation = await main.prepare_project(created["project"]["id"])

        self.assertFalse(validation["ready"])
        self.assertEqual(validation["total_image_count"], 2)
        self.assertEqual(validation["valid_image_count"], 1)
        self.assertEqual(validation["invalid_image_count"], 1)
        self.assertTrue(any("повреждено" in item for item in validation["errors"]))

    async def test_prepare_rejects_mismatched_and_too_small_images(self):
        created = await self.create_project([
            make_upload("mismatch.jpg", make_image_bytes("PNG")),
            make_upload("tiny.png", make_image_bytes("PNG", size=(1, 1)))
        ])

        validation = await main.prepare_project(created["project"]["id"])

        self.assertFalse(validation["ready"])
        self.assertEqual(validation["valid_image_count"], 0)
        self.assertEqual(validation["invalid_image_count"], 2)
        self.assertTrue(any("не соответствует расширению" in item for item in validation["errors"]))
        self.assertTrue(any("слишком маленькое" in item for item in validation["errors"]))

    async def test_prepare_obeys_configured_pixel_limit(self):
        created = await self.create_project([
            make_upload("photo.jpg", make_image_bytes("JPEG", size=(8, 8)))
        ])

        with patch("processing.MAX_IMAGE_PIXELS", 32):
            validation = await main.prepare_project(created["project"]["id"])

        self.assertFalse(validation["ready"])
        self.assertEqual(validation["valid_image_count"], 0)
        self.assertEqual(validation["invalid_image_count"], 1)
        self.assertTrue(any("безопасный предел" in item for item in validation["errors"]))

    async def test_prepare_reports_unhashable_processing_status(self):
        created = await self.create_project([
            make_upload("valid.jpg", make_image_bytes("JPEG"))
        ])
        project = main.read_project(created["project"]["id"])
        project["status"] = ["invalid"]
        main.save_project(project)

        validation = await main.prepare_project(created["project"]["id"])

        self.assertEqual(validation["status"], "invalid")
        self.assertFalse(validation["ready"])
        self.assertTrue(any("Недопустимый статус" in item for item in validation["errors"]))

    async def test_add_rolls_back_files_when_metadata_save_fails(self):
        created = await self.create_project()
        project_id = created["project"]["id"]
        project_path = self.project_path(project_id)
        metadata_path = project_path / "project.json"
        original_metadata = metadata_path.read_bytes()

        with patch.object(main, "save_project", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                await main.add_project_images(
                    project_id,
                    [make_upload("extra.jpg", b"new data")]
                )

        self.assertEqual(metadata_path.read_bytes(), original_metadata)
        self.assertEqual(len(list((project_path / "images").iterdir())), 2)

    async def test_legacy_projects_default_to_waiting_without_rewriting(self):
        project_id = "b" * 32
        project_path = self.project_path(project_id)
        (project_path / "images").mkdir(parents=True)
        metadata_path = project_path / "project.json"
        metadata_path.write_text(json.dumps({
            "id": project_id,
            "name": "Старый проект",
            "created_at": "2026-01-01T00:00:00",
            "status": "waiting",
            "images": []
        }), encoding="utf-8")
        original_metadata = metadata_path.read_bytes()

        project = main.read_project(project_id)
        self.assertEqual(project["status"], "waiting")
        self.assertIsNone(project["processing_started_at"])
        self.assertEqual(metadata_path.read_bytes(), original_metadata)

    async def test_project_id_mismatch_in_metadata_cannot_redirect_file_operations(self):
        created = await self.create_project()
        project_id = created["project"]["id"]
        metadata_path = self.project_path(project_id) / "project.json"
        project = json.loads(metadata_path.read_text(encoding="utf-8"))
        project["id"] = "c" * 32
        metadata_path.write_text(json.dumps(project), encoding="utf-8")

        with self.assertRaises(HTTPException) as raised:
            main.read_project(project_id)
        self.assertEqual(raised.exception.status_code, 500)

    async def test_project_list_skips_malformed_summary_fields(self):
        project_id = "d" * 32
        project_path = self.project_path(project_id)
        project_path.mkdir()
        (project_path / "project.json").write_text(json.dumps({
            "id": project_id,
            "name": "Повреждённые метаданные",
            "created_at": None,
            "images": []
        }), encoding="utf-8")

        result = await main.get_projects()

        self.assertEqual(result, {"count": 0, "projects": []})

    async def test_openapi_documents_uploads_gallery_and_validation(self):
        schema = main.app.openapi()

        self.assertIn("multipart/form-data", schema["paths"]["/api/projects"]["post"]["requestBody"]["content"])
        image_route = schema["paths"]["/api/projects/{project_id}/images/{filename}"]["get"]
        self.assertIn("image/jpeg", image_route["responses"]["200"]["content"])
        self.assertIn("summary", schema["paths"]["/api/projects/{project_id}/prepare"]["post"])
        self.assertIn("ProjectValidationResponse", str(schema["components"]["schemas"]))

    async def test_completed_project_returns_to_waiting_when_photos_change(self):
        created = await self.create_project()
        project_id = created["project"]["id"]
        project = main.read_project(project_id)
        transition_processing_status(project, "processing")
        transition_processing_status(project, "completed")
        main.save_project(project)

        result = await main.add_project_images(
            project_id,
            [make_upload("new.jpg", b"new photo")]
        )
        updated = main.read_project(project_id)
        self.assertEqual(result["total"], 3)
        self.assertEqual(updated["status"], "waiting")
        self.assertIsNone(updated["processing_started_at"])
        self.assertIsNone(updated["processing_completed_at"])
        self.assertIsNone(updated["processing_error"])

    async def test_monitoring_counts_projects_images_and_storage(self):
        created = await self.create_project()
        project_id = created["project"]["id"]
        project = main.read_project(project_id)
        transition_processing_status(project, "processing")
        main.save_project(project)

        stats = await main.server_statistics()
        self.assertEqual(stats["project_count"], 1)
        self.assertEqual(stats["image_count"], 2)
        self.assertEqual(
            stats["storage_bytes"],
            sum(image["size"] for image in project["images"])
        )
        self.assertEqual(stats["processing_project_count"], 1)
        self.assertIsInstance(stats["available_disk_bytes"], int)

    async def test_monitoring_survives_unavailable_disk_information(self):
        with patch("monitoring.shutil.disk_usage", side_effect=OSError("unavailable")):
            stats = await main.server_statistics()
        self.assertIsNone(stats["available_disk_bytes"])
        self.assertEqual(stats["project_count"], 0)

    async def test_processing_status_transitions_and_metadata_validation(self):
        project = {
            "status": "waiting",
            "processing_started_at": None,
            "processing_completed_at": None,
            "processing_error": None
        }
        transition_processing_status(project, "processing")
        self.assertTrue(project["processing_started_at"])
        self.assertEqual(validate_processing_metadata(project), [])

        transition_processing_status(project, "completed")
        self.assertTrue(project["processing_completed_at"])
        self.assertEqual(validate_processing_metadata(project), [])

        transition_processing_status(project, "waiting")
        self.assertIsNone(project["processing_started_at"])
        self.assertIsNone(project["processing_completed_at"])
        self.assertIsNone(project["processing_error"])

        with self.assertRaises(ValueError):
            transition_processing_status(project, "completed")
        with self.assertRaises(ValueError):
            transition_processing_status(project, "error")
        self.assertEqual(project["status"], "waiting")

        transition_processing_status(project, "processing")
        transition_processing_status(project, "error", "Ошибка теста")
        self.assertEqual(project["processing_error"], "Ошибка теста")
        self.assertEqual(validate_processing_metadata(project), [])

        self.assertTrue(validate_processing_metadata({"status": "processing"}))
        self.assertTrue(validate_processing_metadata({"status": "unknown"}))
        self.assertTrue(validate_processing_metadata({"status": ["unknown"]}))
        with self.assertRaises(ValueError):
            transition_processing_status({"status": ["unknown"]}, "processing")


if __name__ == "__main__":
    unittest.main()
