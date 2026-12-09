import io
import json
import tempfile
import unittest
from pathlib import Path
from asyncio import gather
from unittest.mock import patch

from fastapi import HTTPException
from starlette.datastructures import Headers

import main


def make_upload(filename: str, content: bytes) -> main.UploadFile:
    return main.UploadFile(
        filename=filename,
        file=io.BytesIO(content),
        headers=Headers({"content-type": "application/octet-stream"})
    )


class UploadTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.projects_dir_patch = patch.object(
            main,
            "PROJECTS_DIR",
            Path(self.temp_dir.name)
        )
        self.projects_dir_patch.start()
        self.addCleanup(self.projects_dir_patch.stop)
        self.addCleanup(self.temp_dir.cleanup)

    async def create_project(self):
        return await main.create_project(
            name="Тестовый проект",
            files=[
                make_upload("first.jpg", b"first image"),
                make_upload("second.png", b"second image")
            ]
        )

    async def test_create_project_with_multiple_images_updates_list(self):
        result = await self.create_project()

        self.assertEqual(result["project"]["image_count"], 2)

        projects = await main.get_projects()
        self.assertEqual(projects["count"], 1)
        self.assertEqual(projects["projects"][0]["image_count"], 2)

        project_path = Path(self.temp_dir.name) / result["project"]["id"]
        metadata = json.loads((project_path / "project.json").read_text(
            encoding="utf-8"
        ))
        self.assertEqual(len(metadata["images"]), 2)
        self.assertEqual(len(list((project_path / "images").iterdir())), 2)

    async def test_add_multiple_images_updates_existing_project(self):
        created = await self.create_project()
        project_id = created["project"]["id"]

        result = await main.add_project_images(
            project_id,
            [
                make_upload("third.webp", b"third image"),
                make_upload("fourth.jpg", b"fourth image")
            ]
        )

        self.assertEqual(result["added"], 2)
        self.assertEqual(result["total"], 4)
        self.assertEqual((await main.get_projects())["projects"][0]["image_count"], 4)

    async def test_invalid_batch_rolls_back_without_changing_project(self):
        created = await self.create_project()
        project_id = created["project"]["id"]
        project_path = Path(self.temp_dir.name) / project_id
        metadata_path = project_path / "project.json"
        before = metadata_path.read_bytes()

        with self.assertRaises(HTTPException) as raised:
            await main.add_project_images(
                project_id,
                [
                    make_upload("valid.jpg", b"valid"),
                    make_upload("unsupported.gif", b"not supported")
                ]
            )

        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("Неподдерживаемый формат", raised.exception.detail)
        self.assertEqual(metadata_path.read_bytes(), before)
        self.assertEqual(len(list((project_path / "images").iterdir())), 2)

    async def test_empty_and_oversized_uploads_return_clear_errors(self):
        created = await self.create_project()
        project_id = created["project"]["id"]

        with self.assertRaises(HTTPException) as empty_raised:
            await main.add_project_images(
                project_id,
                [make_upload("empty.jpg", b"")]
            )
        self.assertIn("пустой", empty_raised.exception.detail)

        with patch.object(main, "MAX_FILE_SIZE", 5):
            with self.assertRaises(HTTPException) as oversized_raised:
                await main.add_project_images(
                    project_id,
                    [make_upload("large.jpg", b"123456")]
                )
        self.assertEqual(oversized_raised.exception.status_code, 413)

        with self.assertRaises(HTTPException) as no_files_raised:
            await main.add_project_images(project_id, [])
        self.assertEqual(no_files_raised.exception.status_code, 400)

    async def test_concurrent_additions_do_not_overwrite_metadata_or_files(self):
        created = await self.create_project()
        project_id = created["project"]["id"]

        results = await gather(
            main.add_project_images(
                project_id,
                [make_upload("same.jpg", b"first new image")]
            ),
            main.add_project_images(
                project_id,
                [make_upload("same.jpg", b"second new image")]
            )
        )

        project_path = Path(self.temp_dir.name) / project_id
        metadata = json.loads((project_path / "project.json").read_text(
            encoding="utf-8"
        ))
        self.assertEqual(sorted(result["total"] for result in results), [3, 4])
        self.assertEqual(len(metadata["images"]), 4)
        filenames = [image["filename"] for image in metadata["images"]]
        self.assertEqual(len(set(filenames)), 4)
        self.assertEqual(len(list((project_path / "images").iterdir())), 4)

    async def test_partial_file_write_is_removed_when_upload_fails(self):
        with patch("main.os.fsync", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                await self.create_project()

        self.assertEqual(list(Path(self.temp_dir.name).iterdir()), [])

    async def test_project_id_collision_does_not_remove_existing_project(self):
        created = await self.create_project()
        project_id = created["project"]["id"]
        project_path = Path(self.temp_dir.name) / project_id
        original_metadata = (project_path / "project.json").read_bytes()

        with patch("main.uuid.uuid4") as make_uuid:
            make_uuid.return_value.hex = project_id
            with self.assertRaises(FileExistsError):
                await main.create_project(
                    name="Другой проект",
                    files=[make_upload("new.jpg", b"new data")]
                )

        self.assertTrue(project_path.is_dir())
        self.assertEqual(
            (project_path / "project.json").read_bytes(),
            original_metadata
        )

    async def test_batch_size_limit_rolls_back_earlier_files(self):
        created = await self.create_project()
        project_id = created["project"]["id"]
        project_path = Path(self.temp_dir.name) / project_id
        metadata_path = project_path / "project.json"
        original_metadata = metadata_path.read_bytes()

        with patch.object(main, "MAX_FILE_SIZE", 10), patch.object(
            main, "MAX_UPLOAD_BATCH_SIZE", 5
        ):
            with self.assertRaises(HTTPException) as raised:
                await main.add_project_images(
                    project_id,
                    [
                        make_upload("extra-a.jpg", b"1234"),
                        make_upload("extra-b.jpg", b"5678")
                    ]
                )

        self.assertEqual(raised.exception.status_code, 413)
        self.assertEqual(metadata_path.read_bytes(), original_metadata)
        image_files = list((project_path / "images").iterdir())
        self.assertEqual(len(image_files), 2)
        self.assertFalse(any(path.name.startswith(".upload-") for path in image_files))

    async def test_file_count_limit_rejects_batch_and_closes_uploads(self):
        created = await self.create_project()
        project_id = created["project"]["id"]
        uploads = [
            make_upload("extra-a.jpg", b"first"),
            make_upload("extra-b.jpg", b"second")
        ]

        with patch.object(main, "MAX_UPLOAD_FILES", 1):
            with self.assertRaises(HTTPException) as raised:
                await main.add_project_images(project_id, uploads)

        self.assertEqual(raised.exception.status_code, 413)
        self.assertTrue(all(upload.file.closed for upload in uploads))


if __name__ == "__main__":
    unittest.main()
