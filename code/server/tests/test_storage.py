import os
import tempfile
import unittest
from unittest.mock import patch

from pathlib import Path

import main
from storage import cleanup_stale_temporary_files


class TemporaryFileCleanupTests(unittest.TestCase):
    def test_removes_only_old_server_temporary_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            project_id = "a" * 32
            project_path = root / project_id
            images_path = project_path / "images"
            images_path.mkdir(parents=True)

            old_metadata_temp = project_path / f".project-{'b' * 32}.tmp"
            old_upload_temp = images_path / f".upload-{'c' * 32}.tmp"
            recent_upload_temp = images_path / f".upload-{'d' * 32}.tmp"
            unknown_temp = images_path / ".upload-not-server-owned.tmp"
            photo = images_path / "photo.jpg"

            for path in (old_metadata_temp, old_upload_temp, recent_upload_temp, unknown_temp, photo):
                path.write_bytes(b"temporary")

            now = 2_000_000_000
            old_time = now - 25 * 60 * 60
            recent_time = now - 60
            os.utime(old_metadata_temp, (old_time, old_time))
            os.utime(old_upload_temp, (old_time, old_time))
            os.utime(recent_upload_temp, (recent_time, recent_time))
            os.utime(unknown_temp, (old_time, old_time))
            os.utime(photo, (old_time, old_time))

            removed = cleanup_stale_temporary_files(root, 24, now=now)

            self.assertEqual(removed, 2)
            self.assertFalse(old_metadata_temp.exists())
            self.assertFalse(old_upload_temp.exists())
            self.assertTrue(recent_upload_temp.exists())
            self.assertTrue(unknown_temp.exists())
            self.assertTrue(photo.exists())

    def test_age_must_be_positive(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaises(ValueError):
                cleanup_stale_temporary_files(Path(temporary_directory), 0)


class ApplicationStartupCleanupTests(unittest.IsolatedAsyncioTestCase):
    async def test_application_lifespan_runs_temporary_file_cleanup(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images_path = root / ("a" * 32) / "images"
            images_path.mkdir(parents=True)
            stale_file = images_path / f".upload-{'b' * 32}.tmp"
            stale_file.write_bytes(b"partial upload")

            old_time = 1_000_000_000
            os.utime(stale_file, (old_time, old_time))
            with patch.object(main, "PROJECTS_DIR", root):
                async with main.app_lifespan(main.app):
                    self.assertFalse(stale_file.exists())


if __name__ == "__main__":
    unittest.main()
