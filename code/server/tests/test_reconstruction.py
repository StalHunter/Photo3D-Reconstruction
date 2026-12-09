import asyncio
import json
import os
import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

import main
import reconstruction
from reconstruction import (
    ColmapConfigurationError,
    ColmapPipeline,
    ReconstructionError,
    ReconstructionManager,
    build_colmap_command,
    resolve_colmap_executable,
    run_colmap_stage,
    select_sparse_model
)


def write_model_counts(directory: Path, images: int, points: int) -> None:
    directory.mkdir(parents=True)
    for filename, count in (
        ("cameras.bin", 1),
        ("images.bin", images),
        ("points3D.bin", points)
    ):
        (directory / filename).write_bytes(count.to_bytes(8, "little"))


def create_project(projects_root: Path, project_id: str, status="waiting") -> Path:
    project_path = projects_root / project_id
    images_path = project_path / "images"
    images_path.mkdir(parents=True)
    images = []
    for index in range(3):
        filename = f"photo-{index}.jpg"
        (images_path / filename).write_bytes(f"photo-{index}".encode("ascii"))
        images.append({"filename": filename, "size": 7})
    project = {
        "id": project_id,
        "name": "Test project",
        "created_at": "2026-01-01T00:00:00",
        "status": status,
        "processing_started_at": None,
        "processing_completed_at": None,
        "processing_error": None,
        "images": images
    }
    (project_path / "project.json").write_text(
        json.dumps(project),
        encoding="utf-8"
    )
    return project_path


class ColmapConfigurationTests(unittest.TestCase):
    def test_missing_and_invalid_executable_have_clear_errors(self):
        with patch.dict(os.environ, {"COLMAP_EXECUTABLE": ""}):
            with self.assertRaisesRegex(ColmapConfigurationError, "COLMAP_EXECUTABLE"):
                resolve_colmap_executable()

        with tempfile.TemporaryDirectory() as temporary_directory:
            missing = Path(temporary_directory) / "missing colmap.exe"
            with self.assertRaisesRegex(ColmapConfigurationError, "COLMAP_EXECUTABLE"):
                resolve_colmap_executable(str(missing))

    def test_resolves_configured_executable_and_path_with_spaces(self):
        with tempfile.TemporaryDirectory(prefix="colmap install ") as temporary_directory:
            executable = Path(temporary_directory) / "colmap.exe"
            executable.write_bytes(b"test executable")
            self.assertEqual(
                resolve_colmap_executable(str(executable)),
                str(executable.resolve())
            )

    def test_command_keeps_arguments_separate_and_supports_batch_launchers(self):
        command = build_colmap_command(
            r"C:\Program Files\COLMAP\colmap.exe",
            ["mapper", "--image_path", r"C:\Users\Photo Set\images"]
        )
        self.assertEqual(
            command,
            [
                r"C:\Program Files\COLMAP\colmap.exe",
                "mapper",
                "--image_path",
                r"C:\Users\Photo Set\images"
            ]
        )

        with patch.object(reconstruction, "WINDOWS", True), patch.dict(
            os.environ,
            {"COMSPEC": r"C:\Windows\cmd.exe"}
        ):
            batch_command = build_colmap_command(
                r"C:\Program Files\COLMAP\COLMAP.bat",
                ["feature_extractor", "--database_path", r"C:\Project Files\db.db"]
            )
        self.assertEqual(batch_command[:4], [r"C:\Windows\cmd.exe", "/d", "/s", "/c"])
        self.assertIn("feature_extractor", batch_command[4])
        self.assertIn('"C:\\Project Files\\db.db"', batch_command[4])


class SparseModelSelectionTests(unittest.TestCase):
    def test_selects_model_with_most_registered_images_then_points(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            sparse = Path(temporary_directory)
            write_model_counts(sparse / "0", images=5, points=500)
            write_model_counts(sparse / "1", images=8, points=100)
            write_model_counts(sparse / "2", images=8, points=250)
            write_model_counts(sparse / "3", images=1, points=900)

            selected = select_sparse_model(sparse)

            self.assertEqual(selected.directory, "2")
            self.assertEqual(selected.registered_images, 8)
            self.assertEqual(selected.points, 250)

    def test_rejects_empty_or_unusable_sparse_results(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            sparse = Path(temporary_directory)
            write_model_counts(sparse / "0", images=1, points=0)
            with self.assertRaisesRegex(ReconstructionError, "пригодную"):
                select_sparse_model(sparse)


class ColmapStageExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_successful_process_logs_command_and_exit_code(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            log_path = root / "logs" / "stage.log"
            log_path.parent.mkdir()
            process = SimpleNamespace(returncode=0, wait=AsyncMock(return_value=0))
            with patch(
                "reconstruction.asyncio.create_subprocess_exec",
                new=AsyncMock(return_value=process)
            ) as create_process:
                await run_colmap_stage(
                    "colmap.exe",
                    "feature_extraction",
                    ["feature_extractor", "--image_path", str(root / "image set")],
                    root,
                    log_path
                )

            command = create_process.await_args.args
            self.assertEqual(command[0], "colmap.exe")
            self.assertIn(str(root / "image set"), command)
            self.assertIn("COLMAP завершился с кодом 0", log_path.read_text(encoding="utf-8"))

    async def test_nonzero_exit_code_fails_stage(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            log_path = root / "stage.log"
            process = SimpleNamespace(returncode=7, wait=AsyncMock(return_value=7))
            with patch(
                "reconstruction.asyncio.create_subprocess_exec",
                new=AsyncMock(return_value=process)
            ):
                with self.assertRaisesRegex(ReconstructionError, "feature_matching"):
                    await run_colmap_stage(
                        "colmap.exe",
                        "feature_matching",
                        ["exhaustive_matcher"],
                        root,
                        log_path
                    )

    async def test_unlaunchable_process_is_reported_and_logged(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            log_path = root / "stage.log"
            with patch(
                "reconstruction.asyncio.create_subprocess_exec",
                new=AsyncMock(side_effect=FileNotFoundError("missing"))
            ):
                with self.assertRaisesRegex(ReconstructionError, "Не удалось запустить COLMAP"):
                    await run_colmap_stage(
                        "missing-colmap",
                        "feature_extraction",
                        ["feature_extractor"],
                        root,
                        log_path
                    )
            self.assertIn("missing", log_path.read_text(encoding="utf-8"))


class ColmapPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_runs_all_stages_selects_sparse_model_and_preserves_photos(self):
        with tempfile.TemporaryDirectory(prefix="project with spaces ") as temporary_directory:
            projects_root = Path(temporary_directory)
            project_path = create_project(projects_root, "a" * 32)
            image_bytes = {
                path.name: path.read_bytes()
                for path in (project_path / "images").iterdir()
            }
            reconstruction_path = project_path / "reconstruction"
            (reconstruction_path / "logs" / "old-run").mkdir(parents=True)
            (reconstruction_path / "logs" / "old-run" / "old.log").write_text(
                "keep",
                encoding="utf-8"
            )

            calls = []
            stages = []

            async def fake_run_stage(executable, stage, arguments, cwd, log_path):
                calls.append((stage, arguments))
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text(stage, encoding="utf-8")
                if stage == "feature_extraction":
                    Path(arguments[arguments.index("--database_path") + 1]).write_bytes(b"db")
                elif stage == "sparse_reconstruction":
                    output_path = Path(arguments[arguments.index("--output_path") + 1])
                    write_model_counts(output_path / "0", images=3, points=120)
                    write_model_counts(output_path / "1", images=4, points=80)
                elif stage == "image_undistortion":
                    dense = Path(arguments[arguments.index("--output_path") + 1])
                    (dense / "images").mkdir()
                    (dense / "sparse").mkdir()
                elif stage == "patch_match_stereo":
                    workspace = Path(arguments[arguments.index("--workspace_path") + 1])
                    depth_maps = workspace / "stereo" / "depth_maps"
                    depth_maps.mkdir(parents=True)
                    (depth_maps / "depth.bin").write_bytes(b"depth")
                elif stage == "stereo_fusion":
                    output = Path(arguments[arguments.index("--output_path") + 1])
                    output.write_bytes(b"fused")
                elif stage == "poisson_meshing":
                    output = Path(arguments[arguments.index("--output_path") + 1])
                    output.write_bytes(b"final ply")

            async def on_stage(stage):
                stages.append(stage)

            pipeline = ColmapPipeline(
                "C:\\COLMAP\\colmap.exe",
                project_path,
                "b" * 32,
                on_stage
            )
            with patch("reconstruction.run_colmap_stage", side_effect=fake_run_stage):
                result = await pipeline.run()

            self.assertEqual(stages, list(reconstruction.RECONSTRUCTION_STAGES))
            self.assertEqual([call[0] for call in calls], list(reconstruction.RECONSTRUCTION_STAGES))
            self.assertEqual(
                [call[1][0] for call in calls],
                [
                    "feature_extractor",
                    "exhaustive_matcher",
                    "mapper",
                    "image_undistorter",
                    "patch_match_stereo",
                    "stereo_fusion",
                    "poisson_mesher"
                ]
            )
            self.assertEqual(
                result["selected_sparse_model"],
                {"directory": "1", "registered_images": 4, "points": 80}
            )
            self.assertTrue(result["model_available"])
            self.assertEqual(
                image_bytes,
                {
                    path.name: path.read_bytes()
                    for path in (project_path / "images").iterdir()
                }
            )
            self.assertEqual(
                (reconstruction_path / "dense" / "meshed-poisson.ply").read_bytes(),
                b"final ply"
            )
            self.assertTrue(
                (reconstruction_path / "logs" / "old-run" / "old.log").is_file()
            )
            image_path_index = calls[0][1].index("--image_path") + 1
            self.assertEqual(calls[0][1][image_path_index], str(project_path / "images"))

    async def test_stops_before_dense_stages_when_sparse_model_is_unusable(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            project_path = create_project(Path(temporary_directory), "c" * 32)
            calls = []

            async def fake_run_stage(executable, stage, arguments, cwd, log_path):
                calls.append(stage)
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text(stage, encoding="utf-8")
                if stage == "feature_extraction":
                    Path(arguments[arguments.index("--database_path") + 1]).write_bytes(b"db")
                elif stage == "sparse_reconstruction":
                    output_path = Path(arguments[arguments.index("--output_path") + 1])
                    write_model_counts(output_path / "0", images=1, points=0)

            pipeline = ColmapPipeline(
                "colmap",
                project_path,
                "d" * 32,
                AsyncMock()
            )
            with patch("reconstruction.run_colmap_stage", side_effect=fake_run_stage):
                with self.assertRaisesRegex(ReconstructionError, "пригодную"):
                    await pipeline.run()

            self.assertEqual(
                calls,
                ["feature_extraction", "feature_matching", "sparse_reconstruction"]
            )


class ReconstructionManagerTests(unittest.IsolatedAsyncioTestCase):
    async def test_reserves_one_global_job_and_releases_it_after_completion(self):
        manager = ReconstructionManager()
        gate = asyncio.Event()
        completed = []

        async def worker():
            await gate.wait()
            return {"model_available": True}

        async def on_complete(result):
            completed.append(result)

        async def on_error(_message):
            self.fail("Successful worker must not call error handler")

        self.assertTrue(manager.reserve("a" * 32))
        self.assertFalse(manager.reserve("b" * 32))
        manager.launch_reserved("a" * 32, worker(), on_complete, on_error)
        gate.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.assertEqual(completed, [{"model_available": True}])
        self.assertIsNone(manager.active_project_id)

    async def test_worker_failure_is_reported_and_releases_job(self):
        manager = ReconstructionManager()
        errors = []

        async def worker():
            raise RuntimeError("stage failed")

        async def on_complete(_result):
            self.fail("Failed worker must not complete")

        async def on_error(message):
            errors.append(message)

        self.assertTrue(manager.reserve("a" * 32))
        manager.launch_reserved("a" * 32, worker(), on_complete, on_error)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.assertEqual(errors, ["stage failed"])
        self.assertIsNone(manager.active_project_id)


class ReconstructionApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.projects_root = Path(self.temp_dir.name)
        self.projects_dir_patch = patch.object(main, "PROJECTS_DIR", self.projects_root)
        self.projects_dir_patch.start()
        self.addCleanup(self.projects_dir_patch.stop)
        self.manager_patch = patch.object(
            main,
            "RECONSTRUCTION_MANAGER",
            ReconstructionManager()
        )
        self.manager_patch.start()
        self.addCleanup(self.manager_patch.stop)
        self.addCleanup(self.temp_dir.cleanup)

    def make_project(self, project_id, status="waiting"):
        return create_project(self.projects_root, project_id, status)

    async def test_invalid_project_id_is_rejected(self):
        with self.assertRaises(HTTPException) as raised:
            await main.start_project_reconstruction("../outside")
        self.assertEqual(raised.exception.status_code, 400)

    async def test_missing_configuration_and_invalid_images_do_not_change_status(self):
        project_id = "a" * 32
        project_path = self.make_project(project_id)
        with patch(
            "main.validate_project",
            return_value={"ready": True, "errors": []}
        ), patch.dict(os.environ, {"COLMAP_EXECUTABLE": ""}):
            with self.assertRaises(HTTPException) as raised:
                await main.start_project_reconstruction(project_id)
        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(main.read_project(project_id)["status"], "waiting")

        with patch(
            "main.validate_project",
            return_value={"ready": False, "errors": ["Файл фотографии повреждён"]}
        ):
            with self.assertRaises(HTTPException) as invalid:
                await main.start_project_reconstruction(project_id)
        self.assertEqual(invalid.exception.status_code, 400)
        self.assertIn("повреждён", invalid.exception.detail)
        self.assertEqual(main.read_project(project_id)["status"], "waiting")
        self.assertTrue((project_path / "images").is_dir())

    async def test_duplicate_and_global_jobs_are_rejected_and_stage_is_reported(self):
        first_id = "a" * 32
        second_id = "b" * 32
        first_path = self.make_project(first_id)
        self.make_project(second_id)
        gate = asyncio.Event()

        class FakePipeline:
            def __init__(self, _executable, project_path, _run_id, stage_callback):
                self.project_path = project_path
                self.stage_callback = stage_callback

            async def run(self):
                await self.stage_callback("feature_extraction")
                await gate.wait()
                model_path = (
                    self.project_path / "reconstruction" / "dense" / "meshed-poisson.ply"
                )
                model_path.parent.mkdir(parents=True)
                model_path.write_bytes(b"ply")
                return {
                    "model_available": True,
                    "selected_sparse_model": {
                        "directory": "0",
                        "registered_images": 3,
                        "points": 20
                    }
                }

        patches = (
            patch("main.validate_project", return_value={"ready": True, "errors": []}),
            patch("main.resolve_colmap_executable", return_value="colmap.exe"),
            patch("main.ColmapPipeline", FakePipeline)
        )
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

        result = await main.start_project_reconstruction(first_id)
        self.assertEqual(result["status"], "processing")
        self.assertEqual(main.read_project(first_id)["processing_stage"], "queued")

        with self.assertRaises(HTTPException) as duplicate:
            await main.start_project_reconstruction(first_id)
        self.assertEqual(duplicate.exception.status_code, 409)

        with self.assertRaises(HTTPException) as busy:
            await main.start_project_reconstruction(second_id)
        self.assertEqual(busy.exception.status_code, 409)
        with self.assertRaises(HTTPException) as photo_change:
            await main.add_project_images(first_id, [object()])
        self.assertEqual(photo_change.exception.status_code, 409)
        with self.assertRaises(HTTPException) as project_delete:
            await main.delete_project(first_id)
        self.assertEqual(project_delete.exception.status_code, 409)

        gate.set()
        for _ in range(10):
            if main.read_project(first_id)["status"] == "completed":
                break
            await asyncio.sleep(0)
        status = await main.get_project_reconstruction_status(first_id)
        self.assertTrue(status["model_available"])
        self.assertEqual(status["selected_sparse_model"]["registered_images"], 3)
        self.assertTrue((first_path / "images" / "photo-0.jpg").is_file())

        response = await main.get_project_model(first_id)
        self.assertEqual(Path(response.path).read_bytes(), b"ply")

    async def test_failed_background_worker_persists_error_state(self):
        project_id = "f" * 32
        self.make_project(project_id)

        class FailedPipeline:
            def __init__(self, _executable, project_path, run_id, stage_callback):
                self.project_path = project_path
                self.run_id = run_id
                self.stage_callback = stage_callback

            async def run(self):
                await self.stage_callback("feature_matching")
                logs = (
                    self.project_path / "reconstruction" / "logs" / self.run_id
                )
                logs.mkdir(parents=True)
                (logs / "feature_matching.log").write_text(
                    "matcher diagnostics",
                    encoding="utf-8"
                )
                raise RuntimeError("matcher failed")

        patches = (
            patch("main.validate_project", return_value={"ready": True, "errors": []}),
            patch("main.resolve_colmap_executable", return_value="colmap.exe"),
            patch("main.ColmapPipeline", FailedPipeline)
        )
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

        await main.start_project_reconstruction(project_id)
        for _ in range(10):
            if main.read_project(project_id)["status"] == "error":
                break
            await asyncio.sleep(0)

        failed = main.read_project(project_id)
        self.assertEqual(failed["status"], "error")
        self.assertEqual(failed["processing_stage"], "error")
        self.assertIn("matcher failed", failed["processing_error"])
        self.assertFalse(failed["model_available"])
        status = await main.get_project_reconstruction_status(project_id)
        self.assertIn("matcher diagnostics", status["recent_logs"])

    async def test_model_endpoint_returns_clear_not_found_and_status_logs_are_safe(self):
        project_id = "c" * 32
        self.make_project(project_id)
        status = await main.get_project_reconstruction_status(project_id)
        self.assertFalse(status["model_available"])
        with self.assertRaises(HTTPException) as raised:
            await main.get_project_model(project_id)
        self.assertEqual(raised.exception.status_code, 404)

        with patch.object(main, "read_project", return_value={
            "id": project_id,
            "status": "processing",
            "processing_stage": [],
            "reconstruction_run_id": {},
            "model_available": False
        }):
            safe_status = await main.get_project_reconstruction_status(project_id)
        self.assertEqual(safe_status["recent_logs"], [])

    async def test_model_endpoint_rejects_invalid_project_id(self):
        with self.assertRaises(HTTPException) as raised:
            await main.get_project_model("../bad")
        self.assertEqual(raised.exception.status_code, 400)

    async def test_restart_recovers_processing_project_as_error(self):
        project_id = "d" * 32
        project_path = self.make_project(project_id, status="processing")
        metadata_path = project_path / "project.json"
        project = json.loads(metadata_path.read_text(encoding="utf-8"))
        project["processing_started_at"] = "not-a-date"
        metadata_path.write_text(json.dumps(project), encoding="utf-8")

        main.recover_interrupted_reconstructions()

        recovered = main.read_project(project_id)
        self.assertEqual(recovered["status"], "error")
        self.assertEqual(recovered["processing_stage"], "error")
        self.assertIn("перезапустился", recovered["processing_error"])

    async def test_photo_change_invalidates_previous_model(self):
        project_id = "e" * 32
        project_path = self.make_project(project_id, status="completed")
        project = main.read_project(project_id)
        project["processing_started_at"] = "2026-01-01T00:00:00"
        project["processing_completed_at"] = "2026-01-01T00:01:00"
        project["model_available"] = True
        project["selected_sparse_model"] = {"directory": "0"}
        main.save_project(project)

        with patch(
            "main.save_images",
            new=AsyncMock(return_value=[{"filename": "new.jpg", "size": 8}])
        ):
            await main.add_project_images(project_id, [object()])

        updated = main.read_project(project_id)
        self.assertEqual(updated["status"], "waiting")
        self.assertFalse(updated["model_available"])
        self.assertIsNone(updated["selected_sparse_model"])
        self.assertTrue((project_path / "images" / "photo-0.jpg").is_file())


if __name__ == "__main__":
    unittest.main()
