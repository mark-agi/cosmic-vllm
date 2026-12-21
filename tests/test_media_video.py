from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from cosmicvllm import media_studio as studio


class TestMediaVideo(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.eject = Mock()
        self.manager = studio.MediaStudioManager(Path(tmp.name), on_eject_llm=self.eject)
        worker = patch.object(studio.threading.Thread, "start")
        self.started = worker.start()
        self.addCleanup(worker.stop)

    def test_unknown_and_nonvideo_rejected_before_queue(self):
        for model in ("typo", next(m["id"] for m in studio.MULTIMODAL_MODELS if m["engine_id"] == "image")):
            with self.subTest(model=model), self.assertRaises(ValueError):
                self.manager.submit_video_job(prompt="text", model=model)
        self.started.assert_not_called()
        self.assertFalse(self.manager.list_tasks())

    def test_t2v_never_runs_as_i2v(self):
        for model in ("cosmic-video-wan21-1.3b", "cosmic-video-wan22-14b"):
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, "图生"):
                self.manager.submit_video_job(prompt="x", model=model, image_base64="eA==")
        self.started.assert_not_called()
        self.assertFalse(list(self.manager.outputs_dir.iterdir()))

    def test_engine_or_model_not_installed_leaves_text_runtime_running(self):
        task = self.manager.submit_video_job(prompt="test")
        self.manager._run_video_worker(task["id"], studio._model_meta(task["model"]), True)
        self.assertEqual(self.manager.get_task(task["id"])["status"], "failed")
        self.eject.assert_not_called()

    def test_video_engine_needs_the_packages_it_actually_imports(self):
        env = self.manager._engine_venv("video")
        py = studio._venv_python(env)
        py.parent.mkdir(parents=True)
        py.touch()
        site = env / "lib/python3.11/site-packages"
        (site / "mlx_video").mkdir(parents=True)
        self.assertFalse(self.manager._is_engine_installed("video"))
        for package in ("torch", "diffusers", "PIL", "transformers", "accelerate", "imageio", "imageio_ffmpeg"):
            (site / package).mkdir()
        self.assertTrue(self.manager._is_engine_installed("video"))

    def test_model_geometry_and_duration(self):
        for model, width, height in (("cosmic-video-wan22-5b",1280,704),("cosmic-video-ltx",1280,704),
                                     ("cosmic-video-wan22-14b",1280,720)):
            task = self.manager.submit_video_job(prompt="test", model=model, seconds=10, fps=16, size="1280x720")
            self.assertEqual(task["size"], f"{width}x{height}")
            self.assertEqual(task["fps"], 12)
            self.assertEqual(task["requested_fps"], 16)
            self.assertEqual(task["seconds"],10)

    def test_all_public_durations_fit_temporal_stride_and_exact_output(self):
        for model, stride in (("cosmic-video-wan22-5b",4),("cosmic-video-wan21-1.3b",4),
                              ("cosmic-video-wan22-14b",4),("cosmic-video-ltx",8)):
            for seconds in range(1,11):
                for requested in range(8,31):
                    fps, frames = studio._video_frame_plan(model, seconds, requested)
                    self.assertEqual(fps, min(requested, 120 // seconds))
                    self.assertLessEqual(frames,121)
                    self.assertEqual((frames-1)%stride,0)
                    self.assertLessEqual(seconds*fps,frames)
                    self.assertLess(frames-seconds*fps,stride)
