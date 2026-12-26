"""Pure file and entry-point checks. No actual camera, model or images."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

from src import FaceDataCollect, FaceDetection, face_recognition, face_training
from src import vision_runtime as runtime


class SoftwareTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.model = self.root / "model.yml"

    def test_imports_need_no_optional_packages_or_user_input(self):
        code = """
import builtins
import sys
for name in ('cv2', 'numpy', 'PIL', 'tqdm'):
    sys.modules[name] = None
builtins.input = lambda *args: sys.exit(99)
from src import FaceDataCollect, FaceDetection, face_recognition, face_training
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", code], cwd=runtime.ROOT,
            capture_output=True, timeout=10, check=True,
        )
        self.assertEqual(result.stdout, b"")

    def test_help_from_unrelated_directory(self):
        for script in (FaceDataCollect, FaceDetection, face_recognition, face_training):
            with self.subTest(script=script.__name__):
                result = subprocess.run(
                    [sys.executable, "-B", "-X", "utf8", script.__file__, "--help"],
                    cwd=self.root, capture_output=True, timeout=10, check=True,
                )
                self.assertIn(b"--help", result.stdout)
        self.assertEqual(runtime.TRAINER.parent.parent, runtime.ROOT)
        self.assertEqual(runtime.FACE_CASCADE.parent, runtime.ROOT / "data")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_invalid_arguments_stop_before_camera_or_import(self):
        with patch.object(runtime, "load_cv2") as loader, redirect_stderr(StringIO()):
            for argv in (["--user-id", "../2"], ["--samples", "0"], ["--samples", "-1"]):
                with self.assertRaises(SystemExit) as failure:
                    FaceDataCollect.main(argv)
                self.assertEqual(failure.exception.code, 2)
            loader.assert_not_called()
        self.assertEqual(runtime.user_id(" 004 "), 4)
        for bad in ("", "1.2", "-2", "0/1", "2147483648"):
            with self.assertRaises(argparse.ArgumentTypeError):
                runtime.user_id(bad)

    def test_missing_inputs_and_existing_model_stop_before_import(self):
        with patch.object(runtime, "TRAINER", self.model), \
             patch.object(runtime, "SAMPLES", self.root / "missing"), \
             patch.object(runtime, "load_cv2") as loader:
            with self.assertRaises(FileNotFoundError):
                face_recognition.main([])
            with self.assertRaises(FileNotFoundError):
                face_training.main([])
            self.model.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                face_training.main([])
            self.assertEqual(self.model.read_bytes(), b"existing")
            loader.assert_not_called()

    def test_classifier_and_optional_component_errors(self):
        fake = Mock()
        with self.assertRaises(FileNotFoundError):
            runtime.classifier(fake, self.root / "missing")
        marker = self.root / "fixture.xml"
        marker.write_bytes(b"marker")
        fake.CascadeClassifier.return_value.empty.return_value = True
        with self.assertRaises(ValueError):
            runtime.classifier(fake, marker)
        with self.assertRaises(RuntimeError):
            runtime.existing_recognizer(object())
        fake.VideoCapture.assert_not_called()

    def test_failed_open_and_empty_frames_are_released(self):
        for opened, response in [(False, None), (True, (False, None)), (True, (True, None))]:
            fake = Mock()
            cap = fake.VideoCapture.return_value
            cap.isOpened.return_value = opened
            cap.read.return_value = response
            with self.assertRaises(RuntimeError), runtime.camera(fake) as capture:
                runtime.read_frame(capture)
            cap.release.assert_called_once()
            fake.destroyAllWindows.assert_called_once()

    def test_sample_writer_appends_and_resists_collisions(self):
        fake = Mock()
        fake.imencode.return_value = True, memoryview(b"new")
        writer = runtime.SampleWriter(self.root, 3)
        existing = writer.directory / "User_3_1.jpg"
        existing.write_bytes(b"keep")
        self.assertEqual(writer.save(fake, None).name, "User_3_2.jpg")
        again = runtime.SampleWriter(self.root, 3)
        self.assertEqual(again.save(fake, None).name, "User_3_3.jpg")
        self.assertEqual(existing.read_bytes(), b"keep")
        fake.imencode.return_value = False, None
        with self.assertRaises(OSError):
            writer.save(fake, None)
        self.assertEqual(len(list(writer.directory.iterdir())), 3)

    def test_requested_count_not_exceeded_with_multiple_results(self):
        fake = MagicMock()
        fake.VideoCapture.return_value.read.return_value = True, object()
        fake.imencode.return_value = True, memoryview(b"placeholder")
        detector = Mock()
        detector.detectMultiScale.return_value = [(0, 0, 1, 1)] * 3
        progress = MagicMock()
        with patch.object(runtime, "classifier", return_value=detector), redirect_stdout(StringIO()):
            count = FaceDataCollect.collect(fake, 0, 2, progress, self.root)
        self.assertEqual(count, 2)
        self.assertEqual(len(list(self.root.rglob("*.jpg"))), 2)
        fake.VideoCapture.return_value.release.assert_called_once()
        fake.destroyAllWindows.assert_called_once()

    def test_read_failure_does_not_attempt_processing(self):
        fake = MagicMock()
        fake.VideoCapture.return_value.read.return_value = False, None
        with patch.object(runtime, "load_cv2", return_value=fake), \
             patch.object(runtime, "require_file"), \
             patch.object(runtime, "classifier"), \
             self.assertRaises(RuntimeError):
            face_recognition.main([])
        fake.cvtColor.assert_not_called()
        fake.VideoCapture.return_value.release.assert_called_once()

    def test_new_model_is_not_overwritten_and_updates_keep_backup(self):
        def save(name):
            Path(name).write_bytes(b"initial")

        self.assertIsNone(runtime.save_model(self.model, save, None))
        with self.assertRaises(FileExistsError):
            runtime.save_model(self.model, save, None)
        state = runtime.check_target(self.model, update=True)
        backup = runtime.save_model(self.model, lambda p: Path(p).write_bytes(b"updated"), state)
        self.assertEqual(backup.read_bytes(), b"initial")
        self.assertEqual(self.model.read_bytes(), b"updated")

    def test_partial_output_failed_replace_and_concurrent_edit_preserve_original(self):
        self.model.write_bytes(b"old")
        state = runtime.check_target(self.model, update=True)

        def fail(name):
            Path(name).write_bytes(b"partial")
            raise OSError("simulated write failure")

        with self.assertRaises(OSError):
            runtime.save_model(self.model, fail, state)
        with self.assertRaises(FileNotFoundError):
            runtime.save_model(self.model, lambda p: Path(p).touch(), state)
        self.assertEqual(list(self.root.iterdir()), [self.model])
        with patch.object(os, "replace", side_effect=OSError("locked")), self.assertRaises(OSError):
            runtime.save_model(self.model, lambda p: Path(p).write_bytes(b"new"), state)
        self.assertEqual(self.model.read_bytes(), b"old")
        self.model.write_bytes(b"changed elsewhere")
        with self.assertRaises(RuntimeError):
            runtime.save_model(self.model, lambda p: Path(p).write_bytes(b"new"), state)
        self.assertEqual(self.model.read_bytes(), b"changed elsewhere")


if __name__ == "__main__":
    unittest.main()
