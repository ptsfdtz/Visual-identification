"""Paths, command-line checks and safe file writes shared by the demos."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import re
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "Facedata"
TRAINER = ROOT / "face_trainer" / "trainer.yml"
FACE_CASCADE = ROOT / "data" / "haarcascade_frontalface_default.xml"
EYE_CASCADE = ROOT / "data" / "haarcascade_eye.xml"


def user_id(text):
    value = text.strip()
    if not re.fullmatch(r"[0-9]+", value) or len(value) > 10 or int(value) > 2**31 - 1:
        raise argparse.ArgumentTypeError("用户编号应为 0 到 2147483647 的整数")
    return int(value)


def positive_count(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("样本数量必须大于 0")
    return value


def require_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"找不到文件或文件为空：{path}")


def load_cv2():
    import cv2

    return cv2


def classifier(cv2, path):
    require_file(path)
    detector = cv2.CascadeClassifier(str(path))
    if detector.empty():
        raise ValueError(f"无法加载分类器：{path}")
    return detector


def existing_recognizer(cv2):
    factory = getattr(getattr(cv2, "face", None), "LBPHFaceRecognizer_create", None)
    if factory is None:
        raise RuntimeError("当前 OpenCV 缺少项目所需的 cv2.face 模块，请检查运行环境")
    return factory()


@contextmanager
def camera(cv2):
    capture = cv2.VideoCapture(0)
    try:
        if not capture.isOpened():
            raise RuntimeError("无法打开摄像头")
        yield capture
    finally:
        try:
            capture.release()
        finally:
            cv2.destroyAllWindows()


def read_frame(capture):
    ok, frame = capture.read()
    if not ok or frame is None:
        raise RuntimeError("无法读取视频帧，操作已停止")
    return frame


class SampleWriter:
    """Append to an existing collection without replacing an earlier file."""

    def __init__(self, root, identifier):
        self.prefix = f"User_{user_id(str(identifier))}"
        self.directory = root / self.prefix
        if self.directory.is_symlink():
            raise ValueError(f"样本目录不能是符号链接：{self.directory}")
        self.directory.mkdir(parents=True, exist_ok=True)
        pattern = re.compile(rf"{self.prefix}_([0-9]+)\.jpg$", re.IGNORECASE)
        self.number = max(
            (int(match[1]) for path in self.directory.iterdir()
             if (match := pattern.fullmatch(path.name))),
            default=0,
        )

    def save(self, cv2, sample):
        ok, encoded = cv2.imencode(".jpg", sample)
        if not ok or encoded is None or not len(encoded):
            raise OSError("样本编码失败")
        while True:
            self.number += 1
            target = self.directory / f"{self.prefix}_{self.number}.jpg"
            try:
                out = target.open("xb")
            except FileExistsError:
                continue
            try:
                with out:
                    out.write(encoded.tobytes())
            except BaseException:
                target.unlink(missing_ok=True)
                raise
            return target


def check_target(path, update):
    """Return the file state that was checked before training started."""
    if path.is_symlink():
        raise ValueError(f"模型文件不能是符号链接：{path}")
    if not path.exists():
        return None
    if not update:
        raise FileExistsError(f"已有模型未更改。如需更新并保留备份，请显式传入 --update：{path}")
    require_file(path)
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def save_model(path, write, previous):
    """Publish only completed output. A failed update never truncates the model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        candidate = Path(folder) / path.name
        write(str(candidate))
        require_file(candidate)
        if previous is None:
            # Same-volume hard link creates a complete file or fails if a
            # concurrent run has already produced one. Never overwrite it.
            os.link(candidate, path)
            return None
        if check_target(path, update=True) != previous:
            raise RuntimeError("训练期间模型已更改，未替换现有文件")
        backup = path.with_name(f"{path.name}.{uuid.uuid4().hex}.bak")
        os.link(path, backup)
        os.replace(candidate, path)
        return backup


def run_cli(main):
    try:
        return main()
    except KeyboardInterrupt:
        return 130
    except (EOFError, ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"操作失败：{error}", file=sys.stderr)
        return 1
    except Exception as error:
        # OpenCV's exception type is only available once the optional import
        # has succeeded. Keep help and import paths independent of OpenCV.
        if type(error).__module__ != "cv2":
            raise
        print(f"OpenCV 操作失败：{error}", file=sys.stderr)
        return 1
