"""In-memory crop inference between the YOLO and OpenVINO Python environments."""
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
import struct
import subprocess
import sys

if __name__ == "__main__":
    # Reserve the private binary pipe before importing any third-party package.
    _output = sys.stdout.buffer
    _stdout = sys.stdout
    sys.stdout = sys.stderr
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from app import reid


# Each message starts with the number of crops. Zero means ready, a negative
# response gives the size of a UTF-8 error instead of feature vectors.
_COUNT = struct.Struct("<i")
_SHAPE = (3, 256, 128)
_PIXELS = 3 * 256 * 128
_MAX_ERROR = 2048


def _read(stream, n):
    data = stream.read(n)
    if len(data) != n:
        raise EOFError("ReID 进程已断开")
    return data


def _serve(stream, output):
    try:
        reid.verify_model()
        model = reid._compile(batch_size=-1)
        # Warm up before the camera opens, then infer only the crops actually seen.
        reid.infer_batch(model, np.zeros((1, *_SHAPE), np.uint8), 1)
        output.write(_COUNT.pack(0))
        output.flush()
        while True:
            header = stream.read(_COUNT.size)
            if not header:
                return 0  # The detector closed or was terminated.
            n, = _COUNT.unpack(header)
            if not 1 <= n <= reid.BATCH:
                raise ValueError("ReID 批次大小无效")
            pixels = np.frombuffer(_read(stream, n * _PIXELS), np.uint8)
            features = reid.infer_batch(model, pixels.reshape(n, *_SHAPE), n)
            output.write(_COUNT.pack(n))
            output.write(features.astype("<f4", copy=False).tobytes())
            output.flush()
    except Exception as exc:
        message = (str(exc) or type(exc).__name__).encode("utf-8")[:_MAX_ERROR]
        try:
            output.write(_COUNT.pack(-len(message)) + message)
            output.flush()
        except OSError:
            pass  # No pipe reader remains after a detector exit.
        return 1


class LiveReID:
    """One persistent child. The detector never imports the other Python's DLLs."""

    def __init__(self, python_path):
        self._child = subprocess.Popen(
            [str(python_path), "-I", "-B", "-X", "utf8", str(Path(__file__).resolve())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        # Bound writes as well as reads if the native inference engine stalls.
        self._io = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reid-pipe")
        self._request([], timeout=25)

    def _exchange(self, crops):
        proc = self._child
        if crops:
            proc.stdin.write(_COUNT.pack(len(crops)))
            proc.stdin.write(np.stack(crops).tobytes())
            proc.stdin.flush()
        n, = _COUNT.unpack(_read(proc.stdout, _COUNT.size))
        if -_MAX_ERROR <= n < 0:
            raise RuntimeError(_read(proc.stdout, -n).decode("utf-8", errors="replace"))
        if n != len(crops):
            raise ValueError("ReID 返回的特征数量不匹配")
        if n:
            data = _read(proc.stdout, n * reid.DIM * 4)
            return np.frombuffer(data, "<f4").reshape(n, reid.DIM)

    def _request(self, crops, timeout=5):
        try:
            return self._io.submit(self._exchange, crops).result(timeout=timeout)
        except Exception as exc:
            self.close(force=True)
            reason = "推理进程等待超时" if isinstance(exc, TimeoutError) else str(exc)
            raise RuntimeError(f"实时 ReID 失败，{reason}") from exc

    def describe(self, frame, detections):
        if self._child is None or self._child.poll() is not None:
            raise RuntimeError("实时 ReID 进程已关闭")
        valid, crops = [], []

        def infer():
            for det, feature in zip(valid, self._request(crops)):
                if np.any(feature):
                    det.feature = feature.copy()
            valid.clear()
            crops.clear()

        for det in detections:
            det.feature = None
            crop = reid.crop_box(frame, det.box)
            if crop is not None:
                valid.append(det)
                crops.append(crop.transpose(2, 0, 1))
                if len(crops) == reid.BATCH:
                    infer()
        if crops:
            infer()

    def close(self, force=False):
        proc, self._child = self._child, None
        if proc is None:
            return
        if force and proc.poll() is None:
            proc.kill()
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        finally:
            self._io.shutdown()
            proc.stdout.close()


if __name__ == "__main__":
    sys.exit(_serve(sys.stdin.buffer, _output))
