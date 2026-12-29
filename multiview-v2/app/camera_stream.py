"""Live input with bounded latency. The reader owns its OpenCV device."""
from threading import Condition, Event, Thread
import os
import time

import cv2


RECORD_FPS = 25.0


def watch_dialog():
    """QProcess owns this pipe. EOF also stops capture if the GUI disappears."""
    lost = Event()

    def monitor():
        try:
            os.read(0, 1)
        except OSError:
            pass
        finally:
            lost.set()

    Thread(target=monitor, name="dialog-watch", daemon=True).start()
    return lost


class CameraStream:
    """Only the newest camera frame is queued, even if inference falls behind."""

    def __init__(self, index, backend, cancelled):
        self.index = index
        self.backend = backend
        self.cancelled = cancelled
        self.closing = Event()
        self.change = Condition()
        self.latest = None
        self.error = ""
        self.started = None
        self.reader = Thread(target=self._capture, name="camera-reader", daemon=True)
        self.reader.start()

    def _capture(self):
        cap = None
        try:
            if self.closing.is_set() or self.cancelled():
                return
            api = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "auto": cv2.CAP_ANY}
            cap = cv2.VideoCapture(self.index, api[self.backend])
            if not cap.isOpened():
                raise RuntimeError(f"无法打开摄像头 {self.index}。请检查是否被占用、设备编号和系统相机权限。")
            if self.closing.is_set() or self.cancelled():
                return
            # A request only. Infer and write at the size the device actually supplies.
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            failures = 0
            while not self.closing.is_set():
                ok, frame = cap.read()
                stamp = time.monotonic()
                if not ok or frame is None or not frame.size:
                    failures += 1
                    if failures >= 6:
                        raise RuntimeError("摄像头未返回画面，可能已断开或正在被其他程序占用。")
                    self.closing.wait(.05)
                    continue
                failures = 0
                with self.change:
                    self.latest = (stamp, frame)
                    self.change.notify()
        except Exception as exc:
            with self.change:
                self.error = str(exc) or "摄像头读取失败。"
                self.change.notify()
        finally:
            if cap is not None:
                cap.release()

    def read(self, next_slot):
        """Return (image, elapsed seconds, MP4 frame index), or None on stop."""
        deadline = time.monotonic() + (15. if self.started is None else 4.)
        while not self.cancelled():
            with self.change:
                pair, self.latest = self.latest, None
                if pair is None:
                    if self.error:
                        raise RuntimeError(self.error)
                    if time.monotonic() > deadline:
                        raise RuntimeError("等待摄像头画面超时。请检查设备或切换采集接口。")
                    self.change.wait(.05)
                    continue
            stamp, frame = pair
            if self.started is None:
                self.started = stamp
            elapsed = stamp - self.started
            slot = round(elapsed * RECORD_FPS)
            if slot >= next_slot:
                if slot - next_slot > 10 * RECORD_FPS:
                    raise RuntimeError("采集间隔过长，已结束本次录制。")
                return frame, elapsed, slot
        return None

    def close(self):
        self.closing.set()
        # Some device drivers can block in open/read. Never race read() with release().
        self.reader.join(timeout=1.5)
