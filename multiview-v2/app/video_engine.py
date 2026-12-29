"""Video engine: frame extraction and playback."""

import os
import cv2
import numpy as np
from pathlib import Path
from PyQt5.QtCore import QThread, pyqtSignal, QMutex, QMutexLocker
from app.config_loader import Config
from app.utils import imwrite_safe, imread_safe


class VideoEngine:
    """Handles video reading, frame extraction, and playback."""

    def __init__(self):
        self.cfg = Config.instance()
        self.play_captures = []
        self.video_urls = []
        self.fps = self.cfg.fps
        self._thread = None

    def discover_videos(self) -> list[str]:
        """Find all .avi files in the video directory."""
        video_dir = self.cfg.video_dir
        if not os.path.exists(video_dir):
            return []
        self.video_urls = sorted([
            os.path.join(video_dir, f)
            for f in os.listdir(video_dir)
            if f.endswith(".avi")
        ])
        return self.video_urls

    def extract_frames(self, output_dir: str, frame_offset: int = 0) -> list[str]:
        """Extract all frames from videos to BMP files. Returns list of output folder paths."""
        self.discover_videos()
        folders = []
        total_frames = 0
        for url in self.video_urls:
            vc = cv2.VideoCapture(url)
            video_size = int(vc.get(cv2.CAP_PROP_FRAME_COUNT))
            folder_name = Path(url).stem
            folder_path = os.path.join(output_dir, folder_name)
            os.makedirs(folder_path, exist_ok=True)
            count = 0
            for i in range(video_size):
                ret, frame = vc.read()
                if not ret:
                    break
                fname = os.path.join(folder_path, f"{i + frame_offset}.bmp")
                imwrite_safe(fname, frame)
                count += 1
            vc.release()
            total_frames = count
            folders.append(folder_path)
        return folders

    def open_captures(self):
        """Open video captures for playback."""
        for _ in self.video_urls:
            self.play_captures.append(cv2.VideoCapture())

    def start_playback(self, start_index: int, thread: "PlaybackThread"):
        """Seek and start playback from a frame index."""
        curr_frame = start_index * 10
        for cap in self.play_captures:
            cap.open(url) if cap else None  # will be handled by caller
        thread.fps = self.fps
        thread.start()


class PlaybackThread(QThread):
    """Background thread for video playback."""
    frame_ready = pyqtSignal(list, int)  # frames, index

    def __init__(self, engine: VideoEngine):
        super().__init__()
        self.engine = engine
        self.stopped = True
        self.mutex = QMutex()
        self.fps = 37.5
        self._index = 0

    def run(self):
        with QMutexLocker(self.mutex):
            self.stopped = False
        while True:
            if self.stopped:
                return
            frames = []
            ok = False
            for cap in self.engine.play_captures:
                ret, frame = cap.read()
                if ret:
                    frames.append(frame)
                    ok = True
                else:
                    frames.append(None)
            if not ok:
                break
            self._index += 1
            self.frame_ready.emit(frames, self._index)
            self.msleep(int(1000 / self.fps))

    def stop(self):
        with QMutexLocker(self.mutex):
            self.stopped = True

    @property
    def current_index(self) -> int:
        return self._index
