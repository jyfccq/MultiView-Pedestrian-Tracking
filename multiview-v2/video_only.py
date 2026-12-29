"""Open the local video workflow without loading any multi-camera dataset."""
from importlib.util import find_spec
import sys

from PyQt5.QtWidgets import QApplication, QWidget

from app.config_loader import Config
from app.reid import MODEL, RUNTIME
from app.video_dialog import VideoDialog


def create_dialog(owner):
    owner.cfg = Config.instance()
    dialog = VideoDialog(owner)
    # A fresh checkout can track by motion without optional ReID resources.
    has_weights = MODEL.is_file() and MODEL.with_suffix(".bin").is_file()
    has_runtime = (RUNTIME / "openvino").is_dir() or find_spec("openvino") is not None
    if not (has_weights and has_runtime):
        dialog.reid_btn.setChecked(False)
        dialog.reid_btn.setToolTip("ReID 需要 OpenVINO 和本地外观模型，当前默认使用运动跟踪。")
    return dialog


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("multiview-v2")
    # VideoDialog obtains its config from a QWidget parent. Keep the owner
    # alive without constructing MainWindow or initializing DatasetManager.
    owner = QWidget()
    dialog = create_dialog(owner)
    dialog.finished.connect(app.quit)
    dialog.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
