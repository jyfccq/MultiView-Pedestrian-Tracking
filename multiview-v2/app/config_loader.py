"""YAML configuration loader for multiview-v2."""

import yaml
from pathlib import Path


def load_config_file(path):
    """Interpret ./ and ../ paths relative to the YAML file, even in nested sources."""
    path = Path(path).resolve()

    def resolve(value):
        if isinstance(value, dict):
            return {key: resolve(v) for key, v in value.items()}
        if isinstance(value, list):
            return [resolve(v) for v in value]
        if isinstance(value, str) and value.startswith(("./", "../")):
            return str((path.parent / value).resolve())
        return value

    return resolve(yaml.safe_load(path.read_text(encoding="utf-8")))


class Config:
    """Singleton config loaded from config.yaml."""

    _instance = None

    def __init__(self, config_path: str = None):
        if config_path is None:
            config_path = Path(__file__).parent.parent / "config.yaml"
        self._data = load_config_file(config_path)

    @classmethod
    def instance(cls, config_path: str = None):
        if cls._instance is None:
            cls._instance = cls(config_path)
        return cls._instance

    def get(self, *keys, default=None):
        """Get nested config value: config.get('paths', 'video_dir')"""
        d = self._data
        for k in keys:
            if isinstance(d, dict):
                d = d.get(k)
            else:
                return default
        return d if d is not None else default

    @property
    def camera_count(self) -> int:
        return self.get("cameras", "count", default=6)

    @property
    def video_dir(self) -> str:
        return self.get("paths", "video_dir", default="")

    @property
    def top_image(self) -> str:
        return self.get("paths", "top_image", default="")

    @property
    def parameter_file(self) -> str:
        return self.get("paths", "parameter_file", default="")

    @property
    def rcnn_results(self) -> str:
        return self.get("paths", "rcnn_results", default="")

    @property
    def mask_dir(self) -> str:
        return self.get("paths", "mask_dir", default="")

    @property
    def output_dir(self) -> str:
        return self.get("paths", "output_dir", default="")

    @property
    def fps(self) -> float:
        return self.get("video", "fps", default=37.5)
