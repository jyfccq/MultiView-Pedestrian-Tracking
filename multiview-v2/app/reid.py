"""Local crop descriptors for Wildtrack and imported videos."""
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from zipfile import BadZipFile

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[1]
MODEL = APP / "resources" / "reid" / "person-reidentification-retail-0288.xml"
RUNTIME = APP.parent / "ReID_runtime"
CACHE = APP.parent / "ReID_cache"
DIM = 256
BATCH = 32
# The assignment cost uses centimetres. In the appearance term a difference
# of 0.10 cosine points has the same cost as 23 cm of prediction error.
APPEARANCE_WEIGHT = 230.
NEUTRAL_SIMILARITY = .45
HISTORY_WEIGHT = .80
RECOVERY_SIMILARITY = .70
CHECKSUMS = {
    ".xml": "25082c8e783ad358396039d6c3969f9d862512de0cd3dd87b23c2e5790fabc64e288336e5d42369fcc4c347be15c19f2",
    ".bin": "ffc5956253b60f9fac52189976a2ceba2b69288715b35caeff05238840b6e87dcc314d777b612c54d55d976988d6b9d9",
}


def _compile(batch_size=BATCH):
    if RUNTIME.is_dir() and str(RUNTIME) not in sys.path:
        sys.path.append(str(RUNTIME))
    try:
        import openvino as ov
    except (ImportError, OSError) as exc:
        raise RuntimeError("当前 Python 缺少可用的 OpenVINO 运行库，请检查 ReID_runtime。") from exc
    core = ov.Core()
    model = core.read_model(str(MODEL))
    model.reshape([batch_size, 3, 256, 128])
    return core.compile_model(model, "CPU", {"INFERENCE_NUM_THREADS": 8, "NUM_STREAMS": 1})


def crop_box(image, box):
    """The same BGR preprocessing for an in-memory frame and a dataset still."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2)))
    if x2-x1 < 8 or y2-y1 < 24:
        return None
    return cv2.resize(image[y1:y2, x1:x2], (128, 256), interpolation=cv2.INTER_LINEAR)


def infer_batch(compiled, batch, count):
    features = compiled([batch])[0][:count]
    if not np.isfinite(features).all() or features.shape != (count, DIM):
        raise ValueError("ReID 模型输出格式异常")
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, 1.e-8)


def _crop(job):
    path, boxes = job
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图像 {path}")
    crops = []
    for index, box in boxes:
        crop = crop_box(image, box)
        if crop is not None:
            crops.append((index, crop))
    return crops


def _extract(jobs, size, compiled, cancelled, progress):
    vectors = np.zeros((size, DIM), np.float16)
    batch = np.zeros((BATCH, 3, 256, 128), np.uint8)
    indices = []

    def infer():
        vectors[indices] = infer_batch(compiled, batch, len(indices))
        indices.clear()

    # Bound queued decoded images so a full sequence never resides in memory.
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = deque()
        work = iter(jobs)
        for i in range(len(jobs)):
            while len(pending) < 8:
                job = next(work, None)
                if job is None:
                    break
                pending.append(pool.submit(_crop, job))
            for index, crop in pending.popleft().result():
                if cancelled is not None and cancelled.is_set():
                    return None
                batch[len(indices)] = crop.transpose(2, 0, 1)
                indices.append(index)
                if len(indices) == BATCH:
                    infer()
            if i % 14 == 0:
                progress(i)
    if indices:
        infer()
    return vectors


def _jobs(cfg, observations, mapping, frames, source):
    """Key by original frame, image-folder camera and within-camera detection number."""
    folder = Path(cfg["image_dir"])
    digest = hashlib.sha256()
    digest.update(repr(("omz0288-bgr-v1", source, tuple(mapping), tuple(frames))).encode())
    keys, jobs = [], []
    for frame in frames:
        boxes = defaultdict(list)
        for det in observations[frame]:
            cam = mapping[det.camera]-1
            box = tuple(map(float, det.pixel_box))
            keys.append((frame, cam, len(boxes[cam])+1))
            boxes[cam].append((len(keys)-1, box))
        for cam in sorted(boxes):
            name = str(frame).zfill(cfg.get("frame_digits", 8)) + cfg.get("image_ext", ".png")
            path = folder / f"C{cam+1}" / name
            stat = path.stat()
            digest.update(repr((str(path), stat.st_size, stat.st_mtime_ns, boxes[cam])).encode())
            jobs.append((path, boxes[cam]))
    return keys, jobs, digest.hexdigest()


def _read(path, count):
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            data = archive["embeddings"]
        if data.shape == (count, DIM) and data.dtype == np.float16 and np.isfinite(data).all():
            return data
    except (ValueError, KeyError, EOFError, OSError, BadZipFile):
        pass
    return None


def _write(path, vectors):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        temporary = Path(f.name)
    try:
        np.savez(temporary, embeddings=vectors)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def verify_model():
    for suffix, expected in CHECKSUMS.items():
        path = MODEL.with_suffix(suffix)
        if not path.is_file() or hashlib.sha384(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"ReID 模型文件缺失或校验失败：{path.name}")


def descriptors(cfg, observations, mapping, source, cancelled=None, progress=None):
    """Reuse only matching numeric feature caches. Camera mapping and box order matter."""
    verify_model()
    progress = progress or (lambda _: None)
    progress("ReID 正在检查本地特征")
    frames = sorted(observations)
    output = {}
    compiled = None
    for start in range(0, len(frames), 20):
        if cancelled is not None and cancelled.is_set():
            return None
        chunk = frames[start:start+20]
        keys, jobs, digest = _jobs(cfg, observations, mapping, chunk, source)
        path = CACHE / f"{digest}.npz"
        vectors = _read(path, len(keys))
        if vectors is None:
            if compiled is None:
                progress("ReID 首次提取外观特征，正在加载本地模型")
                compiled = _compile()

            def update(i):
                completed = start + int(len(chunk)*i/max(len(jobs), 1))
                progress(f"ReID 正在提取外观特征  {completed} / {len(frames)} 帧")

            vectors = _extract(jobs, len(keys), compiled, cancelled, update)
            if vectors is None or (cancelled is not None and cancelled.is_set()):
                return None
            _write(path, vectors)
        for key, vector in zip(keys, vectors.astype(np.float32)):
            output[key] = vector
    progress("ReID 正在匹配运动和外观特征")
    return output


def _unit(v):
    norm = float(np.linalg.norm(v))
    return v/norm if norm > 1.e-6 else None


def group_features(groups, descriptors_by_box):
    """One normalized descriptor per group, keyed within the original frame."""
    result = {}
    for f, items in groups.items():
        for group in items:
            vectors = [descriptors_by_box.get((f, p.camera, p.number)) for p in group.members]
            vectors = [v for v in vectors if v is not None]
            if vectors:
                vector = _unit(sum(vectors))
                if vector is not None:
                    result[f, group.label] = vector
    return result


def blend(previous, observation):
    if previous is None:
        return observation
    if observation is None:
        return previous
    return _unit(previous*HISTORY_WEIGHT + observation*(1.-HISTORY_WEIGHT))


def apply_appearance(tracks, groups, frame, looks, cost, allowed, long_gap):
    """Modify only eligible costs. Long-gap recovery requires positive evidence."""
    rows = [(i, t.profile) for i, t in enumerate(tracks) if t.profile is not None]
    cols = [(j, looks[frame, g.label]) for j, g in enumerate(groups) if (frame, g.label) in looks]
    similarities = np.full(cost.shape, NEUTRAL_SIMILARITY)
    if rows and cols:
        ii, a = zip(*rows)
        jj, b = zip(*cols)
        sim = np.einsum("ik,jk->ij", np.asarray(a), np.asarray(b))
        similarities[np.ix_(ii, jj)] = np.clip(sim, -1., 1.)
    allowed &= ~long_gap | (similarities >= RECOVERY_SIMILARITY)
    cost += APPEARANCE_WEIGHT*(NEUTRAL_SIMILARITY-similarities)
