"""Live ReID protocol tests. No camera, model files or OpenVINO are required."""
import io
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

from app import live_reid as live
from app.single_tracking import Detection


class LiveReIDTests(unittest.TestCase):
    def test_crops_order_small_boxes_and_batches(self):
        model = object.__new__(live.LiveReID)
        model._child = unittest.mock.Mock()
        model._child.poll.return_value = None
        calls = []

        def compute(crops):
            calls.append(len(crops))
            self.assertEqual(crops[0].shape, (3, 256, 128))
            np.testing.assert_array_equal(crops[0][:, 5, 5], [10, 70, 120])
            return np.eye(len(crops), live.reid.DIM, dtype=np.float32)

        model._request = compute
        frame = np.full((96, 60, 3), (10, 70, 120), np.uint8)
        rows = [Detection((0, 0, 50, 80), .9) for _ in range(live.reid.BATCH + 2)]
        rows.insert(1, Detection((0, 0, 2, 4), .8, np.ones(1)))
        model.describe(frame, [])
        model.describe(frame, rows)
        self.assertEqual(calls, [live.reid.BATCH, 2])
        self.assertIsNone(rows[1].feature)
        self.assertEqual(rows[2].feature[1], 1.)
        self.assertEqual(rows[-1].feature[1], 1.)

    @patch.object(live.reid, "verify_model")
    @patch.object(live.reid, "_compile")
    def test_child_normalization_and_parent_eof(self, compile_model, verify):
        def evaluate(inputs):
            batch, = inputs
            result = np.zeros((len(batch), live.reid.DIM), np.float32)
            result[:, :3] = batch[:, :, 0, 0]
            return [result]

        compile_model.return_value = evaluate
        data = np.zeros((2, 3, 256, 128), np.uint8)
        data[0, :, 0, 0] = [3, 4, 0]
        data[1, :, 0, 0] = [0, 0, 5]
        stream = io.BytesIO(live._COUNT.pack(2) + data.tobytes())
        output = io.BytesIO()
        self.assertEqual(live._serve(stream, output), 0)
        verify.assert_called_once()
        compile_model.assert_called_once_with(batch_size=-1)
        output.seek(0)
        self.assertEqual(output.read(8), live._COUNT.pack(0) + live._COUNT.pack(2))
        vectors = np.frombuffer(output.read(), "<f4").reshape(2, live.reid.DIM)
        np.testing.assert_allclose(vectors[:, :3], [[.6, .8, 0], [0, 0, 1]])

    def test_model_errors_have_bounded_response(self):
        output = io.BytesIO()
        with patch.object(live.reid, "verify_model", side_effect=ValueError("模型文件缺失")):
            self.assertEqual(live._serve(io.BytesIO(), output), 1)
        output.seek(0)
        size, = live._COUNT.unpack(output.read(4))
        self.assertLess(size, 0)
        self.assertEqual(output.read(-size).decode("utf-8"), "模型文件缺失")

    def _child(self, program):
        spawn = subprocess.Popen

        def stub(command, **kwargs):
            return spawn([sys.executable, "-I", "-B", "-c", program], **kwargs)

        with patch.object(live.subprocess, "Popen", side_effect=stub):
            return live.LiveReID(sys.executable)

    def test_early_process_exit(self):
        with self.assertRaisesRegex(RuntimeError, "ReID"):
            self._child("raise SystemExit(1)")

    def test_stalled_backend_during_write(self):
        model = self._child("import sys,time;sys.stdout.buffer.write(bytes(4));"
                            "sys.stdout.buffer.flush();time.sleep(10)")
        proc = model._child
        try:
            crop = np.zeros((3, 256, 128), np.uint8)
            with self.assertRaisesRegex(RuntimeError, "超时"):
                model._request([crop] * 8, timeout=.25)
            self.assertIsNotNone(proc.poll())
            self.assertTrue(proc.stdin.closed and proc.stdout.closed)
        finally:
            model.close()
            model.close()
