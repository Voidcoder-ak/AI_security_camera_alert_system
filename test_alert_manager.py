"""
Minimal sanity tests for AlertManager's cooldown and burst-sampling logic.
Run with: python -m pytest test_alert_manager.py -v
(or just: python test_alert_manager.py)
"""

import os
import time
import tempfile
import unittest

import config
from alert_manager import AlertManager


class TestCooldown(unittest.TestCase):
    def setUp(self):
        # Use a throwaway DB/snapshot/clip location for each test run.
        self._tmpdir = tempfile.mkdtemp()
        config.DB_PATH = os.path.join(self._tmpdir, "events.db")
        config.SNAPSHOT_DIR = os.path.join(self._tmpdir, "snapshots")
        config.CLIP_DIR = os.path.join(self._tmpdir, "clips")
        config.ALERT_COOLDOWN_SECONDS = 1  # short, so tests run fast
        self.manager = AlertManager()

    def test_first_capture_is_always_allowed(self):
        self.assertTrue(self.manager.start_capture())

    def test_second_capture_blocked_during_cooldown(self):
        self.assertTrue(self.manager.start_capture())
        self.assertFalse(self.manager.start_capture())

    def test_capture_allowed_again_after_cooldown_expires(self):
        self.assertTrue(self.manager.start_capture())
        time.sleep(config.ALERT_COOLDOWN_SECONDS + 0.1)
        self.assertTrue(self.manager.start_capture())

    def test_seconds_until_ready_counts_down(self):
        self.manager.start_capture()
        remaining = self.manager.seconds_until_ready()
        self.assertGreater(remaining, 0)
        self.assertLessEqual(remaining, config.ALERT_COOLDOWN_SECONDS)


class TestBurstSampling(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.mkdtemp()
        config.DB_PATH = os.path.join(self._tmpdir, "events.db")
        config.SNAPSHOT_DIR = os.path.join(self._tmpdir, "snapshots")
        config.CLIP_DIR = os.path.join(self._tmpdir, "clips")
        config.BURST_MAX_FRAMES = 4
        self.manager = AlertManager()

    def _fake_frames(self, n):
        import numpy as np
        # Small solid-color frames are enough; we're testing selection
        # logic, not image content.
        return [(float(i), np.ones((10, 10, 3), dtype="uint8")) for i in range(n)]

    def test_burst_respects_max_frame_count(self):
        frames = self._fake_frames(20)
        paths = self.manager._save_burst(frames, "test_event")
        self.assertEqual(len(paths), config.BURST_MAX_FRAMES)
        for p in paths:
            self.assertTrue(os.path.exists(p))

    def test_burst_returns_all_frames_when_fewer_than_max(self):
        frames = self._fake_frames(2)
        paths = self.manager._save_burst(frames, "test_event")
        self.assertEqual(len(paths), 2)


if __name__ == "__main__":
    unittest.main()