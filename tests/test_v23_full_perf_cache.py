"""Regression checks for bounded reuse and benchmark parity accounting."""

import unittest
from pathlib import Path

import numpy as np

from scripts.v23_full_perf_cache import ByteLRU, cache_view, sample_hash


class CacheProbeTests(unittest.TestCase):
    def test_lru_limits_bytes_and_preserves_recent_rows(self):
        cache = ByteLRU(8)
        load = lambda: np.ones(4, dtype=np.uint8)
        first = cache.read("first", load)
        second = cache.read("second", load)
        self.assertIs(cache.read("first", load), first)
        self.assertFalse(first.flags.writeable)
        cache.read("third", load)
        self.assertIsNot(cache.read("second", load), second)
        self.assertEqual((cache.hits, cache.misses, cache.peak_bytes), (1, 4, 8))

    def test_supervision_change_changes_fingerprint(self):
        occupied = np.array([[True, False]])
        free = np.array([[False, True]])
        label = {"occ": occupied, "free": free, "unknown": ~(occupied | free)}
        before = sample_hash(({}, occupied, label))
        after = sample_hash(({}, occupied, {**label, "free": ~free}))
        self.assertNotEqual(before, after)

    def test_anchor_and_sector_are_part_of_disk_lookup(self):
        root = Path("cache")
        raw = cache_view(root, "sweep", "one", None)
        self.assertNotEqual(raw, cache_view(root, "sweep", "two", None))
        self.assertNotEqual(raw, cache_view(root, "sweep", "one", 0.0))
