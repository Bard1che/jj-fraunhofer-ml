"""Ghatak 缺瓣诊断：缺测不能补零，红线遮挡不能当热图信号。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from check_ghatak_lobes import blue_slice, central_channel_bound, current_ranges, flat_tail


class GhatakLobesTest(unittest.TestCase):
    def test_fixed_windows_preserve_zero_and_ignore_outside_peak(self):
        points = [(4.62, 0), (4.75, 3), (5.1, 50), (5.96, 18), (6.03, 21), (7.4, 24)]
        self.assertEqual(current_ranges(points), [(0, 3), (18, 21), (24, 24)])
        with self.assertRaisesRegex(ValueError, "5.9"):
            current_ranges(points[:3])

    def test_central_channel_needs_zero_field_reference(self):
        with self.assertRaisesRegex(ValueError, "零场"):
            central_channel_bound([(0.1, 150), (4.7, 3), (6.0, 20), (7.4, 24)])
        bound, fifth = central_channel_bound([(0, 150), (4.7, 3), (6.0, 20), (7.4, 24)])
        self.assertLess(bound, fifth)

    def test_flat_tail_starts_after_last_change(self):
        self.assertEqual(flat_tail([(0, 10), (1, 0), (2, 10), (3, 10)]), (2, 2))

    def test_blue_slice_uses_raw_pixels_and_marks_obscured_columns(self):
        blue, red, white = (0, 0, 190), (200, 30, 20), (255, 255, 255)
        fields = [4.65, 4.72, 5.2, 5.96, 6.05, 7.45]
        image = [[white, red, blue, blue, blue, red]] + [[blue] * 6] * 8
        self.assertEqual(blue_slice(fields, image, 1.0), (8.0, [(0, 1, 2), (2, 0, 2), (0, 1, 1)]))
        with self.assertRaisesRegex(ValueError, "范围"):
            blue_slice(fields, image[:2], 1.0)
