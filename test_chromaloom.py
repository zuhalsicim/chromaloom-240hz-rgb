#!/usr/bin/env python3
"""Unit tests for ChromaLoom 240Hz 64-zone OpenCL perceptual bias-light & Adalight encoder."""

import unittest
import numpy as np

from chromaloom_opencl import (
    NUM_ZONES,
    ChromaLoomEngine,
    build_64zone_perimeter_rects,
    encode_adalight_packet,
    encode_usb_hid_rgb_report,
    synthesize_holiday_aurora_4k_frame,
)


class ChromaLoomTests(unittest.TestCase):
    def test_64zone_clockwise_perimeter_coverage(self) -> None:
        rects = build_64zone_perimeter_rects(3840, 2160)
        self.assertEqual(rects.shape, (NUM_ZONES, 4))
        self.assertTrue(np.all(rects[:, 2] > rects[:, 0]))
        self.assertTrue(np.all(rects[:, 3] > rects[:, 1]))

    def test_adalight_wire_protocol_checksum(self) -> None:
        rgb = np.full((NUM_ZONES, 3), 128, dtype=np.uint8)
        pkt = encode_adalight_packet(rgb)
        self.assertEqual(len(pkt), 6 + NUM_ZONES * 3)
        self.assertEqual(pkt[:3], b"Ada")
        hi, lo, chk = pkt[3], pkt[4], pkt[5]
        self.assertEqual((hi << 8) | lo, NUM_ZONES - 1)
        self.assertEqual(chk, hi ^ lo ^ 0x55)

    def test_usb_hid_64byte_feature_report_xor_crc(self) -> None:
        rgb = np.arange(NUM_ZONES * 3, dtype=np.uint8).reshape(NUM_ZONES, 3)
        rep = encode_usb_hid_rgb_report(rgb)
        self.assertEqual(len(rep), 64)
        xor_all = 0
        for b in rep:
            xor_all ^= b
        self.assertEqual(xor_all, 0)

    def test_opencl_4k_frame_integrator_runs_cleanly(self) -> None:
        eng = ChromaLoomEngine(width=640, height=360, prefer_opencl=True)
        frame = synthesize_holiday_aurora_4k_frame(640, 360, phase=0.3)
        zones, dt = eng.process_frame(frame)
        self.assertEqual(zones.shape, (NUM_ZONES, 3))
        self.assertGreater(int(np.max(zones)), 50)
        self.assertGreater(dt, 0.0)


if __name__ == "__main__":
    unittest.main()
