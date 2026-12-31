"""CPU checks for fractional frame interpolation. A linear blend stands in for RIFE."""
import sys
import unittest
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

import t8_video


class Blend:
    pad_align = 8

    def __init__(self):
        self.extracted = 0

    def memory_used_forward(self, shape, dtype):
        return 0

    def extract_features(self, frame):
        self.extracted += 1
        return frame

    def __call__(self, first, second, timestep, cache):
        assert cache["img0"] is first and cache["img1"] is second
        assert timestep.shape == (1, 1, *first.shape[2:])
        return first * (1 - timestep) + second * timestep


def _pad(image, patch, padding_mode):
    pad = [-size % step for size, step in zip(image.shape[2:], patch)]
    return torch.nn.functional.pad(image, (0, pad[1], 0, pad[0]), mode=padding_mode)


class InterpolateToFPSTests(unittest.TestCase):
    def setUp(self):
        self.net = Blend()
        self.model = SimpleNamespace(model=self.net, load_device=torch.device("cpu"), model_dtype=lambda: torch.float32)
        names = ("comfy", "comfy.model_management", "comfy.utils", "comfy.ldm", "comfy.ldm.common_dit")
        fakes = {name: ModuleType(name) for name in names}
        fakes["comfy"].model_management = fakes["comfy.model_management"]
        fakes["comfy"].utils = fakes["comfy.utils"]
        fakes["comfy.model_management"].load_models_gpu = Mock()
        fakes["comfy.model_management"].intermediate_device = lambda: torch.device("cpu")
        fakes["comfy.utils"].ProgressBar = Mock()
        fakes["comfy.ldm.common_dit"].pad_to_patch_size = _pad
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(sys.modules, fakes))
        self.run_node = t8_video.T8InterpolateToFPS().run

    @staticmethod
    def ramp(frames):
        """Brightness equals the frame number, so a value reads back as a source position."""
        return (torch.arange(frames) / frames).view(-1, 1, 1, 1).expand(-1, 10, 13, 3).contiguous()

    def test_fractional_rate_keeps_duration_and_timing(self):
        source = self.ramp(65)
        images, fps = self.run_node(self.model, source, 12.5, 16.0)
        self.assertEqual((images.shape, fps), ((83, 10, 13, 3), 16.0))
        self.assertAlmostEqual(83 / 16, 65 / 12.5, delta=.5 / 16)
        positions = (torch.arange(83) * 12.5 / 16).clamp(max=64)
        torch.testing.assert_close(images[:, 0, 0, 0] * 65, positions, atol=.021, rtol=0)
        # Each source frame is encoded at most once.
        self.assertLessEqual(self.net.extracted, 65)

    def test_aligned_frames_are_copied(self):
        source = torch.rand(5, 10, 13, 3)
        images, _ = self.run_node(self.model, source, 8.0, 16.0)
        self.assertTrue(torch.equal(images[:9:2], source))

    def test_high_enough_rate_or_single_frame_passes_through(self):
        for source, rate in ((self.ramp(4), 20.0), (self.ramp(4), 16.0), (self.ramp(1), 12.5)):
            images, fps = self.run_node(self.model, source, rate, 16.0)
            self.assertIs(images, source)
            self.assertEqual(fps, rate)
        self.assertEqual(self.net.extracted, 0)


if __name__ == "__main__":
    unittest.main()
