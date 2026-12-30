"""CPU-only checks with synthetic clips. No trained weights or downloads."""

import unittest

try:
    import torch
    from torch.nn import functional as F
    from pairgait.models import build_model, encode, losses
except ModuleNotFoundError as exc:
    if exc.name not in ("torch", "torchvision"):
        raise
    raise unittest.SkipTest("Install torch and torchvision for encoder checks") from exc


class MatcherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        generator = torch.Generator().manual_seed(8)
        cls.frames = torch.randn(4, 3, 3, 64, 64, generator=generator)
        cls.valid = torch.tensor([[0, 1, 1], [1, 0, 1], [0, 0, 1], [1, 1, 0]],
                                 dtype=torch.bool)
        cls.labels = torch.tensor([1, 1, 2, 2])

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_initialization(self):
        sizes = {"R": 653376, "E": 664896, "tcn_E": 653376,
                 "fir_E": 668736, "set_R": 653120}
        for name, size in sizes.items():
            model = build_model(name)
            self.assertEqual(sum(p.numel() for p in model.parameters()), size)
        state = build_model("E").state_dict()
        for arm in ("B", "V", "D"):
            for key, value in build_model(arm).state_dict().items():
                self.assertTrue(torch.equal(value, state[key]), key)

    def test_fir_and_ssm_agree_before_training(self):
        a = build_model("E").eval()
        b = build_model("fir_E").eval()
        for left, right in zip(a.temporal, b.temporal):
            self.assertEqual(tuple(right.kernel.shape), (128, 63))
            torch.testing.assert_close(left.kernel(), right.kernel)
        torch.testing.assert_close(encode(a, self.frames, self.valid),
                                   encode(b, self.frames, self.valid))

    def test_single_frame_training_and_retrieval(self):
        model = build_model("R")
        ref = build_model("R")
        x, mask = self.frames, self.valid
        first = x[torch.arange(len(x)), mask.long().argmax(1)][:, None]
        actual = losses(model, x, mask, self.labels)
        expected = losses(ref, first, torch.ones_like(mask[:, :1]), self.labels)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b)

        model.eval()
        with torch.no_grad():
            valid = x[mask][:, None]
            _, feats = model(valid, torch.ones(valid.shape[:2], dtype=torch.bool))
            clips = feats.split(mask.sum(1).tolist())
            mean = F.normalize(torch.stack([f.mean(0) for f in clips]), dim=1)
        torch.testing.assert_close(encode(model, x, mask), mean)

    def test_invalid_frames_never_reach_spatial_encoder(self):
        model = build_model("E").eval()
        altered = self.frames.clone()
        altered[~self.valid] = float("nan")
        with torch.no_grad():
            parts = model.sequence(altered, self.valid)
        self.assertEqual(tuple(parts.shape), (4, 3, 16, 128))
        self.assertTrue((parts[~self.valid] == 0).all())
        descriptor = encode(model, altered, self.valid)
        self.assertEqual(tuple(descriptor.shape), (4, 2048))
        torch.testing.assert_close(descriptor, encode(model, self.frames, self.valid))
        torch.testing.assert_close(descriptor.norm(dim=1), torch.ones(4))
        with self.assertRaises(ValueError):
            encode(model, self.frames, torch.zeros_like(self.valid))
        with self.assertRaises(ValueError):
            encode(model.train(), self.frames, self.valid)

    def test_temporal_gradients(self):
        model = build_model("E")
        ce, triplet = losses(model, self.frames, self.valid, self.labels)
        (ce + triplet).backward()
        for block in model.temporal:
            for param in (block.raw_frequency, block.raw_decay, block.coefficients):
                self.assertTrue(torch.isfinite(param.grad).all())
                self.assertGreater(param.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
