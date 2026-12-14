import importlib.util
import unittest
from pathlib import Path

import torch
from torch import nn


source = Path(__file__).resolve().parents[1] / "utils" / "fp16_heads.py"
spec = importlib.util.spec_from_file_location("fp16_heads", source)
heads = importlib.util.module_from_spec(spec)
spec.loader.exec_module(heads)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class OptimizedHeadsTest(unittest.TestCase):
    @torch.no_grad()
    def test_activation(self):
        self.assertIsNotNone(heads._activation_kernel())
        for width in (7, 64, 128, 256):
            x = torch.randn(257, width, device="cuda")
            b = torch.randn(width, device="cuda")
            self.assertTrue(torch.equal(heads.relu_half(x), x.relu().half()))
            self.assertTrue(torch.equal(heads.relu_half(x, b), (x + b).relu().half()))

    @torch.no_grad()
    def test_weight_repacked_on_each_call(self):
        layer = heads.FP16HeadLinear(64, 3).cuda()
        x = torch.randn(103, 64, device="cuda")
        reference = layer(x)
        first, second = layer._packed_weight(), layer._packed_weight()
        self.assertNotEqual(first.data_ptr(), second.data_ptr())
        self.assertFalse(hasattr(layer, "_fp16_cache"))
        self.assertEqual(first.shape, (8, 64))
        self.assertTrue(torch.equal(first[:3], layer.weight.half()))
        self.assertEqual(torch.count_nonzero(first[3:]).item(), 0)
        saved = {k: v.clone() for k, v in layer.state_dict().items()}
        self.assertEqual(set(saved), {"weight", "bias"})
        layer.weight.zero_()
        self.assertTrue(torch.equal(layer(x), layer.bias.expand_as(reference)))
        layer.load_state_dict(saved, strict=True)
        self.assertTrue(torch.equal(layer(x), reference))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.assertTrue(torch.equal(layer(x), reference))

    def test_training(self):
        layer = heads.FP16HeadLinear(64, 4).cuda()
        ref = nn.Linear(64, 4).cuda()
        ref.load_state_dict(layer.state_dict(), strict=True)
        x = torch.randn(11, 64, device="cuda", requires_grad=True)
        for mod in (layer, ref):
            mod(x).sum().backward()
        self.assertTrue(torch.equal(layer.weight.grad, ref.weight.grad))
        self.assertTrue(torch.equal(layer.bias.grad, ref.bias.grad))

    @torch.inference_mode()
    def test_shared_input_matches_sequential(self):
        x = torch.randn(97, 128, device="cuda")
        shared = heads.prepare_hidden(x)
        for channels in (1, 3, 4, 48):
            model = nn.Sequential(
                nn.ReLU(), heads.FP16HeadLinear(128, 128),
                nn.ReLU(), heads.FP16HeadLinear(128, channels),
            ).cuda()
            self.assertTrue(torch.equal(heads.run_head(model, shared), model(x)))


if __name__ == "__main__":
    unittest.main()
