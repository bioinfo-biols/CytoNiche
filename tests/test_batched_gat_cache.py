"""Regression checks for independent neighborhood graphs and cache growth.

Run with: python -m unittest discover -s tests -p test_batched_gat_cache.py
"""
import importlib.util
from pathlib import Path
import unittest

import torch

SOURCE = Path(__file__).resolve().parents[1] / "CytoNiche/model/nn.py"
spec = importlib.util.spec_from_file_location("cytoniche_nn", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
BatchedGATEncoder = module.BatchedGATEncoder


class BatchedGATCacheTests(unittest.TestCase):
    def test_growth_preserves_all_independent_graphs(self):
        model = BatchedGATEncoder(8, K=3, max_batch=256).eval()
        for batch_size in (512, 7, 600):
            inputs = torch.randn(batch_size, 3, 8)
            with torch.no_grad():
                outputs = model(inputs)
            self.assertEqual(outputs.shape, (batch_size, 8))
            edges = model.edge_index_full[:, :batch_size * 6]
            self.assertEqual(edges.shape, (2, batch_size * 6))
            self.assertTrue(torch.equal(edges[0] // 3, edges[1] // 3))
            self.assertTrue(torch.all(edges[0] != edges[1]))
            self.assertTrue(torch.all(torch.bincount(edges[0], minlength=batch_size * 3) == 2))
            self.assertEqual(torch.unique(edges, dim=1).shape[1], batch_size * 6)

            # Samples beyond the old capacity must match standalone encoding.
            for index in (0, batch_size // 2, batch_size - 1):
                with torch.no_grad():
                    single = model(inputs[index:index + 1])
                torch.testing.assert_close(outputs[index:index + 1], single)
            self.assertGreaterEqual(model.max_batch, batch_size)
        self.assertEqual(model.max_batch, 600)

    def test_checkpoint_load_with_different_cache_capacity(self):
        for saved_capacity in (256, 512):
            source = BatchedGATEncoder(8, K=3, max_batch=saved_capacity).eval()
            target = BatchedGATEncoder(8, K=3, max_batch=2).eval()
            target.load_state_dict(source.state_dict(), strict=True)
            self.assertEqual(target.max_batch, saved_capacity)
            inputs = torch.randn(513, 3, 8)
            with torch.no_grad():
                expected = source(inputs)
                actual = target(inputs)
            torch.testing.assert_close(actual, expected)
            self.assertEqual(target.max_batch, 513)

    def test_backward_after_growth(self):
        model = BatchedGATEncoder(8, K=3, max_batch=2)
        inputs = torch.randn(5, 3, 8, requires_grad=True)
        model(inputs).square().sum().backward()
        self.assertIsNotNone(inputs.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all())
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_single_neighbor_and_invalid_shapes(self):
        model = BatchedGATEncoder(8, K=1, max_batch=2).eval()
        self.assertEqual(model(torch.randn(4, 1, 8)).shape, (4, 8))
        self.assertEqual(model.edge_index_full.shape, (2, 0))
        for bad in (torch.randn(4, 2, 8), torch.randn(4, 8), torch.empty(0, 1, 8)):
            with self.assertRaises(ValueError):
                model(bad)


if __name__ == "__main__":
    unittest.main()
