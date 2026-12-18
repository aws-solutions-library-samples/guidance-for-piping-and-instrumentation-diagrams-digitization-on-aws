"""pidtwin.scan.serve.compat: the torch_scatter stand-in against plain reductions, where torch is installed."""
import importlib.util
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None


def load(name):
    from pidtwin.scan import serve
    spec = importlib.util.spec_from_file_location(name, Path(serve.__file__).with_name("compat") / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(HAS_TORCH, "needs torch")
class TorchScatter(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch, self.ts = torch, load("torch_scatter")
        torch.manual_seed(0)
        self.indptr = torch.tensor([0, 3, 3, 9, 20])                  # segment 1 is empty

    def reference(self, x, reduce):
        torch, rows = self.torch, []
        for a, b in zip(self.indptr[:-1].tolist(), self.indptr[1:].tolist()):
            s = x[a:b]
            rows.append(torch.zeros(x.shape[1:], dtype=x.dtype) if b == a else
                        {"sum": s.sum(0), "mean": s.mean(0), "max": s.max(0).values, "min": s.min(0).values}[reduce])
        return torch.stack(rows)

    def test_segment_csr_values_and_gradients(self):
        torch = self.torch
        src = torch.randn(20, 4, dtype=torch.float64, requires_grad=True)
        for reduce in ("sum", "mean", "max", "min"):
            out = self.ts.segment_csr(src, self.indptr, reduce=reduce)
            self.assertTrue(torch.allclose(out, self.reference(src, reduce)), reduce)
            got, = torch.autograd.grad(out.sum(), src)
            want, = torch.autograd.grad(self.reference(src, reduce).sum(), src)
            self.assertTrue(torch.allclose(got, want), reduce)

    def test_segment_coo_and_scatter_min(self):
        torch = self.torch
        src = torch.randn(20, 3, dtype=torch.float64)
        index = torch.repeat_interleave(torch.arange(4), self.indptr[1:] - self.indptr[:-1])
        for reduce in ("mean", "min"):
            self.assertTrue(torch.allclose(self.ts.segment_coo(src, index, reduce=reduce), self.reference(src, reduce)))
        self.assertEqual(tuple(self.ts.segment_coo(src, index, reduce="mean", dim_size=6).shape), (6, 3))
        low, arg = self.ts.scatter_min(torch.tensor([[5, 1], [3, 4], [2, 9], [7, 7], [3, 0]]),
                                       torch.tensor([2, 0, 2, 1, 0]), dim=0)
        self.assertEqual((low.tolist(), arg.tolist()), ([[3, 0], [7, 7], [2, 1]], [[1, 4], [3, 3], [2, 0]]))


class TorchCluster(unittest.TestCase):
    def test_knn_says_it_is_not_available(self):
        with self.assertRaises(NotImplementedError):
            load("torch_cluster").knn(None, None, 1)


if __name__ == "__main__":
    unittest.main()
