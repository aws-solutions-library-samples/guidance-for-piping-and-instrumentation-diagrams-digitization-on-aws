"""The parts of torch_scatter that Pointcept's Point Transformer V3 and Sonata use, in plain PyTorch.

torch_scatter (MIT) has no wheels for the PyTorch of the current AWS Deep Learning Containers, and
its CUDA build is long. Recent PyTorch has the same reductions (torch.segment_reduce, scatter_reduce),
with gradients. packaging (pidtwin.scan.serve) and the training job (pidtwin.scan.train) put this file
on the path as torch_scatter. Semantics follow torch_scatter: segments along dimension 0, and an
empty segment reduces to 0.
"""
import torch

__version__ = "2.1.2+pidtwin"
_REDUCE = {"sum": "sum", "add": "sum", "mean": "mean", "max": "max", "min": "min"}


def _reduce(reduce):
    if reduce not in _REDUCE:
        raise ValueError(f"reduce must be one of {', '.join(_REDUCE)}, not {reduce!r}")
    return _REDUCE[reduce]


def _segments(src, lengths, reduce):
    out = torch.segment_reduce(src, _reduce(reduce), lengths=lengths, axis=0, unsafe=True)
    empty = lengths == 0
    if bool(empty.any()):                                  # -inf, inf or nan for max, min and mean
        out = out.masked_fill(empty.view(-1, *[1] * (src.dim() - 1)), 0)
    return out


def segment_csr(src, indptr, out=None, reduce="sum"):
    """Reduce src[indptr[i]:indptr[i + 1]] for each i, along dimension 0."""
    if out is not None:
        raise NotImplementedError("segment_csr(out=...) is not supported")
    return _segments(src, (indptr[1:] - indptr[:-1]).to(torch.long), reduce)


def segment_coo(src, index, out=None, dim_size=None, reduce="sum"):
    """Reduce the rows of src that share a value of index (sorted ascending), along dimension 0."""
    if out is not None:
        raise NotImplementedError("segment_coo(out=...) is not supported")
    index = index.to(torch.long)
    size = int(dim_size) if dim_size is not None else (int(index.max()) + 1 if index.numel() else 0)
    return _segments(src, torch.bincount(index, minlength=size)[:size], reduce)


def scatter_min(src, index, dim=0, out=None, dim_size=None):
    """(minimum, argmin) of the rows of src that share a value of index (any order), along dimension 0;
    argmin is src.size(0) for an empty group, as in torch_scatter."""
    if dim != 0 or out is not None:
        raise NotImplementedError("scatter_min supports dim=0 without out=")
    index = index.to(torch.long)
    size = int(dim_size) if dim_size is not None else (int(index.max()) + 1 if index.numel() else 0)
    idx = index.view(-1, *[1] * (src.dim() - 1)).expand_as(src)
    fill = torch.zeros((size, *src.shape[1:]), dtype=src.dtype, device=src.device)
    low = fill.scatter_reduce(0, idx, src, "amin", include_self=False)
    rows = torch.arange(src.size(0), device=src.device).view(-1, *[1] * (src.dim() - 1)).expand_as(src)
    first = torch.full((size, *src.shape[1:]), src.size(0), dtype=torch.long, device=src.device)
    hit = torch.where(src == low.gather(0, idx), rows, torch.full_like(rows, src.size(0)))
    return low, first.scatter_reduce(0, idx, hit, "amin", include_self=True)
