"""torch_cluster's name for Pointcept's imports (see torch_scatter.py beside this file). Pointcept
imports it in models/default.py for DINOEnhancedSegmentor only, which pidtwin does not use."""
__version__ = "1.6.3+pidtwin"


def knn(*args, **kwargs):
    raise NotImplementedError("torch_cluster.knn is not available: pidtwin serves and trains without torch_cluster")
