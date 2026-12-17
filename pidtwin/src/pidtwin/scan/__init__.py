"""Point cloud (laser scan) side: read scans, segment them into a scene graph, synthetic scans.

Nothing here imports numpy, so a caller that only needs to check a file name (the PrepareScan
Lambda, bundled without the scan extra) can import SUFFIXES.
"""
SUFFIXES = (".las", ".laz", ".ply", ".e57")  # point cloud formats pidtwin.scan.cloud reads
