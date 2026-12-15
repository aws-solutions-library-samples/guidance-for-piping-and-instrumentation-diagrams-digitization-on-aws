"""Findings: a scene graph, and its match against a plant graph when there is one, as GeoJSON that the
Spatial Data Portal's point cloud viewer draws over the scan (docs/SDMA_CONNECTOR.md, "Findings in the
viewer"). The connectors that attach the file declare how its layers look (presentation blocks in
cdk/sdma/scan.template.json and pair.template.json); this module only writes the features.

The viewer draws a file only when it declares the same EPSG code as the point cloud. A scene graph
without graph.epsg still gets the file, without a crs, so a connector that waits for it always finds it,
and the viewer says why it draws nothing.

  add_geometry(graph, xyz, labels)   each item's box and each pipe's two ends, from its points, into attrs
                                     where segmentation set none
  geojson(graph, report=None)        the FeatureCollection: items as points with a box, pipes as lines
  point_classes(graph, xyz, index, labels, voxel)
                                     every point's LAS class (CLASS_CODES) and item number, for the
                                     scan's classified copy, which the viewer colours by class or by item

Feature properties: id, feature_type (the category), type, tag, nominal_size, and with a report,
match ("matched", "not on the P&ID" or "unresolved"; see MATCH) and pid, the matched P&ID item.

geojson needs only the standard library: the pair connector's Lambda (cdk/lambda/sdma_pair) has pidtwin
without numpy. add_geometry runs in the scan job, which has it.
"""

ITEMS = ("equipment", "valve", "instrument", "fitting", "tee")  # drawn as boxes; ends and pipes are not items
MATCH = {"matched": "matched", "extra": "not on the P&ID", "other": "unresolved"}
MIN_SIZE = 0.02  # metres: a box stays visible for an item a few points thick
# LAS classes for the classified copy: 64-255 are user-defined (the viewer names only 0-18, so these show
# as numbers); 1 is "Unclassified", for points that belong to no item
CLASS_CODES = {"pipe": 64, "valve": 65, "instrument": 66, "equipment": 67, "fitting": 68, "tee": 68, "end": 69}
UNCLASSIFIED = 1


def add_geometry(graph, xyz, labels, lo=1, hi=99):
    """Sets attrs["box"] = [[xmin, ymin, zmin], [xmax, ymax, zmax]] on each item and attrs["ends"] =
    [[x, y, z], [x, y, z]] on each pipe that has none yet (segmentation boxes some items, photo-first
    gives pipes their ends), from the working points labelled with its id. Percentiles lo-hi, not min-max,
    so a few stray points do not stretch a box. A pipe's ends lie on its main axis (the first principal
    component of its points)."""
    import numpy as np
    labels = np.asarray(labels).astype(str)
    order = np.argsort(labels, kind="stable")
    ids, starts = np.unique(labels[order], return_index=True)
    groups = dict(zip(ids, np.split(order, starts[1:])))
    for node in graph.nodes:
        idx = groups.get(node.id)
        key = "ends" if node.category == "pipe" else "box"
        if idx is None or len(idx) < 3 or key in node.attrs or (key == "box" and node.category not in ITEMS):
            continue
        pts = np.asarray(xyz, float)[idx]
        if node.category == "pipe":
            c = pts.mean(0)
            axis = np.linalg.svd(pts - c, full_matrices=False)[2][0]
            t = np.percentile((pts - c) @ axis, [lo, hi])
            node.attrs["ends"] = [np.round(c + axis * v, 3).tolist() for v in t]
        else:
            a, b = np.percentile(pts, [lo, hi], axis=0)
            node.attrs["box"] = [np.round(a, 3).tolist(), np.round(b, 3).tolist()]
    return graph


def point_classes(graph, xyz, index, labels, voxel):
    """(classification, point_source_id) for every point of xyz. Segmentation works on one point per voxel
    (cloud.voxel_indices: the same grid and origin), index into xyz, labelled with node ids; each point
    takes the label of its voxel's working point. point_source_id is the item's 1-based position in
    graph.nodes (0 for none), which the viewer colours one colour per item."""
    import numpy as np
    keys = np.floor((xyz - xyz.min(0)) / voxel).astype(np.int64)
    k = (keys[:, 0] * 2_000_003 + keys[:, 1]) * 2_000_003 + keys[:, 2]
    _, inverse = np.unique(k, return_inverse=True)
    number = {n.id: i + 1 for i, n in enumerate(graph.nodes)}
    per_voxel = np.zeros(inverse.max() + 1, np.int32)
    per_voxel[inverse[np.asarray(index)]] = [number.get(str(l), 0) for l in labels]
    item = per_voxel[inverse.ravel()]
    code = np.array([UNCLASSIFIED] + [CLASS_CODES.get(n.category, UNCLASSIFIED) for n in graph.nodes], np.uint8)
    return code[item], np.minimum(item, 65535).astype(np.uint16)


def _viewer_box(box):
    """[[xmin, ymin, zmin], [xmax, ymax, zmax]] as the viewer draws a box: center, size, yaw_deg (axis-aligned)."""
    a, b = [float(v) for v in box[0][:3]], [float(v) for v in box[1][:3]]
    return {"center": [round((x + y) / 2, 3) for x, y in zip(a, b)],
            "size": [round(max(y - x, MIN_SIZE), 3) for x, y in zip(a, b)], "yaw_deg": 0}


def _match_status(report):
    """Scene id -> (status, P&ID id): items from report["matches"], pipes from report["pipes"]."""
    status = {}
    for m in report.get("matches") or []:
        status[m["scene"]] = (MATCH["matched"], m["pid"])
    for p in report.get("pipes") or []:
        pid = ", ".join(p.get("pid_pipes") or []) or None
        for sid in p.get("scene_pipes") or []:
            status[sid] = (MATCH["matched"] if pid else MATCH["extra"], pid)
    for x in (report.get("inconsistencies") or {}).get("scene_unmatched") or []:
        status.setdefault(x["scene"], (MATCH["extra"], None))
    return status


def geojson(graph, report=None):
    """The scene graph as a GeoJSON FeatureCollection in graph.epsg (no crs member when it has none)."""
    status = _match_status(report) if report else {}
    features = []
    for n in graph.nodes:
        if n.category == "pipe" and n.attrs.get("ends"):
            geometry = {"type": "LineString", "coordinates": n.attrs["ends"]}
        elif n.category in ITEMS and n.position:
            geometry = {"type": "Point", "coordinates": list(n.position[:3])}
        else:
            continue
        props = {"id": n.id, "feature_type": n.category, "type": n.type or n.dexpi_class or n.category,
                 "tag": n.tag or "none", "nominal_size": n.nominal_size or "none"}
        if n.category in ITEMS and n.attrs.get("box"):
            props["box"] = _viewer_box(n.attrs["box"])
        if report is not None:
            props["match"], props["pid"] = status.get(n.id, (MATCH["other"], None))
            props["pid"] = props["pid"] or "none"
        features.append({"type": "Feature", "geometry": geometry, "properties": props})
    crs = {"crs": {"type": "name", "properties": {"name": f"urn:ogc:def:crs:EPSG::{graph.epsg}"}}} if graph.epsg else {}
    return {"type": "FeatureCollection", **crs, "features": features}
