"""pidtwin command line: digitizer output -> plant graph -> match against a scan.

  pidtwin build results/1.Claude_Sonnet_55.json [...]     -> <input>.graph.json per sheet (+ issues)
  pidtwin merge a.graph.json b.graph.json -o plant.graph.json
  pidtwin validate plant.graph.json
  pidtwin dexpi plant.graph.json -o plant.dexpi.xml
  pidtwin dot plant.graph.json -o plant.dot                (Graphviz topology view)
  pidtwin segment scan.laz -o scene.graph.json [--voxel 0.01]       (LAS/LAZ/PLY/E57 -> scene graph)
  pidtwin classify scene.graph.json scene.points.npz scan.laz       (Bedrock: type, DEXPI class, tags)
  pidtwin simulate plant.graph.json -o scene.graph.json [--seed 0]   (+ scene.truth.json)
  pidtwin match scene.graph.json plant.graph.json -o match.json [--fixes fixes.json] [--truth scene.truth.json]
  pidtwin review match.json scene.graph.json plant.graph.json -o review.html [--fixes fixes.json]

Digitizing images is separate: python -m pidtwin.digitize.pipeline (see its docstring).
fixes.json (human corrections, re-run match after editing):
  {"match": [[scene_id, pid_id], ...], "forbid": [[scene_id, pid_id], ...],
   "extra": [scene ids with no P&ID counterpart], "missing": [P&ID ids absent from the scan]}
"""
import argparse
import json
from pathlib import Path

from .graph.build import build_graph
from .graph.schema import Graph
from .graph.validate import summary, validate


def _stem(path):
    p = Path(path)
    return p.with_name(p.name.removesuffix(".json").removesuffix(".graph"))


def _print_issues(issues, limit=15):
    print(f"  issues: {summary(issues) or 'none'}")
    for i in [i for i in issues if i.level != "info"][:limit]:
        print(f"    {i.level:7s} {i.code:18s} {i.node or '':12s} {i.message}")


def cmd_build(a):
    for f in a.inputs:
        g = build_graph(json.loads(Path(f).read_text()), sheet=a.sheet, dashed_as_piping=a.dashed_as_piping)
        out = Path(a.output) if a.output and len(a.inputs) == 1 else Path(f"{_stem(f)}.graph.json")
        g.save(out)
        issues = validate(g)
        Path(f"{_stem(out)}.issues.json").write_text(json.dumps([i.model_dump() for i in issues], indent=2))
        print(f"{f} -> {out}: {len(g.nodes)} nodes, {len(g.edges)} edges")
        for w in g.warnings:
            print(f"  note: {w}")
        _print_issues(issues)


def cmd_merge(a):
    from .graph.merge import merge
    g = merge([Graph.load(f) for f in a.inputs])
    g.save(a.output)
    print(f"{len(a.inputs)} sheets -> {a.output}: {len(g.nodes)} nodes, {len(g.edges)} edges")
    for w in g.warnings[-10:]:
        print(f"  note: {w}")
    _print_issues(validate(g))


def cmd_validate(a):
    issues = validate(Graph.load(a.input))
    _print_issues(issues, limit=10_000)


def cmd_dexpi(a):
    from .graph.dexpi import to_proteus
    out = a.output or f"{_stem(a.input)}.dexpi.xml"
    Path(out).write_text(to_proteus(Graph.load(a.input)))
    print(f"wrote {out} (DEXPI-style Proteus XML, not schema-validated)")


def cmd_dot(a):
    from .graph.dot import to_dot
    out = a.output or f"{_stem(a.input)}.dot"
    Path(out).write_text(to_dot(Graph.load(a.input)))
    print(f"wrote {out} (render with: dot -Tsvg {out} -o {Path(out).with_suffix('.svg')})")


def cmd_segment(a):
    import time

    import numpy as np

    from .scan.cloud import read_cloud
    from .scan.segment import segment
    t = time.time()
    cloud = read_cloud(a.input)
    g, info = segment(cloud["xyz"], voxel=a.voxel)
    g.save(a.output)
    if a.points:
        np.savez_compressed(a.points, index=info["index"], labels=info["labels"].astype(str))
    counts = {c: sum(n.category == c for n in g.nodes) for c in ("equipment", "valve", "instrument", "fitting", "pipe")}
    print(f"{a.input}: {len(cloud['xyz']):,} points -> {a.output} in {time.time() - t:.0f} s: "
          + ", ".join(f"{v} {k}" for k, v in counts.items()))
    _print_issues(validate(g))


def cmd_classify(a):
    from .scan.classify import MODELS, classify
    from .scan.cloud import read_cloud
    import numpy as np
    graph = Graph.load(a.scene)
    info = np.load(a.points, allow_pickle=True)
    cloud = read_cloud(a.cloud)
    idx = info["index"]
    P = cloud["xyz"][idx]
    rgb = cloud.get("rgb", np.full((len(cloud["xyz"]), 3), 200, np.uint8))[idx]
    classify(graph, info["labels"], P, rgb, model_id=MODELS[a.model], workers=a.workers)
    graph.save(a.output or a.scene)


def cmd_simulate(a):
    from .match.simulate import simulate
    scene, truth = simulate(Graph.load(a.input), seed=a.seed)
    scene.save(a.output)
    tpath = f"{_stem(a.output)}.truth.json"
    Path(tpath).write_text(json.dumps(truth, indent=2))
    print(f"wrote {a.output} ({len(scene.nodes)} nodes) and {tpath}: "
          f"{len(truth['hidden'])} hidden, {len(truth['extra'])} extra")


def cmd_match(a):
    from .match.matcher import evaluate, match
    fixes = json.loads(Path(a.fixes).read_text()) if a.fixes else None
    rep = match(Graph.load(a.scene), Graph.load(a.pid), fixes)
    if a.truth:
        rep["evaluation"] = evaluate(rep, json.loads(Path(a.truth).read_text()))
    Path(a.output).write_text(json.dumps(rep, indent=2))
    print(f"wrote {a.output}")
    for k, v in rep["summary"].items():
        print(f"  {k:24s} {v}")
    if a.truth:
        ev = rep["evaluation"]
        print(f"  precision {ev['precision']}  recall {ev['recall']}  hidden flagged {ev['hidden_flagged']}  "
              f"extra flagged {ev['extra_flagged']}")


def cmd_review(a):
    from .match.review import build_page
    fixes = json.loads(Path(a.fixes).read_text()) if a.fixes else None
    out = build_page(json.loads(Path(a.report).read_text()), Graph.load(a.scene), Graph.load(a.pid), a.output, fixes)
    print(f"wrote {out} - open it in a browser, decide, then 'Download fixes.json'")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pidtwin", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build", help="digitizer JSON -> plant graph per sheet")
    p.add_argument("inputs", nargs="+"); p.add_argument("-o", "--output"); p.add_argument("--sheet")
    p.add_argument("--dashed-as-piping", action="store_true",
                   help="treat dashed lines as piping (sheets whose notes say dotted lines are alternates)")
    p.set_defaults(fn=cmd_build)
    p = sub.add_parser("merge", help="stitch sheet graphs into one plant graph")
    p.add_argument("inputs", nargs="+"); p.add_argument("-o", "--output", required=True)
    p.set_defaults(fn=cmd_merge)
    p = sub.add_parser("validate", help="list rule violations in a graph")
    p.add_argument("input"); p.set_defaults(fn=cmd_validate)
    p = sub.add_parser("dexpi", help="export a graph as DEXPI-style Proteus XML")
    p.add_argument("input"); p.add_argument("-o", "--output"); p.set_defaults(fn=cmd_dexpi)
    p = sub.add_parser("dot", help="export a graph as Graphviz DOT")
    p.add_argument("input"); p.add_argument("-o", "--output"); p.set_defaults(fn=cmd_dot)
    p = sub.add_parser("segment", help="point cloud -> scene graph")
    p.add_argument("input"); p.add_argument("-o", "--output", required=True)
    p.add_argument("--voxel", type=float, default=0.01, help="working resolution in metres")
    p.add_argument("--points", help="also write the working points and their node ids (.npz)")
    p.set_defaults(fn=cmd_segment)
    p = sub.add_parser("classify", help="fill in types, DEXPI classes and tags with a Bedrock model")
    p.add_argument("scene"); p.add_argument("points"); p.add_argument("cloud")
    from .scan.classify import DEFAULT_MODEL, MODELS
    p.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("-o", "--output", help="output graph (default: overwrite the input)")
    p.set_defaults(fn=cmd_classify)
    p = sub.add_parser("simulate", help="synthetic scan graph with ground truth, for testing match")
    p.add_argument("input"); p.add_argument("-o", "--output", required=True); p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_simulate)
    p = sub.add_parser("match", help="match a scene graph to a P&ID graph")
    p.add_argument("scene"); p.add_argument("pid"); p.add_argument("-o", "--output", required=True)
    p.add_argument("--fixes"); p.add_argument("--truth")
    p.set_defaults(fn=cmd_match)
    p = sub.add_parser("review", help="HTML page to review a match report and write fixes.json")
    p.add_argument("report"); p.add_argument("scene"); p.add_argument("pid")
    p.add_argument("-o", "--output", required=True); p.add_argument("--fixes", help="earlier fixes to start from")
    p.set_defaults(fn=cmd_review)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
