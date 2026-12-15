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

Scans with photos (E57 exported with its panoramas) can go photo-first instead - see 'pidtwin scan -h':
  pidtwin scan load scan.e57 -o area.npz --bbox ...; scan segment; scan graph; scan tags;
  pidtwin scan photofirst scene.graph.json --e57 scan.e57 --cloud area.npz --box ... -o out.graph.json
  pidtwin scan score out.graph.json truth.graph.json match.json --box ...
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


def cmd_scan_info(a):
    from .scan.e57 import panoramas, stations
    for f in a.inputs:
        imgs = panoramas(f)
        for s in stations(f):
            print(f"{s['name']}  {s['point_count']:,} points on the grid")
            print(f"  at {['%.2f' % v for v in s['position']]}  q(wxyz) {['%.4f' % v for v in s['rotation']]}")
            print(f"  fields: {', '.join(s['fields'])}")
        print(f"  {len(imgs)} camera image(s), {sum(i['bytes'] for i in imgs) / 1e6:.1f} MB")


def cmd_scan_load(a):
    from .scan.cloud import Cloud
    from .scan.e57 import load_e57, panoramas
    clouds = []
    for f in a.inputs:
        c = load_e57(f, voxel=a.voxel, step=a.step, min_range=a.min_range, max_range=a.max_range,
                     bbox=(a.bbox[:3], a.bbox[3:]) if a.bbox else None)
        print(f"{f}: {len(c):,} points" + "".join(
            f"\n  {s['name']}: {s['loaded']:,} returns"
            + (" (registered cloud)" if s.get("origin") == "registered" else f" within {s['range_max']} m")
            for s in c.stations))
        if a.images:
            print(f"  {len(panoramas(f, a.images))} image(s) -> {a.images}")
        clouds.append(c)
    cloud = Cloud.concat(clouds)
    cloud.save(a.output)
    lo, hi = cloud.bounds
    print(f"wrote {a.output}: {len(cloud):,} points from {len(cloud.stations)} station(s), "
          f"site bounds {lo.round(2).tolist()} .. {hi.round(2).tolist()}")


def cmd_scan_segment(a):
    from .scan.cloud import Cloud
    from .scan.primitives import segment
    import numpy as np
    cloud = Cloud.load(a.input)
    if a.voxel:
        from .scan.cloud import voxel_downsample
        cloud = voxel_downsample(cloud, a.voxel)
    seg = segment(cloud, cylinder_kw={"trials": a.trials})
    out = Path(a.output)
    out.write_text(json.dumps({"input": str(a.input), "points": len(cloud),
                               "voxel": a.voxel, "summary": seg.summary(),
                               "primitives": [p.dict() for p in seg.primitives]}, indent=2))
    labels = Path(f"{_stem(out)}.labels.npz")
    np.savez_compressed(labels, label=seg.label, xyz=cloud.xyz)
    print(f"wrote {out} and {labels}: {len(cloud):,} points")
    for k, v in seg.summary().items():
        print(f"  {k:20s} {v}")
    cyl = seg.of("cylinder")
    if cyl:
        d = np.array([c.radius * 2000 for c in cyl])
        print(f"  pipe diameters (mm): min {d.min():.0f}, median {np.median(d):.0f}, max {d.max():.0f}")
        print(f"  total pipe length:   {sum(c.length for c in cyl):.1f} m")


def cmd_scan_graph(a):
    import numpy as np
    from .scan.cloud import Cloud
    from .scan.graph import build_scene
    from .scan.primitives import Primitive, Segmentation
    rep = json.loads(Path(a.input).read_text())
    z = np.load(f"{_stem(a.input)}.labels.npz")
    seg = Segmentation(z["label"], [Primitive(**p) for p in rep["primitives"]])
    g = build_scene(seg, cloud=Cloud(z["xyz"]))
    g.save(a.output)
    cats = {}
    for n in g.nodes:
        cats[n.category] = cats.get(n.category, 0) + 1
    print(f"wrote {a.output}: {len(g.nodes)} nodes, {len(g.edges)} edges  {cats}")
    ends = {}
    for n in g.nodes:
        if n.category == "end":
            ends[n.attrs["reason"]] = ends.get(n.attrs["reason"], 0) + 1
    joins = [j["how"] for n in g.nodes for j in n.attrs.get("joins", [])]
    print(f"  open ends by reason: {ends}")
    print(f"  direct pipe joins: {joins.count('elbow') // 2} elbows, {joins.count('gap') // 2} gaps")
    print(f"  to classify: {sum(1 for n in g.nodes if n.attrs.get('needs_classification'))}")
    _print_issues(validate(g))


def cmd_scan_tags(a):
    from scipy.spatial import cKDTree
    from .digitize.pipeline import DEFAULT_MODEL, MODELS, cost
    from .scan.cloud import Cloud
    from .scan.e57 import panoramas
    from .scan.survey import survey
    from .scan.tags import place, verify
    name, model_id = next((n, m) for n, m in MODELS.items() if (a.models or DEFAULT_MODEL).lower() in n.lower())
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    pano_dir = Path(a.pano_dir or out / "pano")
    if a.survey:
        rep = json.loads(Path(a.survey).read_text())
    else:
        rep = survey(a.e57, model_id, out, a.panoramas, box=(a.box[:3], a.box[3:]) if a.box else None)
    tree = cKDTree(Cloud.load(a.cloud).xyz)
    images = panoramas(a.e57)
    tags, unplaced = place(rep, images, tree)
    usage = verify(tags, images, tree, a.e57, model_id, pano_dir, out / "verify")
    (out / "placed.json").write_text(json.dumps({"tags": tags, "unplaced": unplaced}, indent=2, default=str))
    usd = cost(model_id, usage)
    counts = {}
    for t in tags:
        counts[t["status"]] = counts.get(t["status"], 0) + 1
    print(f"wrote {out / 'placed.json'} ({name}): {len(tags)} candidates {counts}, {len(unplaced)} readings not placed")
    print("  confirmed plant tags: " + ", ".join(t["tag"] for t in tags if t["status"] == "confirmed" and t["plant_tag"]))
    print("  verification cost: " + (f"${usd:.2f}" if usd is not None else "unknown"))


def cmd_scan_attach_tags(a):
    from .scan.tags import attach
    g = Graph.load(a.input)
    res = attach(g, json.loads(Path(a.tags).read_text())["tags"], reach=a.reach)
    g.save(a.output)
    Path(f"{_stem(a.output)}.tags.json").write_text(json.dumps(res, indent=2))
    print(f"wrote {a.output}")
    for r in res:
        if r["status"] == "confirmed":
            extra = f" (nearest {r['nearest']['node']} at {r['nearest']['distance_m']} m)" if "nearest" in r else ""
            print(f"  {r['tag']:10s} {r['result']}{extra}")


def cmd_scan_photofirst(a):
    from .scan.cloud import Cloud
    from .scan.photofirst import run_area
    out = Path(a.output)
    work = Path(a.work or f"{_stem(out)}.work")
    tags = json.loads(Path(a.tags).read_text())["tags"] if a.tags else None
    survey = json.loads(Path(a.survey).read_text()) if a.survey else None
    g, rep = run_area(Graph.load(a.input), a.e57, Cloud.load(a.cloud), (a.box[:3], a.box[3:]), work, tags=tags,
                      survey=survey, model=a.models or "Claude Sonnet 5.5",
                      photo_check=not a.no_photo_check)
    g.save(out)
    Path(f"{_stem(out)}.report.json").write_text(json.dumps(rep, indent=2, default=str))
    how = {}
    for r in rep["attached"]:
        k = "equipment" if r["how"][0].isdigit() else r["how"].split(" on ")[0].split(" to ")[0]
        how[k] = how.get(k, 0) + 1
    print(f"wrote {out}: {rep['items']} photo items ({len(rep['dropped_rarely_seen'])} rarely-seen dropped); attached {how}")
    print(f"  labelled shells: {[s['tag'] for s in rep['shells']]}")
    for r in rep["tags"]:
        print(f"  {r['tag']:10s} {r['result']}")
    costs = {k: round(v, 2) for k, v in rep["costs"].items() if v is not None}
    print(f"  model cost: {costs or 'none (boxes cached)'}")
    _print_issues(validate(g))


def cmd_scan_score(a):
    from .scan.score import main as score_main
    score_main([a.scene, a.truth] + ([a.match] if a.match else []) + (["--box", *map(str, a.box)] if a.box else [])
               + (["-o", a.output] if a.output else []))


def cmd_scan_model(a):
    from .scan import serve
    if a.model_cmd == "package":
        print(serve.package(a.checkpoint, a.config, a.output, pointcept_archive=a.pointcept_archive))
    elif a.model_cmd == "deploy":
        print(serve.deploy(a.archive, a.name, stack=a.stack, instance=a.instance, max_instances=a.max_instances,
                           tags=dict(t.split("=", 1) for t in a.tag)))
    else:
        serve.delete(a.name)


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
    p = sub.add_parser("scan", help="photo-first scan tools: E57 with panoramas, tags, items from the photos")
    ssub = p.add_subparsers(dest="scan_cmd", required=True)
    q = ssub.add_parser("info", help="station poses, point fields and image count, without reading points")
    q.add_argument("inputs", nargs="+"); q.set_defaults(fn=cmd_scan_info)
    q = ssub.add_parser("load", help="scan files -> one cloud in the site frame")
    q.add_argument("inputs", nargs="+"); q.add_argument("-o", "--output", required=True)
    q.add_argument("--voxel", type=float, help="average points into cubes of this size, in metres")
    q.add_argument("--step", type=int, default=1, help="keep every nth returned point instead")
    q.add_argument("--min-range", type=float, default=0.1, help="drop returns closer than this (and non-returns)")
    q.add_argument("--max-range", type=float, help="drop returns beyond this, where small pipe is too sparse to fit")
    q.add_argument("--bbox", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                   help="keep only points inside this box, in site metres")
    q.add_argument("--images", help="also extract the camera images into this directory")
    q.set_defaults(fn=cmd_scan_load)
    q = ssub.add_parser("segment", help="cloud -> ground, planes and pipe cylinders")
    q.add_argument("input"); q.add_argument("-o", "--output", required=True)
    q.add_argument("--voxel", type=float, help="downsample before fitting, in metres")
    q.add_argument("--trials", type=int, default=4000, help="cylinder seed patches to try")
    q.set_defaults(fn=cmd_scan_segment)
    q = ssub.add_parser("graph", help="segmentation -> scene graph (input to match)")
    q.add_argument("input", help="seg.json from 'scan segment' (its .labels.npz is read too)")
    q.add_argument("-o", "--output", required=True)
    q.set_defaults(fn=cmd_scan_graph)
    q = ssub.add_parser("tags", help="read tags in the panoramas, place them in 3D, confirm across views")
    q.add_argument("e57"); q.add_argument("-o", "--output", required=True, help="output directory")
    q.add_argument("--cloud", required=True, help="cloud covering the surveyed area (npz), for placing tags")
    q.add_argument("--panoramas", type=int, default=40); q.add_argument("--models")
    q.add_argument("--box", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"))
    q.add_argument("--survey", help="reuse an earlier survey's tags.json instead of surveying again")
    q.add_argument("--pano-dir")
    q.set_defaults(fn=cmd_scan_tags)
    q = ssub.add_parser("attach-tags", help="give confirmed tags to the scene nodes they label")
    q.add_argument("input"); q.add_argument("tags", help="placed.json from 'scan tags'")
    q.add_argument("-o", "--output", required=True)
    q.add_argument("--reach", type=float, default=1.5, help="max distance from sign to item, metres")
    q.set_defaults(fn=cmd_scan_attach_tags)
    q = ssub.add_parser("photofirst", help="items found in the photos, joined up by the point cloud's pipes")
    q.add_argument("input", help="scene graph from 'scan graph'"); q.add_argument("-o", "--output", required=True)
    q.add_argument("--e57", required=True); q.add_argument("--cloud", required=True, help="the area's cloud (npz)")
    q.add_argument("--box", type=float, nargs=6, required=True, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"))
    q.add_argument("--tags", help="placed.json from 'scan tags'")
    q.add_argument("--survey", help="the tag survey's tags.json (its unreadable plates settle side-by-side signs)")
    q.add_argument("--models", help="LLM for boxes and the tag photo check (default Claude Sonnet 5.5)")
    q.add_argument("--no-photo-check", action="store_true", help="skip asking the model about ambiguous tags")
    q.add_argument("--work", help="working directory (views, cached boxes)")
    q.set_defaults(fn=cmd_scan_photofirst)
    q = ssub.add_parser("train", help="train your own point segmentation model (weak labels, SageMaker)")
    tsub = q.add_subparsers(dest="train_cmd", required=True)
    from .scan.train import sm as train_sm, weak as train_weak
    train_weak.add_commands(tsub)
    train_sm.add_commands(tsub)
    q.set_defaults(fn=lambda a: a.train_fn(a))
    q = ssub.add_parser("model", help="your own point segmentation model on a SageMaker async endpoint (scan.model)")
    msub = q.add_subparsers(dest="model_cmd", required=True)
    r = msub.add_parser("package", help="checkpoint + model.json -> model.tar.gz for the endpoint")
    r.add_argument("checkpoint"); r.add_argument("--config", required=True, help="model.json (pidtwin.scan.serve.inference)")
    r.add_argument("-o", "--output", default="model.tar.gz")
    r.add_argument("--pointcept-archive", help="a local copy of Pointcept's GitHub tarball at POINTCEPT_COMMIT")
    r = msub.add_parser("deploy", help="model.tar.gz -> async endpoint that scales to zero")
    r.add_argument("archive"); r.add_argument("--name", required=True, help="the endpoint, scan.model.endpointName")
    r.add_argument("--stack", default="PNIDDigitization")
    r.add_argument("--instance", default="ml.g5.xlarge,ml.g6.xlarge",
                   help="instance type, or several comma-separated, tried in order when capacity is short")
    r.add_argument("--max-instances", type=int, default=1)
    r.add_argument("--tag", action="append", default=[], metavar="KEY=VALUE",
                   help="tag the model, endpoint config and endpoint; repeat for more")
    r = msub.add_parser("delete", help="the endpoint, its configs, models and scaling")
    r.add_argument("name")
    q.set_defaults(fn=cmd_scan_model)
    q = ssub.add_parser("score", help="score a scene graph (and its match) against a hand-checked P&ID")
    q.add_argument("scene"); q.add_argument("truth"); q.add_argument("match", nargs="?")
    q.add_argument("--box", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1")); q.add_argument("-o", "--output")
    q.set_defaults(fn=cmd_scan_score)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
