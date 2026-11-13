# Matching a 3D scan to the P&IDs

A laser scan of a plant records what was actually built. The P&IDs record what was designed, and on
an older plant the two have drifted apart. This part of the Guidance turns a point cloud into a
graph of the same kind the digitizer produces, matches the two graphs, and reports where they
disagree so a reviewer can decide which side is wrong.

It is optional and off by default: with `scan.enabled` false in `cdk/config.json`, none of it is
deployed.

## Table of contents

- [How it works](#how-it-works)
- [Deploy](#deploy)
- [Run](#run)
- [Outputs](#outputs)
- [Reviewing the result](#reviewing-the-result)
- [Accuracy](#accuracy)
- [Limits](#limits)
- [Run locally](#run-locally)
- [Cost](#cost)

## How it works

```
scan (LAS/LAZ/PLY/E57) ──segment──▶ scene graph ──classify──▶ typed, tagged scene graph ─┐
                                                                                          ├─match──▶ report
P&IDs ──digitize──▶ sheet graphs ──merge──▶ plant graph ──────────────────────────────────┘    │
                                                                                               ▼
                                                                                          review.html
```

1. **Segment** (geometry only, no model calls). The floor plane is removed by RANSAC. Every point
   estimates a local pipe axis from its neighbours' normals and fits a circle across it; points
   that agree on axis, radius and centre grow into pipe pieces, and a spanning tree of each piece's
   axis points gives its centre line. Radii snap to standard pipe sizes. What is left splits into
   thin rods (instrument tubing, valve stems, handwheels, handrails) and blobs. Pipe ends attach to
   the blob they touch; small blobs between pipe ends become bends or tees; a short oversized pipe
   between two blobs is a valve body; blobs on a stub with nothing beyond (actuators, caps) join
   what they hang off. Equipment is identified by size, nozzle flanges join their equipment, and
   rods with the loose blobs they join become instrument tubing networks. Networks carrying nothing
   but pipe (handrails, frames) are dropped.
2. **Classify** (one Bedrock call per component, in parallel). Three orthographic views of each
   component in its surroundings go to the model, which returns a specific type ("gate valve"), a
   DEXPI 1.3 class (`GateValve`) and any tag text readable on a plate or stencil.
3. **Match.** The scene graph and the plant graph are matched by the same matcher the simulated
   scans use: anchor on tags that are unique on both sides, then grow outward scoring attributes,
   agreement with already-matched neighbours, degree and neighbour categories. P&ID items the scan
   did not see can be stepped over; scan items with no P&ID counterpart are bridged and reported.

Both sides follow one graph convention (`pidtwin/src/pidtwin/graph/schema.py`), which is what makes
them comparable: a node per physical item, pipes cut at every inline item and at every tee.

## Deploy

Set `scan.enabled` in `cdk/config.json` and deploy as usual:

```json
{ "scan": { "enabled": true } }
```

```bash
cd cdk && npx cdk deploy --all
```

This adds a second AgentCore Runtime (the scanner), two Lambdas (PrepareScan, DispatchScan), a
second state machine and an upload rule on the `scans/` prefix. The digitization side is unchanged.

### Settings

Every setting lives under `scan` in `cdk/config.json`; a `StartExecution` input can override the
per-run ones under `config`.

| Setting | Default | What it does |
|---|---|---|
| `enabled` | `false` | Deploy the scan side at all. |
| `modelId` | `us.anthropic.claude-sonnet-5-5` | Model that classifies components. Must be in `digitization.allowedModelIds`. |
| `classify` | `true` | Run step 2. With `false` the scene graph has geometry only (no types, no tags), and matching has nothing to anchor on. |
| `voxel` | `0.01` | Working resolution in metres. Lower finds smaller items and costs more time and memory. |
| `workers` | `6` | Parallel classification calls per scan. |
| `plantGraph` | `"latest"` | Which P&ID side to match against: `"latest"` (most recent `plant.graph.json` in the output bucket), a digitization execution name, an `s3://` URI, or `null` for no matching. |
| `maxScanMb` | `2048` | Largest scan file accepted. |
| `maxScanPoints` | `20000000` | Largest scan accepted, in points. Segmentation needs about 350 bytes per point of the downsampled cloud, and an AgentCore session has 8 GB. |
| `scanTimeoutMinutes` | `120` | Upper bound on one scan. |
| `uploadTrigger` | `{"enabled": true, "prefix": "scans/"}` | Start a run when a point cloud is uploaded under this prefix. It must differ from `orchestration.uploadTrigger.prefix`, or one upload would start both workflows. |

## Run

Digitize the P&IDs first, so there is a plant graph to match against. Then upload a scan:

```bash
aws s3 cp area-7.laz s3://<input bucket>/scans/
```

or start the scan workflow yourself, which also lets you override the settings:

```bash
aws stepfunctions start-execution \
  --state-machine-arn <ScanStateMachineArn from the stack outputs> \
  --input '{"bucket": "<input bucket>", "key": "scans/area-7.laz",
            "config": {"plantGraph": "my-digitization-run", "voxel": 0.008}}'
```

One scan is one AgentCore session, unlike a drawing whose sheets each get their own: segmentation
holds the whole cloud in memory, so splitting it would mean splitting the plant. The session reads
the scan straight from the input bucket (the file is never copied), heartbeats while it works, and
resumes the state machine when it finishes.

## Outputs

Under `s3://<output bucket>/<execution name>/`:

| File | What it is |
|---|---|
| `input.json` | The resolved settings and the plant graph the run matched against. |
| `scan/scene.graph.json` | The scene graph: components with positions in metres, pipes with nominal sizes, types, DEXPI classes and any tags read. |
| `scan/scene.points.npz` | The working points (indices into the cloud) and the node id of each, for checking the segmentation. |
| `scan/issues.json` | Graph rule violations in the scene graph. |
| `scan/classify.json` | Per-component model answers, token usage and cost. |
| `scan/match.json` | The match report: matches, pipe correspondences and inconsistencies. |
| `scan/review.html` | A page for reviewing the report and writing `fixes.json`. |
| `summary.json` | Counts, tags read, timings and cost for the run. |

A run that fails writes `<execution name>/_FAILED.json` with the error, so a caller watching the
output prefix does not wait for a timeout.

## Reviewing the result

`match.json` lists the inconsistency kinds from Armangeon et al. 2026
([arXiv:2602.15584](https://arxiv.org/abs/2602.15584), the IRIS-v2 dataset paper):

- **`pid_not_observed`** — a P&ID item with no counterpart in the scan, with a reason: stepped over
  between matched neighbours (likely hidden or insulated), not reached, or no piping connection on
  the P&ID (a controller in the control room, which no scan can see).
- **`scene_unmatched`** — a scan item with no P&ID counterpart. When all its matched neighbours
  point at one P&ID item of the same category, it is reported with `suspected_part_of`: segmentation
  probably split one item in two.
- **`edges_not_preserved`** and **`pid_connections_missing`** — a connection on one side that the
  other does not have, in either direction.
- **`ambiguous`** — a match accepted without a clear margin over the runner-up.

Download `scan/review.html` next to the sheet images and open it in a browser. Each row shows the
P&ID item cropped from its sheet and the scan item's attributes; the buttons record decisions, and
"Download fixes.json" saves them. Re-run the match with those corrections:

```bash
pidtwin match scene.graph.json plant.graph.json -o match.json --fixes fixes.json
```

## Accuracy

Measured on three synthetic scans of the sample plant (`pidtwin.scan.synthetic`, different noise and
sampling per seed), scored against the generator's ground truth. 18 physical components; the two
large stencilled tags (T-101, V-101) were the only ones the model could read.

| Scan | Components found with the right category | Spurious | Match precision | Match recall |
|---|---|---|---|---|
| seed 0 | 17 / 18 | 0 | 100% | 100% |
| seed 1 | 16 / 18 | 0 | 100% | 92% |
| seed 2 | 16 / 18 | 0 | 100% | 92% |

The component never found is PSV-101, on top of the surge drum: the vessel hides it from every
ground-level station, which is what a real scan would also do. It is reported as not observed.

Equipment, gate valves, flanges, transmitters and level gauges classify correctly. Check valves are
read as ball or butterfly valves, and the control valve as a globe valve on Sonnet (Opus gets it
right) — at scan density the bodies look alike.

**These are synthetic scans.** Expect a real scan to do worse: the geometry is cleaner than reality,
the plant is small, and the rules were tuned on it.

## Limits

- **Tag plates are usually unreadable.** Stencilled tags on large curved surfaces come through; a
  36 x 12 cm plate at 40,000 points per square metre does not have enough points per letter stroke.
  Matching then rests on topology alone, which halves recall. A denser scan (5 mm or finer), or
  photographs registered to the cloud, would be the way to fix this.
- **Pipes thinner than 2" are treated as instrument tubing,** not pipe.
- **One scan must fit in one session.** About 20 million points at the default 1 cm voxel. Split a
  larger plant by area and match each part against the same plant graph.
- **Segmentation is rule-based** and tuned on one synthetic plant. Plants that are not mostly
  long-radius bends and flanged valves are untested.
- **Topology cannot always separate instruments.** Two transmitters on the same vessel can be
  swapped unless classification tells them apart.
- **E57 input needs `pye57`,** which is not in the deployed bundle; convert to LAZ first, or add the
  `e57` extra to `cdk/scanner/requirements.txt`.

## Run locally

```bash
cd pidtwin
python -m venv .venv && .venv/bin/pip install -e '.[scan,digitize]'

# a synthetic scan of the sample plant, with ground truth
.venv/bin/python -m pidtwin.scan.synthetic -o /tmp/scan --labels

# segment -> classify -> match
.venv/bin/pidtwin segment /tmp/scan.laz -o /tmp/scene.graph.json --points /tmp/scene.points.npz
.venv/bin/pidtwin classify /tmp/scene.graph.json /tmp/scene.points.npz /tmp/scan.laz
.venv/bin/pidtwin match /tmp/scene.graph.json plant.graph.json -o /tmp/match.json
.venv/bin/pidtwin review /tmp/match.json /tmp/scene.graph.json plant.graph.json -o /tmp/review.html

# score the segmentation against the generator's ground truth
.venv/bin/python -m pidtwin.scan.evaluate /tmp/scene.graph.json /tmp/scene.points.npz /tmp/scan \
    --pid plant.graph.json
```

Real scan + P&ID pairs are scarce. IRIS / IRIS-v2 (EDF and Centre Borelli) is the only public one we
know of, and it is CC BY-NC-ND 4.0: non-commercial use only, and nothing adapted from it may be
shared. `python -m pidtwin.datasets.iris --accept-license` downloads it for users whose use is
allowed.

## Cost

Segmentation is CPU only: about 20 seconds and $0.01 of AgentCore session time for a 4-million-point
scan. Classification is one short model call per component; on the sample plant, 15 components cost
$0.07 with Claude Sonnet 5.5 or $0.12 with Claude Opus 5.5. A plant with 500 components would be
roughly $2 to $4 per scan. Matching is free.
