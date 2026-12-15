# Matching a 3D scan to the P&IDs

A laser scan of a plant records what was actually built. The P&IDs record what was designed, and on
an older plant the two have drifted apart. This part of the Guidance turns a point cloud into a
graph of the same kind the digitizer produces, matches the two graphs, and reports where they
disagree so a reviewer can decide which side is wrong.

It is optional and off by default: with `scan.enabled` false in `cdk/config.json`, none of it is
deployed.

There are two ways to build the scan side, picked by what the scan carries:

- **Geometry** (any LAS, LAZ, PLY or E57 file): the whole cloud is segmented into pipes and
  components, and a model names each component from renders of its points. This is the default,
  and the one the synthetic demo runs.
- **Photo-first** (an E57 file exported with its panoramas, `scan.photoFirst.enabled`): for one area
  of the scan, a vision model finds the valves, instruments, pumps and vessels in the scanner's
  photos and reads the tag plates, and the point cloud supplies the pipes that join them. On a real
  site this found every pump the geometry path missed, and it is the only path that reads tags
  reliably. See [Photo-first](#photo-first).

On either path, a point segmentation model of your own can supply the items instead, or confirm the
pipeline's. See [Bring your own segmentation model](SCAN_MODEL.md).

## Table of contents

- [How it works](#how-it-works)
- [Photo-first](#photo-first)
- [Deploy](#deploy)
- [Run](#run)
- [Outputs](#outputs)
- [Reviewing the result](#reviewing-the-result)
- [Accuracy](#accuracy)
- [Limits](#limits)
- [Run locally](#run-locally)
- [Validation kit](#validation-kit)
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

## Photo-first

Mobile-mapping and many terrestrial scanners record panoramas with the points, and an E57 export
can carry them with their poses. Where it does, the photos are far better at saying *what* an item
is than the points are, and they are the only place a tag plate is legible: a 36 x 12 cm plate has
too few points per letter at any normal scan density. Photo-first lets each source do what it is
good at.

```
E57 (points + panoramas), one area ──fit──▶ pipe network ─────────────────────────────┐
         │                                                                             ├─▶ scene graph ─match─▶ report
         ├──views of the area ──box──▶ items in the photos ──place in 3D──▶ items ─────┤
         └──survey panoramas ──read──▶ tag plates ──place in 3D, confirm──▶ tags ──────┘
```

1. **Pipes** (no model calls). `scan/primitives.py` fits the ground, planes and cylinders to the
   area plus a 2 m margin, and `scan/graph.py` joins the cylinders into pipe runs with tees,
   elbows and open ends.
2. **Items.** Pinhole views are cut from every panorama that sees the area (about 600 for a
   5 x 5 m pump pad on a mobile-mapping scan) and a vision model boxes the valves, gauges,
   instruments, pumps and vessels in each. Each box is placed in 3D by casting rays through it
   into the point cloud, sightings of one item from different panoramas are merged, and items
   seen from too few of the panoramas that had a clear view of them are dropped (that removes
   most misdetections).
3. **Tags.** A sample of panoramas over the area is surveyed for tag plates. Each reading is
   placed in 3D the same way and confirmed by a second panorama that faces the plate's readable
   side. Tags attach to items by letter code (a `P-` tag goes to a pump, not the vessel beside it);
   where two plates stand between two items, readable and unreadable plates are assigned one to
   one, by least total distance. An equipment code painted on a cylinder the fit took for a pipe
   (horizontal exchangers and drums look like big pipes) turns that cylinder into equipment.
4. **Join.** A valve on a pipe's body splits it and sits inline; a valve at a pipe end replaces the
   end; an instrument hangs off the nearest pipe by an impulse line; equipment takes every pipe end
   inside its footprint as a nozzle. Items near no pipe are kept, marked unconnected.

The scene graph then goes to the same matcher as the geometry path. Matching anchors on tags, so
on a real site the tags are what make the match work: without them it found no pairs at all.

Photo-first works one area per run, given as a box in the scan's own coordinates (find them in a
point cloud viewer such as CloudCompare). An area is the size of a pump pad or a skid, not a
whole site: boxing the photos is the main cost (see [Cost](#cost)).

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
| `maxScanPoints` | `20000000` | Largest scan accepted, in points after thinning to `voxel` (a 4 mm scan keeps about a quarter of its points at 1 cm). Files with more than 4× as many raw points are refused before thinning. On a real scan, 17.6M working points peaked at 3.6 GiB of the session's 8 GB; time is the tighter limit (about 36 min locally for that area). |
| `scanTimeoutMinutes` | `120` | Upper bound on one scan. |
| `uploadTrigger` | `{"enabled": true, "prefix": "scans/"}` | Start a run when a point cloud is uploaded under this prefix. It must differ from `orchestration.uploadTrigger.prefix`, or one upload would start both workflows. |
| `photoFirst.enabled` | `false` | Take the [photo-first](#photo-first) path for E57 files with panoramas. Other files, and E57 files without panoramas, still take the geometry path; the run's summary says so. |
| `photoFirst.box` | `null` | The area, `[xmin, ymin, zmin, xmax, ymax, zmax]` in the scan's metres. Normally set per run; a photo-first run without one is rejected. |
| `photoFirst.boxModelId` | `us.anthropic.claude-sonnet-5-5` | Vision model that boxes items in the photos, and answers which item a sign labels when distance leaves it open. |
| `photoFirst.tagSurvey` | `true` | Read tag plates from the photos. Without tags, matching has nothing to anchor on. |
| `photoFirst.surveyModelId` | `us.openai.gpt-6.1-sol` | Model that reads and re-reads tag plates. |
| `photoFirst.surveyPanoramas` | `15` | Panoramas the tag survey reads, spread over the area (1 to 100). |
| `photoFirst.photoCheck` | `true` | Ask `boxModelId` which item a sign labels when distance leaves it open. |
| `model`, `items` | `null` | Your own point segmentation model, and whose items a scan uses. See [Bring your own segmentation model](SCAN_MODEL.md#configuration). |
| `epsg` | `null` | EPSG code of the scans' coordinates, for scans that declare none; a scan's own code wins. `findings.geojson` carries it, and the Spatial Data Portal draws the findings only in the scan's EPSG system. |

The photo-first models must be in `digitization.allowedModelIds` too. With photo-first, the session
downloads the whole E57 file (panoramas included), so `maxScanMb` must cover it - a site export
with its panoramas runs to several GB - while `maxScanPoints` applies only to the points inside
the area and its margin.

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

For a photo-first run, name the area:

```bash
aws stepfunctions start-execution \
  --state-machine-arn <ScanStateMachineArn from the stack outputs> \
  --input '{"bucket": "<input bucket>", "key": "scans/site.e57",
            "config": {"photoFirst": {"enabled": true, "box": [100, 50, 0, 105, 55, 5]}}}'
```

One file can serve several areas: start one execution per area. Each reads only its own area's
points.

Scans kept in Spatial Data Management on AWS can be matched without copying them: see the
[scan connector](SDMA_CONNECTOR.md#scan-connector).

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
| `scan/scene.points.npz` | The working points (indices into the cloud) and the node id of each, for checking the segmentation (geometry path). |
| `scan/issues.json` | Graph rule violations in the scene graph. |
| `scan/<name>.classified.laz` | The whole scan with each point's LAS class (`pidtwin.scan.findings.CLASS_CODES`) and item number (point source id), for [viewing the segmentation](SDMA_CONNECTOR.md#findings-in-the-viewer) (geometry path). |
| `scan/findings.geojson` | The scene graph's items (points, each with a box) and pipes (lines), and with a match, each one's match status, for the [Spatial Data Portal's point cloud viewer](SDMA_CONNECTOR.md#findings-in-the-viewer). In the scan's EPSG system, or `scan.epsg`; with neither it has no `crs`, and the viewer does not draw it. |
| `scan/classify.json` | Per-component model answers, token usage and cost (geometry path). |
| `scan/photofirst.json` | Photo-first report: items found, how each was attached, items dropped as rarely seen, labelled shells, each tag's outcome and the cost per step. |
| `scan/boxes.json` | Every view the items came from, with its boxes (photo-first). |
| `scan/tags.json` | Tag readings placed in 3D, with their confirmation status (photo-first with `tagSurvey`). |
| `scan/match.json` | The match report: matches, pipe correspondences and inconsistencies. |
| `scan/review.html` | A page for reviewing the report and writing `fixes.json`. |
| `summary.json` | The path taken (`geometry` or `photo-first`, with a note when photo-first was asked for but not possible), counts, tags read, timings and cost. |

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

Download `scan/review.html` and open it in a browser; the sheet images are embedded in it. Each row
shows the P&ID item cropped from its sheet and the scan item's attributes; the buttons record
decisions, and "Download fixes.json" saves them: pairs to force (`match`) or rule out (`forbid`),
scan items not on the P&ID (`extra`), and P&ID items not in the scan (`missing`). Re-run the match
with those corrections:

```bash
pidtwin match scene.graph.json plant.graph.json -o match.json --fixes fixes.json
pidtwin review match.json scene.graph.json plant.graph.json -o review.html --fixes fixes.json
```

In SDMA, upload `fixes.json` to the asset instead (see
[Scan and P&ID in one asset](SDMA_CONNECTOR.md#scan-and-pid-in-one-asset)).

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

### On a real site

Both paths were also run on a scan of an operating process plant: a registered mobile-mapping
export of one process unit, about 100 million points at 4 mm spacing with about 500 panoramas.
The site has no P&IDs, so each area's answer key was built with the [validation kit](#validation-kit),
and the check pages were answered by a person with no piping background. The scan and the answer
keys belong to the site's owner and are not part of this Guidance.

| Area | What the answer key has | Geometry path | Photo-first |
|---|---|---|---|
| Pump skid | 5 pumps, 12 valves on their lines, 3 readable pump tags | 0 / 5 pumps (3 / 5, 0 / 12 valves, with an earlier variant that classified pipe ends from the photos) | 5 / 5 pumps, no duplicates; tags 3 / 3; 10 valves on the pump lines; 8 matched pairs: equipment 3 right, valves 2 right and 1 wrong |
| Exchanger bay | 3 horizontal exchangers and a drum, each with a painted tag | fitted as pipe | 4 / 4 found from their painted tags (photo detection alone found 1 or 2) |
| Pump pad (not used for tuning) | 2 pumps, 2 tags | - | 2 / 2 pumps, no duplicates; tags 1 / 2 (the other sign was read from one panorama only); 4 matched pairs, all right |

What to take from it:

- **Photos find the equipment.** Pumps sit behind valves and motors, where the point cloud sees a
  tangle; in the photos they are obvious.
- **Matching rests on tags.** On the pump pad, before two tag-attachment bugs were fixed (and so
  with no tags attached), the matcher found no pairs at all.
- **The first two areas were used to tune the rules,** so only the pump pad is an independent
  result, and a small one. Each answer key covers what a non-specialist can check from photos; the
  valve types in it are those two models agreed on, not an engineer's reading.
- **Two signs side by side fooled the models.** Asked which pump a sign belonged to, no model tried
  got it right: the camera angle made the sign look as if it stood in front of the other pump. The
  one-to-one assignment of readable and unreadable plates got it right.
- **Other box models.** On 120 views a person had labelled, GPT-6.2 Astra found about twice as many
  of the valves the default model missed, at about four times the cost and with unmeasured
  precision; Claude Fable 5.2 found fewer. Both need adding to `MODELS` and `allowedModelIds`
  before use (Fable also needs a Bedrock data-retention setting other than the default).

## Limits

- **Tag plates are usually unreadable from the points.** Stencilled tags on large curved surfaces
  come through; a 36 x 12 cm plate at 40,000 points per square metre does not have enough points
  per letter stroke. Matching then rests on topology alone, which halves recall. With an E57 that
  carries its panoramas, the [photo-first](#photo-first) path reads tags from the photos instead.
- **Pipes thinner than 2" are treated as instrument tubing,** not pipe.
- **One scan must fit in one session.** About 20 million points at the default 1 cm voxel. Split a
  larger plant by area and match each part against the same plant graph.
- **Segmentation is rule-based** and tuned on one synthetic plant. Plants that are not mostly
  long-radius bends and flanged valves are untested.
- **Topology cannot always separate instruments.** Two transmitters on the same vessel can be
  swapped unless classification tells them apart.

Photo-first adds its own:

- **It needs the panoramas in the E57 file,** with their poses. LAS, LAZ and PLY carry no photos.
- **One area per run.** The cost scales with the number of views of the area, not its points.
- **A plate is legible only from the side it faces,** and a sign read from one panorama is not
  attached (it is reported as single-view). Scans with few panoramas near a sign lose it.
- **Model answers vary from run to run.** Boxes and readings are cached per run, but a new run can
  find a slightly different set of valves.
- **Horizontal exchangers look like pipes** to both the photos and the fit. Only a painted
  equipment tag on the shell identifies them.
- **Dense skids need a specialist** to check the result; the validation kit's questions are kept
  to what anyone can answer, and a dense skid has few such questions.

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

Photo-first on an E57 file with panoramas, one area at a time (the box is in the scan's metres):

```bash
B="100 50 0 105 55 5"
.venv/bin/pidtwin scan info site.e57                                   # stations, points, panoramas
.venv/bin/pidtwin scan load site.e57 -o /tmp/area.npz --bbox 98 48 -2 107 57 7
.venv/bin/pidtwin scan segment /tmp/area.npz -o /tmp/area.seg.json --voxel 0.03 --trials 20000
.venv/bin/pidtwin scan graph /tmp/area.seg.json -o /tmp/area.scene.graph.json
.venv/bin/python -m pidtwin.scan.survey site.e57 -o /tmp/survey --panoramas 15 --box 99 49 -50 106 56 50
.venv/bin/pidtwin scan tags site.e57 --cloud /tmp/area.npz -o /tmp/tags --survey /tmp/survey/tags.json
.venv/bin/pidtwin scan photofirst /tmp/area.scene.graph.json --e57 site.e57 --cloud /tmp/area.npz --box $B \
    --tags /tmp/tags/placed.json --survey /tmp/survey/tags.json -o /tmp/area.graph.json
.venv/bin/pidtwin match /tmp/area.graph.json plant.graph.json -o /tmp/match.json
```

Boxes are cached in the run's work folder, so a second `scan photofirst` on the same area costs
nothing. `pidtwin scan load ... -o area.e57` writes a cropped E57 for viewing the area in a point
cloud viewer.

Real scan + P&ID pairs are scarce. IRIS / IRIS-v2 (EDF and Centre Borelli) is the only public one we
know of, and it is CC BY-NC-ND 4.0: non-commercial use only, and nothing adapted from it may be
shared. `python -m pidtwin.datasets.iris --accept-license` downloads it for users whose use is
allowed.

## Validation kit

Most plants that have a scan have no P&IDs you can share, so there is nothing to score against.
`pidtwin.scan.truth` builds an answer key for one pump area from the scan's photos, without using
any of the segmentation (the answer key must not come from the system under test). It works at
two levels so that someone with no piping background can stand behind it:

- **What a person checks.** A self-contained page (`check.html`, photos embedded) asks only what
  anyone can answer from the photos: is this a pump, which pump does this sign belong to, do these
  two pipes join, how many handwheels are on this pipe.
- **What two models agree on.** Claude Opus and Claude Sonnet each trace every pump's suction and
  discharge line from the same photos. Only items both traced alike are kept; the disputed ones
  are recorded beside the line.

```bash
# the area's points, and the tags read in it (see Run locally)
.venv/bin/python -m pidtwin.scan.truth draft site.e57 --cloud /tmp/area.npz --box $B \
    --tags /tmp/tags/placed.json -o /tmp/truth --title "PUMP PAD"
# open /tmp/truth/check.html in a browser, answer, and download answers.json
.venv/bin/python -m pidtwin.scan.truth build /tmp/truth/skid.consensus.json --answers answers.json \
    -o /tmp/truth/skid --title "PUMP PAD"
# score a scene graph against it (2D box: x0 y0 x1 y1)
.venv/bin/pidtwin match /tmp/area.graph.json /tmp/truth/skid.graph.json -o /tmp/truth.match.json
.venv/bin/pidtwin scan score /tmp/area.graph.json /tmp/truth/skid.graph.json /tmp/truth.match.json \
    --box 100 50 105 55
```

On a pump pad with two pumps, `draft` found both, put the readable sign on the right one and cost
$0.42. Where the lines are insulated, the two models may agree on no valves at all; the check page
then carries the person's handwheel counts only.

`build` writes the answer key as a plant graph (`skid.graph.json`), a drawn P&ID sheet with a
legend (`skid.png`) and a plain list of the equipment, valves and connections (`skid.truth.json`).
The score reports pumps found (and duplicates), tags on the right pump, valves on each pump's lines
against the key, and how many matched pairs were right.

The kit traces pump lines, so it suits pump pads and skids. A dense treatment skid, where lines
cannot be followed in photos, needs a piping specialist instead.

## Cost

Segmentation is CPU only: about 20 seconds and $0.01 of AgentCore session time for a 4-million-point
scan. Classification is one short model call per component; on the sample plant, 15 components cost
$0.07 with Claude Sonnet 5.5 or $0.12 with Claude Opus 5.5. A plant with 500 components would be
roughly $2 to $4 per scan. Matching is free.

Photo-first, for one 5 x 5 m pump pad on a mobile-mapping scan:

| Step | Model | Cost |
|---|---|---|
| Boxing about 600 views of the area | Claude Sonnet 5.5 | about $4 |
| Tag survey of 15 panoramas | GPT-6.1 Sol | about $1.20 |
| Confirming the tags, and the sign check | as above | a few cents |
| Pipe fit of 13 million points | - | about 2 minutes on a laptop; session time is cents |

Downloading a site export of several GB to the session adds a few minutes per run. The
validation kit costs about $0.50 to $2 per area in model calls, depending on how many pumps it traces.
