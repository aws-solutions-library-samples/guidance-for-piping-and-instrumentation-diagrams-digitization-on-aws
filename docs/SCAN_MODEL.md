# Bring your own point segmentation model

The scan side of the Guidance finds a scan's items in one of two ways: by geometry, with a vision
model naming the components it fits, or from the scanner's photos (see
[Matching a 3D scan](SCAN_MATCHING.md)). You can add a third source: a point segmentation model of
your own, which labels every point of the scan with a class, such as pipe, valve or pump.

The Guidance ships no model weights. It ships three things:

- the contract a model keeps, so any model can plug in;
- the code that turns the model's labels into items in the scene graph, the viewer and the P&ID match;
- a recipe to train one on your own scans, and the code to serve it.

It is optional and off by default. With `scan.model.endpointName` null, nothing in this guide is
deployed or used.

## Table of contents

- [How it works](#how-it-works)
- [The contract](#the-contract)
- [Choosing whose items a scan uses](#choosing-whose-items-a-scan-uses)
- [Serve a model](#serve-a-model)
- [Train a model](#train-a-model)
- [Configuration](#configuration)
- [Costs](#costs)
- [Limitations](#limitations)

## How it works

```
scan (LAS, LAZ, PLY or E57)
  └─ scan workflow, on the AgentCore Runtime
       1. thin the scan to the model's voxel (scan.model.voxel, 3 cm by default)
       2. request ──S3──> SageMaker asynchronous endpoint: your model labels each point
                  <──S3── labels
       3. the labels' connected pieces become items (a valve's handwheel and body are one item)
       4. pipes from primitive fitting, as on the photo-first path; the items attach to them
       5. scene.graph.json, findings.geojson, <scan>.classified.laz with the model's classes,
          model.labels.npz, then the match, as for any scan
```

The endpoint scales to zero instances when no scan is waiting, so it costs nothing between scans.
The first scan after a quiet spell waits a few minutes while an instance starts.

## The contract

One request per scan, or per area on the photo-first path. Requests and responses pass through
`model-io/` in the Guidance's output bucket. `pidtwin.scan.model` defines both.

| | Body (npz) |
|---|---|
| Request | `xyz` (N, 3) float32, metres in the scan's frame, one point per voxel of `scan.model.voxel`; `normal` (N, 3) float32, the scan's own or estimated; `rgb` (N, 3) uint8 and `intensity` (N,) float32 in [0, 1] when the scan has them |
| Response | `label` (N,) integer, an index into `classes`, or -1 for no class; `classes` (C,) strings |

**Normals.** A scanner's normals follow its own sign convention, and estimated ones point either way.
A model that learned one convention does much worse on the other: one checkpoint trained on a
scanner's normals agreed 91% with its own earlier predictions when it was given that scanner's normals,
and 71% when given estimated ones, with most pipe lost. Models from the training recipe below learn on
canonical normals, each sign fixed by its direction (`pidtwin.scan.model.canonical_normals`), and their
`model.json` says `"normals": "canonical"`, so the endpoint applies the same rule to every request. For
a model trained elsewhere, either send it the scanner's own normals (keep them when you export the
scan), or retrain it on canonical normals.

The Guidance makes items from these class names:

| Class | Item |
|---|---|
| `pump` | equipment (pump) |
| `vessel`, `equipment` | equipment (vessel) |
| `valve` | valve |
| `instrument`, `gauge` | instrument |

Other classes, such as `ground` and `structure`, only colour the classified copy. Pipes in the scene
graph come from primitive fitting, which measures their axes and diameters, and the model decides
which of the fitted cylinders are pipe: one stays only if the model labels at least 30% of its points
`pipe` (`pidtwin.scan.model.drop_non_pipes`). Cylinder fitting also fits round steel, pump motors and
vessel nozzles, which the model tells apart. The
classified copy uses the LAS classes listed in [Findings in the viewer](SDMA_CONNECTOR.md#findings-in-the-viewer),
plus 2 for ground and 70 for structure. Other class names take 71 upwards, in the model's order.

A point segmentation model that keeps this contract can run on any SageMaker async endpoint.
`pidtwin.scan.serve` serves Point Transformer V3 checkpoints on the AWS Deep Learning Containers Ray
Serve image for SageMaker (PyTorch 2.15, CUDA 13). For another architecture, replace the functions in
`pidtwin/src/pidtwin/scan/serve/inference.py`, which read the request and write the response;
`serve_app.py` serves whatever they return.

## Choosing whose items a scan uses

`scan.items` sets the default, and a run can choose with `config.items` in the execution input, or
the scan connector's `items` parameter.

| Value | Items from |
|---|---|
| `pipeline` | Geometric fitting and Bedrock classification, or the photos on the photo-first path. The default without a model. |
| `model` | The model alone. No Bedrock classification or photo boxing. The default with a model. |
| `both` | The model's items that the pipeline also found, within a short distance (`pidtwin.scan.model.CONFIRM`), and in a category that agrees. Both methods' costs. |

`both` suits a model you don't trust yet. Each method's mistakes are its own, so the items both find
are mostly real.

## Serve a model

You need a checkpoint and its `model.json`. The training recipe below writes both. `model.json` holds
the Pointcept model config, the class names, the grid size in metres, and how the endpoint tiles a
large scan:

```json
{"model": {"type": "DefaultSegmentorV2", "num_classes": 7, "backbone": {...}},
 "classes": ["ground", "structure", "pipe", "valve", "instrument", "pump", "vessel"],
 "grid": 0.03, "tile": 12.0, "margin": 1.0, "rotations": 4, "normals": "canonical"}
```

1. Set the endpoint's name in `cdk/config.json` and deploy. This creates the endpoint's role, lets the
   scan runtime invoke that endpoint and no other, and adds a SageMaker Runtime VPC endpoint so the
   runtime can reach it from the Guidance's VPC (with your own VPC and `vpc.createVpcEndpoints` false,
   give the runtime's subnets a route to SageMaker Runtime yourself):

   ```json
   "scan": { "model": { "endpointName": "scan-segmentation", "voxel": 0.03, "timeoutMinutes": 60 } }
   ```

   ```bash
   cd cdk && cdk deploy --all
   ```

2. Package the checkpoint. This bundles Pointcept's Python sources (MIT), fetched from GitHub at a
   pinned commit, with the Ray Serve application that runs the model. `torch_scatter` and
   `torch_cluster` have no build for the image's PyTorch, so the archive carries small plain-PyTorch
   stand-ins for the parts Pointcept uses (`pidtwin/src/pidtwin/scan/serve/compat/`):

   ```bash
   cd pidtwin
   .venv/bin/pidtwin scan model package model.pth --config model.json -o model.tar.gz
   ```

3. Deploy the endpoint:

   ```bash
   .venv/bin/pidtwin scan model deploy model.tar.gz --name scan-segmentation
   ```

   `--tag KEY=VALUE`, repeated, tags the model, its endpoint config and the endpoint, as `tags` in
   `cdk/config.json` does for the stacks.

   It uploads the archive to `model-io/models/` and creates the model, the endpoint and its scaling.
   GPU capacity is often short. By default the endpoint tries `ml.g5.xlarge` (A10G), then
   `ml.g6.xlarge` (L4), for up to 15 minutes each (SageMaker instance pools). Give your own order with
   `--instance`, comma-separated, up to five types. An endpoint that gets no instance stays in
   `Creating` until it fails, and only then can it be deleted.
   Deploying again under the same name replaces the model in place. The first start takes about ten
   minutes, because the endpoint installs `spconv` and the other packages in
   `pidtwin/src/pidtwin/scan/serve/requirements.txt`. The image's CUDA 13 needs a GPU of the Turing
   generation or later (T4, A10G, L4 and newer), and the SageMaker inference AMI that `deploy` selects.

To remove it, run `pidtwin scan model delete scan-segmentation`, then set `endpointName` back to null
and deploy.

## Train a model

The recipe trains on your scans alone. Every public pretrained 3D segmentation checkpoint we know of
traces back to datasets licensed for non-commercial research only. So the backbone is pretrained
self-supervised on your own scans, with the Sonata recipe, before it learns your classes.

No point needs a hand label. The labels come from what already works:

- **Ground, structure and pipe** come from primitive fitting, run tile by tile.
- **Valves, instruments, pumps and vessels** come from a 2D detector's boxes on the scan's panoramas,
  projected onto the points each panorama sees. The detector can be a Bedrock vision model
  (`--detector bedrock`, priced per view), or a model of your own (`--detector module:function`).

Points neither source names are left unlabelled, not counted as background. See
`pidtwin/src/pidtwin/scan/train/weak.py` for how the two sources combine.

1. **Load** the scan at 3 cm, with colour and normals:

   ```bash
   .venv/bin/pidtwin scan load site.e57 --voxel 0.03 -o site.npz
   ```

2. **Make the weak labels.** Hold out an area or two whose items you know, so you can judge the
   model where it never trained:

   ```bash
   .venv/bin/pidtwin scan train weak geometric site.npz -o weak/
   .venv/bin/pidtwin scan train weak photo site.npz --e57 site.e57 -o weak/      # optional, needs panoramas
   .venv/bin/pidtwin scan train weak build site.npz -o weak/ --hold-out area1=120,40,135,55
   ```

   Without `photo`, the model learns ground, structure and pipe only, and finds no items.

3. **Train** on SageMaker. Create the scoped role once, then run a smoke job before the full run:

   ```bash
   .venv/bin/pidtwin scan train role
   .venv/bin/pidtwin scan train launch weak/ --smoke
   .venv/bin/pidtwin scan train launch weak/
   .venv/bin/pidtwin scan train status pidtwin-pointseg-<time>
   .venv/bin/pidtwin scan train fetch pidtwin-pointseg-<time> -o run/
   ```

   The job pretrains for 800 epochs, then fine-tunes for 600. `run/` holds `model.pth`,
   `model.json`, the logs, and the predictions for the held-out areas. Serve `run/model.pth` with
   `run/model.json`, as above.

The role can reach one prefix (`pidtwin-pointseg/`) of the account's SageMaker bucket, the
training-job logs, and the public PyTorch 2.15 training image. If you created the role with an
earlier version, run `pidtwin scan train role` again: it updates the role's policy.

## Configuration

| Setting | Default | What it does |
|---|---|---|
| `scan.model.endpointName` | `null` | Your model's SageMaker async endpoint. null: no model. |
| `scan.model.voxel` | `0.03` | The voxel the scan is thinned to for the model, in metres. Use the grid the model trained at. |
| `scan.model.timeoutMinutes` | `60` | How long a scan waits for the labels, cold start included (5 to 60). |
| `scan.items` | `null` | `pipeline`, `model` or `both`; null: `model` with a model, else `pipeline`. |

## Costs

| | Pricing |
|---|---|
| Endpoint | The instance's hourly price while it runs. `ml.g5.xlarge` by default (`--instance`); it scales to zero after about 10 minutes idle. |
| Training | The training instance for the job's duration: a full run on `ml.g5.xlarge` takes about 3.5 hours for a site of 5.5M points at 3 cm. |
| Weak labels with `--detector bedrock` | The vision model's price per view: twelve views per panorama. |

## Limitations

- Pipes in the scene graph come from primitive fitting. The model can remove a fitted cylinder, but
  cannot add a pipe the fitting missed.
- The model's items carry no tags. Tags come from the photo-first path's tag survey, so `both` on
  that path combines the model's items with the photos' tags.
- `pidtwin.scan.serve` serves Point Transformer V3 from Pointcept. Other architectures need their own
  handler.
- A model trained on one site may not carry over to a different kind of plant. Hold out areas, and
  judge the model there before trusting it.
