# SDMA connector

[Spatial Data Management on AWS](https://docs.aws.amazon.com/solutions/latest/spatial-data-management-on-aws/)
(SDMA) keeps governed, versioned assets and runs
[connectors](https://docs.aws.amazon.com/solutions/latest/spatial-data-management-on-aws/connectors-overview.html)
when they change. This Guidance can deploy a connector so that each P&ID uploaded to an SDMA asset is
digitized automatically. The plant graph, DEXPI export, rule violations and sheet overlays come back
as derived files of the drawing, and the run's status and counts become metadata on it.

The connector is optional and off by default. Without it, nothing below is deployed.

## How it works

```
SDMA asset: upload area-7.pdf
  └─ connector "P&ID digitization" (approved on the asset template)
       1. lambdaInvoke  SdmaStart ──StartExecution──> digitization workflow (name = invocation id)
                                                       reads the drawing in place from SDMA's content bucket
                                                       writes s3://<OutputBucket>/<invocation id>/...
       2. wait          polls the output prefix every 60 s; no compute is held while waiting
            on success: derived files  plant.dexpi.xml, plant.graph.json, plant.issues.json,
                                       overlays/<sheet>.overlay.png (previews)
                        file metadata  pnidStatus, pnidSheets, pnidSheetsSucceeded, pnidNodes,
                                       pnidEdges, pnidModelId, pnidCostUsd, pnidExecutionArn
            on _FAILED.json: the invocation fails with the workflow's error
```

- **Why a Lambda step.** SDMA signs `rest` steps with Signature Version 4 for SageMaker, Lambda,
  Bedrock and API Gateway only, so it cannot call Step Functions directly. `SdmaStart` is a small
  function that checks the request and starts the execution.
- **One run per file version.** The execution is named after the connector invocation, so its output
  prefix is known to the wait step, and a retried step does not start a second run.
- **Partial runs.** If some sheets fail, the run's plant graph covers the sheets that succeeded. SDMA
  ingests it and sets `pnidStatus` to `PARTIAL`. If every sheet fails, or the drawing cannot be read,
  the workflow writes `_FAILED.json` and the connector invocation fails.
- **Re-running.** Run the connector on demand from the file in the Spatial Data Portal. The trigger
  takes optional `modelId`, `detect` (`tiled` or `single`) and `reviewModelId` parameters. Leave
  them empty for the deployment defaults. Models must be in `digitization.allowedModelIds`.

### Networking

By default this Guidance runs in its own VPC, separate from SDMA's. The two need no network path
between them, because every call goes through an AWS API:

- SDMA's connector Lambda assumes the connector role and invokes `SdmaStart` through its STS and
  Lambda endpoints, and reads the results through its S3 endpoint.
- The Guidance reads drawings from SDMA's content bucket through its own S3 gateway endpoint.

IAM roles and bucket permissions control access; neither VPC needs a route to the other.

You can deploy into SDMA's VPC instead, with `vpc.vpcId`, `vpc.subnetIds` and `vpc.routeTableIds`
(see [Configuration](CONFIGURATION.md#vpc-and-endpoints-networking)). That saves the cost of a
second set of interface endpoints, but it changes SDMA's network:

- SDMA's VPC has no endpoints for Bedrock Runtime, Bedrock AgentCore or Step Functions, so they
  must be added to it. Either set `vpc.createVpcEndpoints` with only `endpoints.bedrockRuntime`,
  `endpoints.agentCore` and `endpoints.stepFunctions` turned on, or add them yourself. SDMA's VPC
  already has CloudWatch Logs and S3 endpoints, and a second Logs endpoint with private DNS would
  conflict with it.
- SDMA's S3 gateway endpoint allows only principals of your account. AgentCore Runtime fetches the
  agent's code from service-owned `acr-code-*` buckets as the AgentCore service, so that endpoint's
  policy needs the same extra statement as this Guidance's own S3 endpoint
  (`cdk/lib/constructs/networking.ts`). Otherwise the agent cannot start.
- The subnets must be in Availability Zones where AgentCore Runtime supports VPC connectivity.

Keeping a separate VPC is simpler: the Guidance then deploys and deletes without touching SDMA.

## Prerequisites

- SDMA deployed in the same account and Region as this Guidance.
- This Guidance's prerequisites (see the [README](../README.md#prerequisites)).

## 1. Find the SDMA values

Run these in the SDMA deployment's Region:

```bash
# roles SDMA uses with the connector: the two invocation functions run it (they usually share a
# role), and ResourceOperationFunction test-assumes the role when you create the connector
for f in ConnectorInvocationFunction ConnectorInvocationAsyncFunction ResourceOperationFunction; do
  aws lambda get-function-configuration --function-name SpatialDataManagement-$f --query Role --output text
done

# content bucket: the AssetBucketName output of SDMA's AssetManagementStack nested stack
aws cloudformation describe-stacks \
  --stack-name "$(aws cloudformation describe-stack-resources --stack-name <sdma stack> \
      --query "StackResources[?starts_with(LogicalResourceId,'AssetManagementStack')].PhysicalResourceId" --output text)" \
  --query "Stacks[0].Outputs[?OutputKey=='AssetBucketName'].OutputValue" --output text

# its default encryption: leave contentBucketKmsKeyArn empty for AES256 (SSE-S3)
aws s3api get-bucket-encryption --bucket <content bucket> \
  --query 'ServerSideEncryptionConfiguration.Rules[0].ApplyServerSideEncryptionByDefault'
```

## 2. Deploy

Add the values to `cdk/config.json`:

```json
{
  "sdma": {
    "enabled": true,
    "contentBucketName": "<content bucket>",
    "contentBucketKmsKeyArn": "<key ARN, or empty>",
    "trustedRoleArns": ["<invocation role ARN>", "<resource operation role ARN>"]
  }
}
```

Then deploy as usual, in the SDMA Region:

```bash
cd cdk
AWS_REGION=<sdma region> cdk deploy --all
```

Besides the two usual stacks, this deploys `PNIDDigitization-Sdma` with:

- `SdmaStart`, the bridge function, in the Guidance's VPC;
- the role SDMA assumes, `SpatialDataManagementContentDerivation-PNIDDigitization-Sdma`. It may
  only invoke `SdmaStart` and read the output bucket.

It also lets `PrepareInput` read the content bucket, and allows `states:StartExecution` through the
Step Functions VPC endpoint.

## 3. Create the connector in SDMA

Render the connector configuration from the stack outputs:

```bash
AWS_REGION=<sdma region> node sdma/render-connector.mjs > pnid-connector.json
```

In the Spatial Data Portal:

1. Go to **Library settings** > **Connectors** > **Derive content**, and choose **Create deriver**.
2. Name it, choose the **AWS Lambda** connector type, paste `pnid-connector.json`, and choose
   **Create**. SDMA checks the configuration and that it can assume the role.
3. Open the asset template for your drawings and add the connector to its permitted connectors.
   The connector runs only for assets created from templates that permit it.

## 4. Try it

Create an asset from that template and upload a drawing, for example
`samples/synthetic_pid_1001.png`. The file's connector invocations show the run as in progress
until the workflow finishes, typically a few minutes per sheet. The derived files then appear under
the drawing.

To follow the run in Step Functions, open the execution named after the invocation id, or the
`pnidExecutionArn` metadata once it is set.

## Scan connector

With `scan.enabled` as well (see [Matching a 3D scan](SCAN_MATCHING.md)), the connector stack also
deploys `SdmaStartScan`, which starts the scan-matching workflow. Each point cloud uploaded to an asset
(LAS, LAZ, PLY or E57) is then segmented and matched against a plant graph, and the results come back
as derived files of the scan.

One connector is enough. The drawing side can also run as [staged connectors](SDMA_STAGES.md),
because a drawing splits into sheets. A scan does not split: it is one execution and one agent
session, because segmentation holds the whole cloud in memory. The connector works the same way as
the drawing connector: a `lambdaInvoke` step, then an output-driven `wait` that holds no compute.

```
SDMA asset: upload area-7.e57
  └─ connector "3D scan matching"
       1. lambdaInvoke  SdmaStartScan ──StartExecution──> scan workflow (name = invocation id)
       2. wait          polls s3://<OutputBucket>/<invocation id>/summary.json every 60 s
            on success: derived files  scene.graph.json, issues.json, match.json, review.html, and
                                       classify.json, or photofirst.json and tags.json, by path;
                                       findings.geojson, drawn by the point cloud viewer
                        file metadata  scanStatus, scanPath, scanEquipment, scanValves,
                                       scanInstruments, scanPipes, scanPlantGraph, scanMatched,
                                       scanCostUsd
            on _FAILED.json: the invocation fails with the workflow's error
```

The trigger takes five optional parameters. Left empty, `modelId`, `photoFirstBox`, `epsg` and `items`
take the deployment's `scan` defaults, and `plantGraph` means no match in this run (see
[Scan and P&ID in one asset](#scan-and-pid-in-one-asset)):

| Parameter | Meaning |
|---|---|
| `modelId` | Bedrock model that classifies components. Must be in `digitization.allowedModelIds`. |
| `plantGraph` | Match in this run against `latest`, a digitization run, or an `s3://` URI in the output bucket. For a drawing digitized by the connector above, the run is the drawing's connector invocation id. Empty: no match here. |
| `items` | Whose items the scene graph takes: `pipeline`, `model` (your own point segmentation model) or `both`. Empty: `scan.items`. See [Bring your own segmentation model](SCAN_MODEL.md#choosing-whose-items-a-scan-uses). |
| `epsg` | EPSG code of the scan's coordinates, such as `32615`, when the file declares none. Empty: `scan.epsg`. See [Findings in the viewer](#findings-in-the-viewer). |
| `photoFirstBox` | `xmin,ymin,zmin,xmax,ymax,zmax` in the scan's site metres. Takes the [photo-first](SCAN_MATCHING.md#photo-first) path for that area of an E57 scan with panoramas. To work several areas of one scan, run the connector on demand once per area. |

To create it, render the configuration and add it as a second deriver, as in
[step 3](#3-create-the-connector-in-sdma):

```bash
AWS_REGION=<sdma region> node sdma/render-connector.mjs PNIDDigitization scan > pnid-scan-connector.json
```

Then add it to the permitted connectors of the asset template for your scans. The connector role is
the same one the drawing connector uses.

- **Size.** `scan.maxScanMb` and `scan.maxScanPoints` apply as they do for S3 uploads. A whole-site
  E57 export with panoramas can be several GB.
- **Run time.** A scan can take up to `scan.scanTimeoutMinutes`. The wait allows 24 hours, the
  workflow's own limit.
- **The review page.** `review.html` is attached as a derived file, with the sheet images embedded.
  Download it to review the match; the portal does not render it.

### Scan and P&ID in one asset

Upload the drawing and the scan to the same asset, and a third connector matches them once both
have a graph, in whichever order they finish:

```
SDMA asset: area-7.pdf + area-7.e57
  ├─ "P&ID digitization" ──> plant.graph.json (derived file of area-7.pdf) ─┐
  ├─ "3D scan matching"  ──> scene.graph.json (derived file of area-7.e57) ─┤ each upload starts
  └─ "Scan + P&ID - match" <────────────────────────────────────────────────┘ the pair connector
       lambdaInvoke  SdmaPair: records the graph under s3://<OutputBucket>/sdma-pairs/<asset>/,
                     and if the asset has the other graph too, matches them
            matched: match.json, review.html and scan-match-ready.json, next to the file whose
                     graph came last
                     asset metadata  scanMatchStatus (PENDING or MATCHED), scanMatched,
                                     scanPidComponents, scanPidNotObserved, scanSceneUnmatched,
                                     scanFixes
            pending: scanMatchStatus PENDING, nothing attached
```

- **Fan-in.** SDMA cannot wait for two connectors, so `SdmaPair` counts for itself, as the
  [staged merge](SDMA_STAGES.md#how-the-stages-hand-over) does: the graph attached last starts the
  match. When both finish within seconds, both runs may match, with the same result.
- **One plant and one scan per asset.** The newest graph of each kind is used, so re-running
  either connector matches again against the other's latest graph. Works with the single P&ID
  connector and with the staged ones (stage 3 also attaches `plant.graph.json`).
- **Review decisions.** Download `review.html`, decide, and choose "Download fixes.json". Upload
  that file to the asset: the pair connector keeps the decisions for the asset, matches again with
  them, and attaches the new `match.json` and `review.html` under the uploaded file. The new page
  starts from the decisions, so review can go on from there; upload its `fixes.json` in turn, which
  replaces the earlier one. The decisions also apply when either connector re-runs later.
  `scanFixes` on the asset counts the decisions applied. Any file whose name contains `fixes` and
  ends in `.json` counts, so a browser's `fixes (1).json` works too.
- **Asset attributes.** The asset template must declare the attributes in
  `cdk/sdma/pair-attributes.json`; a connector may write attributes the template does not allow,
  and the asset then fails validation the next time it is edited.

- **Review alert.** Every match, including a re-match with uploaded fixes, attaches
  `scan-match-ready.json`, and the "Scan + P&ID - review alert" notification connector, a publisher
  on the asset template, tells the
  project's owners and managers in the portal inbox, for example "Scan match ready for review:
  area-7. 13 of 17 P&ID components matched; 4 not seen in the scan, 1 scan components not on the
  P&ID." It triggers on the file because a connector's metadata write raises no asset event, as for
  the [P&ID review alert](SDMA_STAGES.md#when-a-result-needs-review). It is not named
  `*.review.json`, so it does not start the P&ID alert too. Later uploads to the asset can repeat
  earlier alerts (see [SDMA_STAGES.md](SDMA_STAGES.md), item 9).

Render the pair connector and add it as a third deriver, render the alert and add it as a
notification connector, and permit all of them on the asset template:

```bash
AWS_REGION=<sdma region> node sdma/render-connector.mjs PNIDDigitization pair > pnid-pair-connector.json
AWS_REGION=<sdma region> node sdma/render-connector.mjs PNIDDigitization pair-alert > pnid-pair-alert.json
```

### Viewing a scan in the portal

The Spatial Data Portal streams a LAS or LAZ scan into its point cloud viewer only from a COPC copy
or level-of-detail tiles. SDMA's built-in "Verification, extraction and transformation" connector
makes the tiles with PotreeConverter, which neither of its Conda channels (`deadline-cloud` and
`conda-forge`) provides. The job then skips the step, reports success, and the viewer shows no
scan. The "Point cloud - COPC preview" connector fills the gap. It runs
[Untwine](https://github.com/hobuinc/untwine) from conda-forge on SDMA's Deadline Cloud queue.

It converts the classified copy of the scan, not the upload. The scan connector attaches
`<name>.classified.laz`: every point of the scan, with its colour and intensity, its LAS class and
the number of the item it belongs to. The COPC connector converts that copy and attaches it next to
the scan as its preview. The viewer then streams the scan in its own colours, and can colour it by
class or by item (see [Findings in the viewer](#findings-in-the-viewer)). One preview per scan keeps
the choice of copy unambiguous, so a scan can be viewed once the scan connector has finished, not
before. The scan connector writes the copy on the geometry path only; a photo-first E57 scan has
none, and SDMA streams E57 itself.

```
SDMA asset: upload area-7.laz
  └─ connector "3D scan matching"  ...  derived file area-7.classified.laz
       └─ connector "Point cloud - COPC preview" (on that derived file)
            deadlineJob  sdma/copc/template.yaml on the SDMA queue:
                         untwine area-7.classified.laz -> area-7.classified.copc.laz
                 on success: derived file area-7.classified.copc.laz, next to it: the scan's preview
                 no COPC file written: the job, and so the invocation, fails
```

1. Add SDMA's Deadline Cloud farm and queue to `cdk/config.json`, and redeploy the connector stack.
   They are the `spatial-data-management-main-queue` of the farm SDMA deployed. The connector role
   may then submit jobs to that queue.

   ```json
   "sdma": { "deadlineFarmId": "farm-<id>", "deadlineQueueId": "queue-<id>" }
   ```

   ```bash
   aws deadline list-farms --query 'farms[].[farmId,displayName]' --output text
   aws deadline list-queues --farm-id <farm id> --query 'queues[].[queueId,displayName]' --output text
   ```

2. Upload `cdk/sdma/copc/template.yaml` as `template.yaml` to an SDMA asset, for example an asset
   named "COPC job" in a project only administrators can edit. Anyone who can change that asset can
   change what the job runs.
3. Render the connector with that project and asset, and add it as a deriver of the **AWS Deadline
   Cloud** type:

   ```bash
   AWS_REGION=<sdma region> node sdma/render-connector.mjs PNIDDigitization copc \
     CopcTemplateProjectId=project-<id> CopcTemplateAssetId=asset-<id> > pnid-copc-connector.json
   ```

4. Add it to the permitted connectors of the asset template for your scans. To convert a scan that is
   already in an asset, run the connector on demand on it.

Because it converts the classified copy, the connector needs the scan connector on the same asset
template.

A classified LAZ you upload yourself, such as one from another segmentation, converts too, if its name
ends in `.classified.laz`. Its COPC copy becomes its own preview, so open the uploaded file to view it.
The scan connector skips such files, since they are already classified.

The trigger's optional `epsg` parameter gives the COPC copy a coordinate system when the scan
declares none. A scan's own system is kept. It defaults to `scan.epsg`, filled in when you render the
connector, so re-render it after changing `scan.epsg`. The viewer needs one to draw
[findings](#findings-in-the-viewer).

### Findings in the viewer

The point cloud viewer shows the segmentation in two ways at once, on the scan's COPC preview:

- **The points.** Colour by **classification** to see each point's class, or by **point source** to
  see one colour per item. The classes are user-defined LAS codes, so the viewer lists them by number:

  | Code | Class |
  |---|---|
  | 1 | Unclassified: no item |
  | 64 | Pipe |
  | 65 | Valve |
  | 66 | Instrument |
  | 67 | Equipment |
  | 68 | Fitting or tee |
  | 69 | Open line end |

  Each point takes the class of the working point in its voxel (`scan.voxel`), the one segmentation
  labelled. The item number is the item's position in `scene.graph.json`.
- **The findings**, drawn over the points. The scan connector attaches `findings.geojson` to each
  scan, and the viewer shows it as a **Scan components** panel. It has a layer each for equipment,
  valves, instruments, fittings and pipes. Items are drawn as boxes, and pipes as lines along their
  axes. Choose an item to see its id, tag and type.

With the scan and its P&ID in one asset, the pair connector adds a **Scan vs P&ID** panel. It shows
the items matched to the P&ID, the scan items that are not on it, and the pipes on the P&ID. Choose a
matched item to see the P&ID item it matched. The pair connector writes this file only when the scene
graph started the match, because the viewer reads findings from the files derived from the point
cloud. If the P&ID finished last, run the pair connector on demand on the scan's
`scene.graph.json`.

The viewer draws findings on the scan's COPC preview, and only in an EPSG coordinate system that
both files declare. A LAS or LAZ file that declares one needs nothing more. Otherwise, give the code
to both connectors, as the `epsg` parameter or `scan.epsg`:

| Connector | What `epsg` does |
|---|---|
| Point cloud - COPC preview | Gives the COPC copy that coordinate system. |
| 3D scan matching | Puts the findings, and the scene graph, in it. |

A site that uses local coordinates has no EPSG code of its own. Any projected system in metres then
works for viewing, such as the UTM zone of the site. The viewer also uses the code to place the scan
on its map. Without a code, the panel says the point cloud declares no EPSG coordinate system.

## Cleanup

Remove the connectors (drawing, scan, pair and its alert, COPC preview) from the asset templates and delete them in SDMA first. Then, with
`sdma.enabled` still `true`:

```bash
cdk destroy PNIDDigitization-Sdma
```

The connector stack uses exports of the application stack, so destroy it before you turn
`sdma.enabled` off and redeploy, or before you destroy `PNIDDigitization` (see the
[README](../README.md#cleanup)).
