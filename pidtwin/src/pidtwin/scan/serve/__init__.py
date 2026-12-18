"""Serve a point segmentation model on a SageMaker asynchronous inference endpoint (docs/SCAN_MODEL.md),
for scan.model. The Guidance ships no weights: bring a checkpoint from pidtwin.scan.train, or any
Point Transformer V3 checkpoint with its Pointcept model config. A model that is not PTv3 needs its own
handler; it only has to keep the request/response contract in pidtwin.scan.model.

  pidtwin scan model package CHECKPOINT --config model.json -o model.tar.gz
  pidtwin scan model deploy model.tar.gz --name NAME [--stack PNIDDigitization] [--instance ml.g5.xlarge,ml.g6.xlarge]
  pidtwin scan model delete NAME

package bundles the checkpoint, its model.json, the Ray Serve application (config.yaml, serve_app.py,
inference.py), requirements.txt, the compat/ stand-ins for torch_scatter and torch_cluster, and
Pointcept's Python sources (MIT) at POINTCEPT_COMMIT, fetched from GitHub. The endpoint runs the AWS
Deep Learning Containers Ray Serve image for SageMaker (IMAGE: PyTorch 2.15, CUDA 13.0). deploy uploads it to the
stack's model-io/ prefix and creates the model, an async endpoint config that writes its responses back
there, the endpoint, and scaling to zero instances when idle; the stack (scan.model.endpointName set)
provides the endpoint's role. Then set scan.model.endpointName to NAME, if not already, and deploy.
"""
import io
import json
import re
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
POINTCEPT_COMMIT = "77f87abe69bf098ebccf3e9b08400963954af6ac"
POINTCEPT_URL = "https://github.com/Pointcept/Pointcept/archive/{commit}.tar.gz"
IMAGE = "763104351884.dkr.ecr.{region}.amazonaws.com/ray:serve-ml-sagemaker-cuda-v2.0.1"
# the image's CUDA 13 needs a newer NVIDIA driver than the default SageMaker host AMI's
INFERENCE_AMI = "al2-ami-sagemaker-inference-gpu-3-1"
# GPU instances in the order deploy tries them (A10G, then L4): either is often short of capacity
INSTANCES = "ml.g5.xlarge,ml.g6.xlarge"
# the models package imports every backbone, and their optional extensions; PTv3 needs these only
MODELS_INIT = """from .builder import build_model
from .default import DefaultSegmentorV2
from .modules import PointModule, PointModel
from .point_transformer_v3.point_transformer_v3m2_sonata import *
"""
PTV3_INIT = "from .point_transformer_v3m2_sonata import *\n"
# models.modules needs HookBase only; the evaluator hooks import pointops, a compiled extension
HOOKS_INIT = "from .builder import HOOKS, build_hooks\nfrom .default import HookBase\n"
# default.py imports peft (and so transformers) for LoRA fine-tuning only; serving never uses it, so the
# endpoint imports them only if a config asks for LoRA, and installs neither
PEFT_IMPORT = "from peft import LoraConfig, get_peft_model\n"
LAZY_PEFT = """def LoraConfig(*args, **kwargs):  # pidtwin.scan.serve: peft only when a config asks for LoRA
    from peft import LoraConfig
    return LoraConfig(*args, **kwargs)


def get_peft_model(*args, **kwargs):
    from peft import get_peft_model
    return get_peft_model(*args, **kwargs)
"""
REQUIRED = ("model", "classes", "grid")


def _add_bytes(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def pointcept_archive(commit=POINTCEPT_COMMIT):
    """The GitHub tarball of Pointcept at commit, over HTTPS only: the opener has no handler for
    file:, ftp: or plain http:, so neither the URL nor a redirect can reach anything else."""
    opener = urllib.request.OpenerDirector()
    for h in (urllib.request.HTTPSHandler(), urllib.request.HTTPRedirectHandler(),
              urllib.request.HTTPDefaultErrorHandler(), urllib.request.HTTPErrorProcessor()):
        opener.add_handler(h)
    with opener.open(POINTCEPT_URL.format(commit=commit), timeout=120) as r:
        return r.read()


def pointcept_sources(commit=POINTCEPT_COMMIT, archive=None):
    """{path: bytes} of Pointcept's pointcept/ Python package and its licence, at commit. archive: a
    local copy of the GitHub tarball (for offline use); otherwise it is downloaded."""
    raw = Path(archive).read_bytes() if archive else pointcept_archive(commit)
    out = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        for m in tar.getmembers():
            parts = m.name.split("/", 1)
            if len(parts) < 2 or not m.isfile():
                continue
            rel = parts[1]
            if (rel.startswith("pointcept/") and rel.endswith(".py")) or rel == "LICENSE":
                out[rel] = tar.extractfile(m).read()
    if "pointcept/models/builder.py" not in out:
        raise ValueError(f"no Pointcept sources at {commit}")
    out["pointcept/models/__init__.py"] = MODELS_INIT.encode()
    out["pointcept/models/point_transformer_v3/__init__.py"] = PTV3_INIT.encode()
    out["pointcept/engines/hooks/__init__.py"] = HOOKS_INIT.encode()
    default = out["pointcept/models/default.py"].decode()
    if PEFT_IMPORT not in default:
        raise ValueError(f"Pointcept {commit}: models/default.py no longer imports peft as expected")
    out["pointcept/models/default.py"] = default.replace(PEFT_IMPORT, LAZY_PEFT, 1).encode()
    return out


def package(checkpoint, config, output, pointcept_archive=None):
    """model.tar.gz for the endpoint: model.pth, model.json and code/."""
    cfg = json.loads(Path(config).read_text())
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"{config} needs {', '.join(missing)} (see pidtwin.scan.serve.inference)")
    if cfg["model"].get("num_classes") not in (None, len(cfg["classes"])):
        raise ValueError(f"the model has {cfg['model']['num_classes']} classes; classes lists {len(cfg['classes'])}")
    with tarfile.open(output, "w:gz") as tar:
        tar.add(checkpoint, arcname="model.pth")
        _add_bytes(tar, "model.json", json.dumps(cfg, indent=1).encode())
        tar.add(HERE / "config.yaml", arcname="config.yaml")
        for f in ("serve_app.py", "inference.py", "requirements.txt"):
            tar.add(HERE / f, arcname=f"code/{f}")
        for f in sorted((HERE / "compat").glob("*.py")):              # importable as torch_scatter, torch_cluster
            tar.add(f, arcname=f"code/{f.name}")
        for rel, data in pointcept_sources(archive=pointcept_archive).items():
            _add_bytes(tar, f"code/Pointcept/{rel}", data)
    return output


def _outputs(cfn, stack):
    out = {o["OutputKey"]: o["OutputValue"] for o in cfn.describe_stacks(StackName=stack)["Stacks"][0].get("Outputs", [])}
    for k in ("ScanModelRoleArn", "ScanModelIoUri"):
        if k not in out:
            raise ValueError(f"stack {stack} has no output {k}: set scan.model.endpointName in cdk/config.json and deploy")
    return out


def _variant(model, instances):
    """The endpoint config's variant: one instance type, or instance pools tried in the order given
    (InstancePools), each for up to 15 minutes, when capacity for one type is short."""
    v = {"VariantName": "AllTraffic", "ModelName": model, "InitialInstanceCount": 1,
         "InferenceAmiVersion": INFERENCE_AMI,
         # installing requirements.txt at start-up takes a few minutes
         "ContainerStartupHealthCheckTimeoutInSeconds": 1800, "ModelDataDownloadTimeoutInSeconds": 1800}
    if len(instances) == 1:
        return {**v, "InstanceType": instances[0]}
    return {**v, "InstancePools": [{"InstanceType": t, "Priority": i + 1} for i, t in enumerate(instances[:5])],
            "VariantInstanceProvisionTimeoutInSeconds": 900}


def deploy(archive, name, stack="PNIDDigitization", instance=INSTANCES, max_instances=1, tags=None, session=None):
    """The model, an async endpoint config and the endpoint, scaling to zero when idle. Returns the
    endpoint name. A new archive under an existing name updates the endpoint in place. instance: one
    instance type, or several, comma-separated, in the order to try them. tags: {key: value} for the
    model, the endpoint config and the endpoint (an existing endpoint gets them too)."""
    tag_list = [{"Key": k, "Value": v} for k, v in (tags or {}).items()]
    import time
    import boto3
    session = session or boto3.session.Session()
    region = session.region_name
    out = _outputs(session.client("cloudformation"), stack)
    io_uri = out["ScanModelIoUri"].rstrip("/") + "/"
    bucket, prefix = io_uri.removeprefix("s3://").split("/", 1)
    stamp = time.strftime("%Y%m%d%H%M%S")
    key = f"{prefix}models/{name}/{stamp}/model.tar.gz"
    session.client("s3").upload_file(str(archive), bucket, key)
    sm = session.client("sagemaker")
    model = f"{name}-{stamp}"
    sm.create_model(ModelName=model, ExecutionRoleArn=out["ScanModelRoleArn"], Tags=tag_list, PrimaryContainer={
        "Image": IMAGE.format(region=region), "ModelDataUrl": f"s3://{bucket}/{key}",
        # a large scan takes minutes: the adapter's wait for Ray Serve, 300 s by default, matches the
        # async invocation timeout (scan.model.timeoutMinutes, at most 60)
        "Environment": {"RAYSERVE_BACKEND_TIMEOUT": "3600"}})
    instances = [t.strip() for t in instance.split(",") if t.strip()]
    async_cfg = {"OutputConfig": {"S3OutputPath": f"{io_uri}out/", "S3FailurePath": f"{io_uri}failed/"},
                 "ClientConfig": {"MaxConcurrentInvocationsPerInstance": 1}}
    try:
        sm.create_endpoint_config(EndpointConfigName=model, ProductionVariants=[_variant(model, instances)],
                                  AsyncInferenceConfig=async_cfg, Tags=tag_list)
    except sm.exceptions.ClientError as e:
        if len(instances) == 1 or "InstancePools" not in str(e):
            raise
        # instance pools are not available here: the first type alone
        sm.create_endpoint_config(EndpointConfigName=model, ProductionVariants=[_variant(model, instances[:1])],
                                  AsyncInferenceConfig=async_cfg, Tags=tag_list)
    try:
        arn = sm.describe_endpoint(EndpointName=name)["EndpointArn"]
        sm.update_endpoint(EndpointName=name, EndpointConfigName=model)
        if tag_list:
            sm.add_tags(ResourceArn=arn, Tags=tag_list)
    except sm.exceptions.ClientError:
        sm.create_endpoint(EndpointName=name, EndpointConfigName=model, Tags=tag_list)
    sm.get_waiter("endpoint_in_service").wait(EndpointName=name, WaiterConfig={"Delay": 30, "MaxAttempts": 80})
    scale_to_zero(session, name, max_instances)
    return name


def scale_to_zero(session, name, max_instances=1):
    """Zero instances when there is no request waiting, one when there is (the async endpoint pattern:
    target tracking on the backlog, and a step policy that wakes it from zero)."""
    aas, cw = session.client("application-autoscaling"), session.client("cloudwatch")
    resource = f"endpoint/{name}/variant/AllTraffic"
    dim = "sagemaker:variant:DesiredInstanceCount"
    aas.register_scalable_target(ServiceNamespace="sagemaker", ResourceId=resource, ScalableDimension=dim,
                                 MinCapacity=0, MaxCapacity=max_instances)
    aas.put_scaling_policy(PolicyName=f"{name}-backlog", ServiceNamespace="sagemaker", ResourceId=resource,
                           ScalableDimension=dim, PolicyType="TargetTrackingScaling",
                           TargetTrackingScalingPolicyConfiguration={
                               "TargetValue": 1.0, "ScaleInCooldown": 600, "ScaleOutCooldown": 60,
                               "CustomizedMetricSpecification": {
                                   "MetricName": "ApproximateBacklogSizePerInstance", "Namespace": "AWS/SageMaker",
                                   "Dimensions": [{"Name": "EndpointName", "Value": name}], "Statistic": "Average"}})
    wake = aas.put_scaling_policy(PolicyName=f"{name}-wake", ServiceNamespace="sagemaker", ResourceId=resource,
                                  ScalableDimension=dim, PolicyType="StepScaling",
                                  StepScalingPolicyConfiguration={
                                      "AdjustmentType": "ChangeInCapacity", "MetricAggregationType": "Average",
                                      "Cooldown": 300, "StepAdjustments": [{"MetricIntervalLowerBound": 0, "ScalingAdjustment": 1}]})
    cw.put_metric_alarm(AlarmName=f"{name}-has-backlog", MetricName="HasBacklogWithoutCapacity",
                        Namespace="AWS/SageMaker", Dimensions=[{"Name": "EndpointName", "Value": name}],
                        Statistic="Average", Period=60, EvaluationPeriods=1, Threshold=1,
                        ComparisonOperator="GreaterThanOrEqualToThreshold", TreatMissingData="missing",
                        AlarmActions=[wake["PolicyARN"]])


def delete(name, session=None):
    """The endpoint, its scaling, alarm, endpoint configs and models (the archives in S3 stay)."""
    import boto3
    session = session or boto3.session.Session()
    sm, aas = session.client("sagemaker"), session.client("application-autoscaling")
    resource = f"endpoint/{name}/variant/AllTraffic"
    try:
        aas.deregister_scalable_target(ServiceNamespace="sagemaker", ResourceId=resource,
                                       ScalableDimension="sagemaker:variant:DesiredInstanceCount")
    except aas.exceptions.ObjectNotFoundException:
        pass
    session.client("cloudwatch").delete_alarms(AlarmNames=[f"{name}-has-backlog"])
    try:
        sm.delete_endpoint(EndpointName=name)
    except sm.exceptions.ClientError:
        pass
    ours = re.compile(rf"^{re.escape(name)}-\d{{14}}$")   # deploy's names: NAME-<timestamp>, not another NAME-x's
    for page in sm.get_paginator("list_endpoint_configs").paginate(NameContains=f"{name}-"):
        for c in page["EndpointConfigs"]:
            if ours.match(c["EndpointConfigName"]):
                sm.delete_endpoint_config(EndpointConfigName=c["EndpointConfigName"])
    for page in sm.get_paginator("list_models").paginate(NameContains=f"{name}-"):
        for m in page["Models"]:
            if ours.match(m["ModelName"]):
                sm.delete_model(ModelName=m["ModelName"])
