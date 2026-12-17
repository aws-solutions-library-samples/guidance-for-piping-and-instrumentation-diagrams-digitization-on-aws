"""Run job.py as a SageMaker training job, with boto3 only (no SageMaker SDK).

  pidtwin scan train role                                   create the scoped execution role, or update it
  pidtwin scan train launch DATASET_DIR [--smoke] [--instance ml.g5.xlarge] [--max-hours 6]
      [--pretrain-job JOB] [--hp '{"class-weights": "1,1.2,..."}']
  pidtwin scan train status|logs JOB
  pidtwin scan train fetch JOB -o DIR                       model.pth, model.json, logs, test predictions

The role is scoped to one S3 prefix, the training-job log group and the public PyTorch training image;
an account's default SageMaker role often carries far more than training code needs. Data and weights
stay in the account's SageMaker bucket (sagemaker-<region>-<account>), under PREFIX. DATASET_DIR is
weak.py's output (its scenes/ is uploaded). Pointcept (MIT) is fetched from GitHub at
serve.POINTCEPT_COMMIT and shipped in the source tarball; job.py builds its native ops in the job.
--smoke runs a few epochs of each stage to prove the environment before paying for a full run.
"""
import argparse
import io
import json
import tarfile
import time
from pathlib import Path

PREFIX = "pidtwin-pointseg"
ROLE = "pidtwin-pointseg-training"
IMAGE = "763104351884.dkr.ecr.{region}.amazonaws.com/pytorch:2.15.0-cu134-amzn2023-sagemaker-20261208"
SMOKE = {"pretrain-epochs": 2, "finetune-epochs": 2}


def _session():
    import boto3
    return boto3.session.Session()


def _account(session):
    return session.client("sts").get_caller_identity()["Account"]


def bucket(session):
    return f"sagemaker-{session.region_name}-{_account(session)}"


def ensure_bucket(session):
    """The account's SageMaker bucket, created (private) if missing, as the SageMaker SDK would."""
    s3, b = session.client("s3"), bucket(session)
    try:
        s3.head_bucket(Bucket=b)
        return b
    except s3.exceptions.ClientError as e:
        if e.response["Error"]["Code"] not in ("404", "NoSuchBucket"):
            raise
    region = session.region_name
    s3.create_bucket(Bucket=b, **({} if region == "us-east-1" else {"CreateBucketConfiguration": {"LocationConstraint": region}}))
    s3.put_public_access_block(Bucket=b, PublicAccessBlockConfiguration={
        "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
    return b


def create_role(session=None):
    session = session or _session()
    iam, b, region, account = session.client("iam"), bucket(session), session.region_name, _account(session)
    trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": "sagemaker.amazonaws.com"},
                                                       "Action": "sts:AssumeRole"}]}
    policy = {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"], "Resource": f"arn:aws:s3:::{b}/{PREFIX}/*"},
        {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": f"arn:aws:s3:::{b}",
         "Condition": {"StringLike": {"s3:prefix": [f"{PREFIX}/*"]}}},
        {"Effect": "Allow", "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents", "logs:DescribeLogStreams"],
         "Resource": f"arn:aws:logs:{region}:{account}:log-group:/aws/sagemaker/TrainingJobs*"},
        {"Effect": "Allow", "Action": "ecr:GetAuthorizationToken", "Resource": "*"},
        {"Effect": "Allow", "Action": ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer", "ecr:BatchCheckLayerAvailability"],
         "Resource": f"arn:aws:ecr:{region}:763104351884:repository/pytorch"},
        {"Effect": "Allow", "Action": "cloudwatch:PutMetricData", "Resource": "*",
         "Condition": {"StringEquals": {"cloudwatch:namespace": "/aws/sagemaker/TrainingJobs"}}}]}
    try:
        role = iam.create_role(RoleName=ROLE, AssumeRolePolicyDocument=json.dumps(trust),
                               Description="pidtwin point segmentation: SageMaker training, one S3 prefix",
                               Tags=[{"Key": "project", "Value": "pidtwin-pointseg"}])["Role"]
    except iam.exceptions.EntityAlreadyExistsException:     # an earlier version's role: its policy is updated
        role = iam.get_role(RoleName=ROLE)["Role"]
    iam.put_role_policy(RoleName=ROLE, PolicyName=ROLE, PolicyDocument=json.dumps(policy))
    return role["Arn"]


def _tar_source(pointcept_archive=None):
    """job.py, the torch_scatter and torch_cluster stand-ins under compat/, and the whole Pointcept
    checkout (its libs/ too, which the job builds) under Pointcept/."""
    from ..serve import pointcept_archive as download
    raw = Path(pointcept_archive).read_bytes() if pointcept_archive else download()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as out, tarfile.open(fileobj=io.BytesIO(raw)) as src:
        out.add(Path(__file__).with_name("job.py"), arcname="job.py")
        for f in sorted((Path(__file__).parents[1] / "serve" / "compat").glob("*.py")):
            out.add(f, arcname=f"compat/{f.name}")
        for m in src.getmembers():
            parts = m.name.split("/", 1)
            if len(parts) < 2 or not (m.isfile() or m.isdir()) or ".." in Path(parts[1]).parts:
                continue
            m.name = f"Pointcept/{parts[1]}"
            out.addfile(m, src.extractfile(m) if m.isfile() else None)
    return buf.getvalue()


def status(job, session=None):
    session = session or _session()
    d = session.client("sagemaker").describe_training_job(TrainingJobName=job)
    return {k: d.get(k) for k in ("TrainingJobStatus", "SecondaryStatus", "FailureReason", "TrainingTimeInSeconds",
                                  "BillableTimeInSeconds")} | {"model": (d.get("ModelArtifacts") or {}).get("S3ModelArtifacts")}


def launch(dataset_dir, smoke=False, instance="ml.g5.xlarge", max_hours=6, hyper=None, pretrain_job=None,
           pointcept_archive=None, session=None):
    """pretrain_job: an earlier job whose pretrained backbone seeds fine-tuning; pretraining is skipped."""
    from ..serve import POINTCEPT_COMMIT
    session = session or _session()
    s3, sm, region = session.client("s3"), session.client("sagemaker"), session.region_name
    b, run = ensure_bucket(session), time.strftime("%Y%m%d-%H%M%S")
    base = f"{PREFIX}/{run}"
    scenes = Path(dataset_dir) / "scenes"
    for f in sorted(scenes.rglob("*")):
        if f.is_file():
            s3.upload_file(str(f), b, f"{base}/train/scenes/{f.relative_to(scenes)}")
    s3.put_object(Bucket=b, Key=f"{base}/source/sourcedir.tar.gz", Body=_tar_source(pointcept_archive))
    hp = {**(SMOKE if smoke else {}), **(hyper or {})}
    channels = [{"ChannelName": "train", "DataSource": {"S3DataSource": {
        "S3DataType": "S3Prefix", "S3Uri": f"s3://{b}/{base}/train/", "S3DataDistributionType": "FullyReplicated"}}}]
    if pretrain_job:
        hp["skip-pretrain"] = 1
        channels.append({"ChannelName": "pretrain", "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix", "S3Uri": status(pretrain_job, session)["model"], "S3DataDistributionType": "FullyReplicated"}}})
    job = f"pidtwin-pointseg-{run}" + ("-smoke" if smoke else "")
    role = session.client("iam").get_role(RoleName=ROLE)["Role"]["Arn"]
    sm.create_training_job(
        TrainingJobName=job, RoleArn=role,
        AlgorithmSpecification={"TrainingImage": IMAGE.format(region=region), "TrainingInputMode": "File"},
        HyperParameters={**{k: json.dumps(v) for k, v in hp.items()},
                         "sagemaker_program": json.dumps("job.py"),
                         "sagemaker_submit_directory": json.dumps(f"s3://{b}/{base}/source/sourcedir.tar.gz"),
                         "sagemaker_region": json.dumps(region)},
        InputDataConfig=channels,
        OutputDataConfig={"S3OutputPath": f"s3://{b}/{base}/output/"},
        ResourceConfig={"InstanceType": instance, "InstanceCount": 1, "VolumeSizeInGB": 50},
        StoppingCondition={"MaxRuntimeInSeconds": int(max_hours * 3600)},
        Tags=[{"Key": "project", "Value": "pidtwin-pointseg"}, {"Key": "pointcept-commit", "Value": POINTCEPT_COMMIT}])
    return job, f"s3://{b}/{base}/"


def fetch(job, out, session=None):
    session = session or _session()
    st = status(job, session)
    if not st["model"] or st["TrainingJobStatus"] != "Completed":
        raise SystemExit(f"{job}: {st}")
    _, _, b, key = st["model"].split("/", 3)
    buf = io.BytesIO()
    session.client("s3").download_fileobj(b, key, buf)
    buf.seek(0)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=buf, mode="r:gz") as tar:
        for m in tar.getmembers():                      # own job's output; still refuse paths outside out
            if m.isfile() and not m.name.startswith(("/", "..")) and ".." not in Path(m.name).parts:
                target = out / m.name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(m).read())
    return out


def logs(job, tail=60, session=None):
    cw = (session or _session()).client("logs")
    streams = cw.describe_log_streams(logGroupName="/aws/sagemaker/TrainingJobs", logStreamNamePrefix=job)["logStreams"]
    out = []
    for s in streams:
        ev = cw.get_log_events(logGroupName="/aws/sagemaker/TrainingJobs", logStreamName=s["logStreamName"],
                               limit=tail, startFromHead=False)["events"]
        out += [e["message"] for e in ev]
    return out[-tail:]


def add_commands(sub):
    """pidtwin scan train role|launch|status|logs|fetch (weak.py adds weak)."""
    sub.add_parser("role", help="create the scoped SageMaker training role").set_defaults(train_fn=lambda a: print(create_role()))
    p = sub.add_parser("launch", help="weak labels -> a SageMaker training job (pretrain, fine-tune, test)")
    p.add_argument("dataset"); p.add_argument("--smoke", action="store_true"); p.add_argument("--instance", default="ml.g5.xlarge")
    p.add_argument("--max-hours", type=float, default=6); p.add_argument("--hp", default="{}", help="JSON hyperparameters")
    p.add_argument("--pretrain-job", help="reuse this job's pretrained backbone and skip pretraining")
    p.add_argument("--pointcept-archive", help="a local copy of Pointcept's GitHub tarball at POINTCEPT_COMMIT")

    def _launch(a):
        job, where = launch(a.dataset, a.smoke, a.instance, a.max_hours, json.loads(a.hp), a.pretrain_job, a.pointcept_archive)
        print(f"started {job}; data and output under {where}")
    p.set_defaults(train_fn=_launch)
    p = sub.add_parser("status"); p.add_argument("job")
    p.set_defaults(train_fn=lambda a: print(json.dumps(status(a.job), indent=1, default=str)))
    p = sub.add_parser("logs"); p.add_argument("job"); p.add_argument("--tail", type=int, default=60)
    p.set_defaults(train_fn=lambda a: print("\n".join(logs(a.job, a.tail))))
    p = sub.add_parser("fetch", help="a finished job's model.pth, model.json, logs and test predictions")
    p.add_argument("job"); p.add_argument("-o", "--output", required=True)
    p.set_defaults(train_fn=lambda a: print(f"wrote {fetch(a.job, a.output)}"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_commands(ap.add_subparsers(dest="cmd", required=True))
    a = ap.parse_args(argv)
    a.train_fn(a)


if __name__ == "__main__":
    main()
