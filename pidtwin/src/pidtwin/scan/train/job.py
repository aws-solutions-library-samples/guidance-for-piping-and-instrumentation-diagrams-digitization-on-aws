"""SageMaker training entry point (sm.py launches it): Sonata self-supervised pretraining on your own
scans, then Point Transformer V3 semantic segmentation fine-tuned on the weak labels (weak.py), then
predictions for the held-out test scenes. No public weights: every public pretrained 3D segmentation
checkpoint we know of traces back to datasets licensed for non-commercial research only, so the
backbone learns from your scans alone.

Runs inside the public PyTorch 2.15 / CUDA 13.4 training image (IMAGE in sm.py). Pointcept (MIT) is
shipped in the source tarball at a pinned commit; its native ops (pointops) are built here.
torch_scatter and torch_cluster have no build for this PyTorch, so the tarball carries plain-PyTorch
stand-ins for the parts Pointcept uses (pidtwin/scan/serve/compat), and peft is imported only for LoRA,
which this recipe does not use. Only the
modules and datasets PTv3 and Sonata need are imported, so the optional backbones' extensions and
the other datasets' readers (open3d, nuscenes, ...) are not needed. This file runs without pidtwin.

Channel "train" holds scenes/{train,val,test}/<scene>/{coord,color,normal,segment}.npy (weak.py).
Output (model.tar.gz): model.pth and model.json (for pidtwin scan model package), pretrain.pth,
pred/<scene>.npy, logs, metrics.json.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
POINTCEPT = HERE / "Pointcept"
COMPAT = HERE / "compat"         # torch_scatter and torch_cluster stand-ins (sm.py ships them)
DATA = Path(os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train")) / "scenes"
OUT = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
# optional channel "pretrain": an earlier job's model.tar.gz, whose pretrain.pth seeds fine-tuning
PRETRAINED = Path(os.environ.get("SM_CHANNEL_PRETRAIN", "/opt/ml/input/data/pretrain"))
EXP = Path("/opt/ml/exp")
CLASSES = ["ground", "structure", "pipe", "valve", "instrument", "pump", "vessel"]   # train.CLASSES

# resolved against the image's own packages, with its numpy pinned too so no pin can replace it;
# torch, scipy, einops and packaging come with the image, pinned by its tag. spconv has no CUDA 13
# build: the CUDA 12.6 wheel carries its own kernels, which the newer driver runs.
PIP = ["spconv-cu126==2.3.8", "cumm-cu126==0.7.11", "timm==1.0.32", "addict==2.4.0", "tensorboardx==2.6.5",
       "yapf==0.43.0", "termcolor==3.4.0", "plyfile==1.1.5", "wandb==0.31.3", "ftfy==6.3.1",
       "regex==2026.12.10", "numpy==2.5.5"]
# as pidtwin.scan.serve: Pointcept's models/default.py imports peft (and transformers) for LoRA only
PEFT_IMPORT = "from peft import LoraConfig, get_peft_model\n"
LAZY_PEFT = """def LoraConfig(*args, **kwargs):  # pidtwin.scan.train: peft only when a config asks for LoRA
    from peft import LoraConfig
    return LoraConfig(*args, **kwargs)


def get_peft_model(*args, **kwargs):
    from peft import get_peft_model
    return get_peft_model(*args, **kwargs)
"""

MODELS_INIT = '''from .builder import build_model
from .default import DefaultSegmentor, DefaultSegmentorV2
from .modules import PointModule, PointModel
from .point_transformer_v3 import *
from .sonata import *
'''
DATASETS_INIT = '''from .defaults import DefaultDataset, ConcatDataset
from .builder import build_dataset
from .utils import point_collate_fn, collate_fn
from .dataloader import MultiDatasetDataloader
'''

PATCH = 256                     # attention patch; without flash attention memory grows with it
# A smaller PTv3 than Sonata's base (~108M parameters): one site is far less data than Sonata's 140k scenes.
# 34M parameters; fits an A10G (ml.g5) or L4 (ml.g6) at batch 4 of 80k points.
BACKBONE = dict(
    type="PT-v3m2", in_channels=9, order=("z", "z-trans", "hilbert", "hilbert-trans"), stride=(2, 2, 2, 2),
    enc_depths=(2, 2, 2, 6, 2), enc_channels=(32, 64, 128, 256, 384), enc_num_head=(2, 4, 8, 16, 24),
    enc_patch_size=(PATCH,) * 5, mlp_ratio=4, qkv_bias=True, qk_scale=None, attn_drop=0.0, proj_drop=0.0,
    shuffle_orders=True, pre_norm=True, enable_rpe=False, enable_flash=False, upcast_attention=False,
    upcast_softmax=False)
GRID = 0.03                     # the cloud is already voxelised at 3 cm (weak.py input); scan.model.voxel
AUG = [
    dict(type="CenterShift", apply_z=True),
    dict(type="RandomScale", scale=[0.9, 1.1]),
    dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.8),
    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.8),
    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.8),
    dict(type="RandomFlip", p=0.5),
    dict(type="RandomJitter", sigma=0.005, clip=0.02),
]
COLOUR_AUG = [dict(type="RandomColorJitter", brightness=0.4, contrast=0.4, saturation=0.2, hue=0.02, p=0.8),
              dict(type="ChromaticTranslation", p=0.95, ratio=0.05), dict(type="NormalizeColor")]


def pretrain_cfg(a):
    enc = BACKBONE["enc_channels"]
    transform = [
        dict(type="GridSample", grid_size=GRID, hash_type="fnv", mode="train"),
        dict(type="Copy", keys_dict={"coord": "origin_coord"}),
        dict(type="MultiViewGenerator", view_keys=("coord", "origin_coord", "color", "normal"),
             global_view_num=2, global_view_scale=(0.4, 1.0), local_view_num=4, local_view_scale=(0.1, 0.4),
             global_shared_transform=COLOUR_AUG, global_transform=AUG, local_transform=AUG + COLOUR_AUG,
             max_size=a.pretrain_max_points),
        dict(type="ToTensor"),
        dict(type="Update", keys_dict={"grid_size": GRID}),
        dict(type="Collect",
             keys=("global_origin_coord", "global_coord", "global_color", "global_offset", "local_origin_coord",
                   "local_coord", "local_color", "local_offset", "grid_size", "name"),
             offset_keys_dict=dict(), global_feat_keys=("global_coord", "global_color", "global_normal"),
             local_feat_keys=("local_coord", "local_color", "local_normal")),
    ]
    return dict(
        _base_=["../_base_/default_runtime.py"], batch_size=a.pretrain_batch, num_worker=a.workers, mix_prob=0,
        clip_grad=3.0, empty_cache=False, enable_amp=True, amp_dtype="bfloat16", evaluate=False,
        find_unused_parameters=False, enable_wandb=False, epoch=a.pretrain_epochs, eval_epoch=a.pretrain_epochs,
        model=dict(
            type="Sonata-v1m1",
            backbone=dict(BACKBONE, drop_path=0.2, traceable=True, enc_mode=True, mask_token=True),
            teacher_custom=dict(attn_drop=0.0, proj_drop=0.0, drop_path=0.0),
            head_in_channels=sum(enc[-3:]), head_hidden_channels=2048, head_embed_channels=256,
            head_num_prototypes=1024, num_global_view=2, num_local_view=4,
            mask_size_start=0.1, mask_size_base=0.4, mask_size_warmup_ratio=0.05,
            mask_ratio_start=0.3, mask_ratio_base=0.7, mask_ratio_warmup_ratio=0.05, mask_jitter=0.01,
            teacher_temp_start=0.04, teacher_temp_base=0.07, teacher_temp_warmup_ratio=0.05, student_temp=0.1,
            mask_loss_weight=2 / 8, roll_mask_loss_weight=2 / 8, unmask_loss_weight=4 / 8,
            momentum_base=0.994, momentum_final=1, match_max_k=8, match_max_r=0.32 * GRID / 0.02, up_cast_level=2),
        optimizer=dict(type="AdamW", lr=a.pretrain_lr, weight_decay=0.04),
        scheduler=dict(type="OneCycleLR", max_lr=a.pretrain_lr, pct_start=0.05, anneal_strategy="cos",
                       div_factor=10.0, final_div_factor=1000.0),
        data=dict(train=dict(type="DefaultDataset", split=["train", "val"], data_root=str(DATA),
                             transform=transform, test_mode=False, loop=1)),
        hooks=[dict(type="CheckpointLoader"), dict(type="ModelHook"),
               dict(type="WeightDecaySchedular", base_value=0.04, final_value=0.2),
               dict(type="IterationTimer", warmup_iter=2), dict(type="InformationWriter"),
               dict(type="CheckpointSaver", save_freq=None)],
    )


def model_config(class_weights=None):
    """The segmentation model, as Pointcept builds it; model.json carries it to the endpoint."""
    return dict(
        type="DefaultSegmentorV2", num_classes=len(CLASSES), backbone_out_channels=64,
        backbone=dict(BACKBONE, dec_depths=(1, 1, 1, 1), dec_channels=(64, 64, 128, 256),
                      dec_num_head=(4, 4, 8, 16), dec_patch_size=(PATCH,) * 4, drop_path=0.2, traceable=False,
                      mask_token=False, enc_mode=False, freeze_encoder=False),
        criteria=[dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1,
                       **({"weight": class_weights} if class_weights else {})),
                  dict(type="LovaszLoss", mode="multiclass", loss_weight=1.0, ignore_index=-1)],
        freeze_backbone=False)


def serving_config():
    """model.json for pidtwin.scan.serve: the model, its classes and grid, and how the endpoint tiles a scan."""
    return {"model": model_config(), "classes": CLASSES, "grid": GRID, "tile": 12.0, "margin": 1.0, "rotations": 4,
            # weak.scenes stores canonical normals (pidtwin.scan.model.canonical_normals)
            "normals": "canonical"}


def semseg_cfg(a, weight):
    feat = ("coord", "color", "normal")
    train_tf = AUG[:1] + [dict(type="RandomDropout", dropout_ratio=0.2, dropout_application_ratio=1.0)] + AUG[1:] + [
        dict(type="ChromaticAutoContrast", p=0.2, blend_factor=None),
        dict(type="ChromaticTranslation", p=0.95, ratio=0.05), dict(type="ChromaticJitter", p=0.95, std=0.05),
        dict(type="GridSample", grid_size=GRID, hash_type="fnv", mode="train", return_grid_coord=True),
        dict(type="SphereCrop", point_max=a.max_points, mode="random"),
        dict(type="CenterShift", apply_z=False), dict(type="NormalizeColor"), dict(type="ToTensor"),
        dict(type="Collect", keys=("coord", "grid_coord", "segment"), feat_keys=feat)]
    val_tf = [dict(type="CenterShift", apply_z=True), dict(type="Copy", keys_dict={"segment": "origin_segment"}),
              dict(type="GridSample", grid_size=GRID, hash_type="fnv", mode="train", return_grid_coord=True,
                   return_inverse=True),
              dict(type="CenterShift", apply_z=False), dict(type="NormalizeColor"), dict(type="ToTensor"),
              dict(type="Collect", keys=("coord", "grid_coord", "segment", "origin_segment", "inverse"),
                   feat_keys=feat)]
    rot = lambda r: [dict(type="RandomRotateTargetAngle", angle=[r], axis="z", center=[0, 0, 0], p=1)]
    test = dict(
        type="DefaultDataset", split="test", data_root=str(DATA), test_mode=True,
        transform=[dict(type="CenterShift", apply_z=True), dict(type="NormalizeColor"),
                   dict(type="Copy", keys_dict={"segment": "origin_segment"}),
                   dict(type="GridSample", grid_size=GRID, hash_type="fnv", mode="train", return_inverse=True)],
        test_cfg=dict(
            voxelize=dict(type="GridSample", grid_size=GRID, hash_type="fnv", mode="test", return_grid_coord=True),
            crop=None,
            post_transform=[dict(type="CenterShift", apply_z=False), dict(type="ToTensor"),
                            dict(type="Collect", keys=("coord", "grid_coord", "index"), feat_keys=feat)],
            aug_transform=[rot(0), rot(1 / 2), rot(1), rot(3 / 2)]))
    return dict(
        _base_=["../_base_/default_runtime.py"], batch_size=a.batch, num_worker=a.workers, mix_prob=0.8,
        clip_grad=3.0, empty_cache=False, enable_amp=True, enable_wandb=False, weight=weight,
        epoch=a.finetune_epochs, eval_epoch=max(1, a.finetune_epochs // 20),
        model=model_config(a.class_weights),
        optimizer=dict(type="AdamW", lr=a.finetune_lr, weight_decay=0.02),
        scheduler=dict(type="OneCycleLR", max_lr=[a.finetune_lr, a.finetune_lr / 10], pct_start=0.05,
                       anneal_strategy="cos", div_factor=10.0, final_div_factor=1000.0),
        param_dicts=[dict(keyword="block", lr=a.finetune_lr / 10)] if weight else None,
        data=dict(num_classes=len(CLASSES), ignore_index=-1, names=CLASSES,
                  train=dict(type="DefaultDataset", split="train", data_root=str(DATA), transform=train_tf,
                             test_mode=False),
                  val=dict(type="DefaultDataset", split="val", data_root=str(DATA), transform=val_tf, test_mode=False),
                  test=test),
        hooks=[dict(type="CheckpointLoader", keywords="module.student.backbone", replacement="module.backbone"),
               dict(type="IterationTimer", warmup_iter=2), dict(type="InformationWriter"),
               dict(type="SemSegEvaluator"), dict(type="CheckpointSaver", save_freq=None),
               dict(type="PreciseEvaluator", test_last=False)],
    )


def _env(env):
    """env, with this interpreter's directory first on PATH, so "python" is the image's own Python."""
    env = dict(env or os.environ)
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), env.get("PATH", "")])
    return env


def pip_install(*args, cwd=None, env=None):
    print("+ pip install", " ".join(map(str, args)), flush=True)
    subprocess.run(["python", "-m", "pip", "install", "-q", *map(str, args)], check=True, cwd=cwd, env=_env(env))  # nosec B603 B607


def train(*args, env=None):
    """Pointcept's tools/train.py, from the Pointcept checkout."""
    print("+ tools/train.py", " ".join(map(str, args)), flush=True)
    subprocess.run(["python", "tools/train.py", *map(str, args)], check=True, cwd=POINTCEPT, env=_env(env))  # nosec B603 B607


def _nvidia_includes():
    import glob
    import site
    return sorted({d for root in site.getsitepackages()
                   for d in glob.glob(os.path.join(root, "nvidia", "**", "include"), recursive=True)})


def setup():
    pip_install(*PIP)
    env = dict(os.environ, TORCH_CUDA_ARCH_LIST="8.6;8.9", MAX_JOBS="4")  # A10G (ml.g5), L4 (ml.g6)
    # the image has the CUDA compiler and runtime headers; cuSPARSE's and the other libraries' come with
    # torch's nvidia-* wheels, under site-packages/nvidia/
    env["CPATH"] = os.pathsep.join(_nvidia_includes() + [env.get("CPATH", "")])
    pip_install("--no-build-isolation", "./libs/pointops", cwd=POINTCEPT, env=env)
    (POINTCEPT / "pointcept/models/__init__.py").write_text(MODELS_INIT)
    (POINTCEPT / "pointcept/datasets/__init__.py").write_text(DATASETS_INIT)
    default = POINTCEPT / "pointcept/models/default.py"
    default.write_text(default.read_text().replace(PEFT_IMPORT, LAZY_PEFT, 1))


def write_cfg(name, cfg):
    d = POINTCEPT / "configs/pidtwin"
    d.mkdir(parents=True, exist_ok=True)
    body = "\n".join(f"{k} = {v!r}" for k, v in cfg.items())
    (d / f"{name}.py").write_text(body + "\n")
    return d / f"{name}.py"


def run(name, cfg):
    save = EXP / name
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(POINTCEPT), str(COMPAT)]),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    train("--config-file", write_cfg(name, cfg), "--num-gpus", 1, "--options", f"save_path={save}", env=env)
    return save


def _pretrained():
    """pretrain.pth out of the earlier job's model.tar.gz in the pretrain channel."""
    import tarfile
    archive = next(PRETRAINED.glob("*.tar.gz"))
    with tarfile.open(archive) as tar:
        member = tar.getmember("pretrain.pth")
        target = EXP / "pretrained.pth"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(tar.extractfile(member).read())
    return target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain-epochs", type=int, default=800)
    ap.add_argument("--finetune-epochs", type=int, default=600)
    ap.add_argument("--pretrain-lr", type=float, default=0.002)
    ap.add_argument("--finetune-lr", type=float, default=0.002)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-points", type=int, default=80000)
    # pretraining feeds six views per sample (2 global, 4 local), so it needs smaller samples to fit
    ap.add_argument("--pretrain-batch", type=int, default=2)
    ap.add_argument("--pretrain-max-points", type=int, default=40000)
    ap.add_argument("--skip-pretrain", type=int, default=0)
    # comma-separated: SageMaker splits a JSON list hyperparameter into separate arguments
    ap.add_argument("--class-weights", type=lambda v: [float(x) for x in v.split(",")], default=None,
                    help="cross-entropy weight per class, e.g. 1,1.2,1.8,10,8.8,10,4.3")
    a, _ = ap.parse_known_args()
    setup()
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = {"args": vars(a)}
    weight = None
    if a.skip_pretrain and PRETRAINED.is_dir():
        weight = str(_pretrained())
    elif not a.skip_pretrain:
        pre = run("pretrain", pretrain_cfg(a))
        weight = str(pre / "model/model_last.pth")
        shutil.copy(weight, OUT / "pretrain.pth")
        shutil.copy(pre / "train.log", OUT / "pretrain.log")
    seg = run("semseg", semseg_cfg(a, weight))
    # the weights alone: the endpoint needs no optimizer, scheduler or scaler state (a third the size)
    import numpy as np
    import torch
    # plain values only, plus the numpy scalar Pointcept saves its best metric as (as the endpoint loads)
    torch.serialization.add_safe_globals(
        [np.dtype, np._core.multiarray.scalar] + [type(np.dtype(t)) for t in (np.float64, np.float32, np.int64, np.int32)])
    best = torch.load(seg / "model/model_best.pth", map_location="cpu", weights_only=True)
    torch.save({"state_dict": best["state_dict"]}, OUT / "model.pth")
    (OUT / "model.json").write_text(json.dumps(serving_config(), indent=1))
    shutil.copy(seg / "train.log", OUT / "semseg.log")
    (OUT / "pred").mkdir(exist_ok=True)
    for p in (seg / "result").glob("*_pred.npy"):
        shutil.copy(p, OUT / "pred" / p.name.replace("_pred", ""))
    metrics["classes"] = CLASSES
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
