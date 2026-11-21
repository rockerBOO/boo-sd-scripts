#!/usr/bin/env python3
"""Runpod Serverless handler for MOSS-Image LoRA training (boo-sd-scripts).

Two job shapes:

    {"input": {"health": true}}
        Liveness and shape check. Answers without loading any model, so a Hub build test (which only
        needs a 200) costs seconds instead of a 30GB download.

    {"input": {"config_toml": "<toml text>", "dataset_config_toml": "<toml text>",
               "output_name": "lora", "max_train_steps": 200}}
        Runs one training job in this worker.

The handler does not reimplement training. It writes the configs into a job directory and runs the
same src/boo_sd_scripts/moss_image/train_network.py that a pod run uses, so a worker result and a pod
result come from the same code, the same image and the same pinned sd-scripts.

Artifacts live on the worker's disk (/workspace/jobs/<id>). A Serverless worker is ephemeral, so a
job that should keep its LoRA needs either a network volume mounted at /workspace or an upload step
this handler does not have yet — the paths are returned so a caller can add one.
"""

import os
import subprocess
import threading
import time
import uuid

import runpod

REPO = "/opt/boo-sd-scripts"
TRAINER = f"{REPO}/src/boo_sd_scripts/moss_image/train_network.py"
PYTHON = f"{REPO}/.venv/bin/python"
ACCELERATE = f"{REPO}/.venv/bin/accelerate"
JOBS = "/workspace/jobs"

# One training run at a time: two would fight over the GPU's 48GB and both would die slowly.
_one_job_at_a_time = threading.Lock()


def _gpu():
    try:
        import torch

        if not torch.cuda.is_available():
            return {"available": False}
        props = torch.cuda.get_device_properties(0)
        return {
            "available": True,
            "name": torch.cuda.get_device_name(0),
            "vram_gb": round(props.total_memory / 2**30, 1),
        }
    except Exception as exc:  # a broken CUDA install must be visible, not fatal
        return {"available": False, "error": str(exc)}


def health():
    models = "/workspace/models"
    return {
        "status": "ok",
        "trainer": os.path.isfile(TRAINER),
        "models_present": sorted(os.listdir(models)) if os.path.isdir(models) else [],
        "gpu": _gpu(),
    }


def _lookup(spec, key, default):
    """Models live on the volume in the layout `hf download` produces; allow per-job overrides."""
    return spec.get(key) or default


def _train(spec):
    config_toml = spec.get("config_toml")
    dataset_toml = spec.get("dataset_config_toml")
    if not config_toml or not dataset_toml:
        return {"error": "config_toml and dataset_config_toml are both required (TOML as a string)"}

    job_dir = os.path.join(JOBS, f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}")
    out_dir = os.path.join(job_dir, "out")
    os.makedirs(out_dir, exist_ok=True)

    config_path = os.path.join(job_dir, "train.toml")
    dataset_path = os.path.join(job_dir, "dataset.toml")
    with open(config_path, "w", encoding="utf-8") as fh:
        fh.write(config_toml)
    with open(dataset_path, "w", encoding="utf-8") as fh:
        fh.write(dataset_toml)

    output_name = spec.get("output_name") or "lora"
    argv = [
        ACCELERATE, "launch", "--num_cpu_threads_per_process", "1", "--mixed_precision", "bf16",
        TRAINER,
        "--config_file", config_path,
        "--pretrained_model_name_or_path", _lookup(spec, "dit", "/workspace/models/diffusion_models/moss_image_sft_bf16.safetensors"),
        "--vae", _lookup(spec, "vae", "/workspace/models/vae/flux2-vae.safetensors"),
        "--text_encoder", _lookup(spec, "text_encoder", "/workspace/models/text_encoders/qwen3.5_9b_bf16.safetensors"),
        "--dataset_config", dataset_path,
        "--output_dir", out_dir,
        "--output_name", output_name,
    ]
    if spec.get("max_train_steps"):
        argv += ["--max_train_steps", str(int(spec["max_train_steps"]))]
    if spec.get("sample_prompts_txt"):
        prompts = os.path.join(job_dir, "samples.txt")
        with open(prompts, "w", encoding="utf-8") as fh:
            fh.write(spec["sample_prompts_txt"])
        argv += ["--sample_prompts", prompts]

    log_path = os.path.join(job_dir, "train.log")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    started = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        code = subprocess.run(argv, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode

    with open(log_path, encoding="utf-8", errors="replace") as fh:
        tail = fh.read().splitlines()[-30:]

    outputs = sorted(
        os.path.join(out_dir, name) for name in os.listdir(out_dir) if name.endswith(".safetensors")
    )
    return {
        "exit": code,
        "seconds": round(time.time() - started, 1),
        "job_dir": job_dir,
        "outputs": [{"path": p, "bytes": os.path.getsize(p)} for p in outputs],
        "log_tail": tail,
    }


def handler(job):
    spec = job.get("input") or {}
    if not spec or spec.get("health"):
        return health()

    if not _one_job_at_a_time.acquire(blocking=False):
        return {"error": "a training job is already running on this worker"}
    try:
        return _train(spec)
    finally:
        _one_job_at_a_time.release()


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
