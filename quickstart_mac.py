"""Mac (Apple Silicon, MPS) Quick Start for Cosmos3-Edge-Policy-DROID (diffusers route).

Offline smoke test of the DROID action policy through the diffusers
``Cosmos3OmniPipeline`` action mode ("policy"): a language instruction plus one
conditioning frame in -> a 32-step action chunk out.

Action output is the *canonical* DROID representation (10-dim): 9D relative
effector pose (3 translation + 6D rotation) + 1D gripper. This is the
diffusers action path — the official RoboLab server additionally serves a
joint-space (8-dim, state-conditioned) variant via cosmos-framework, which is
CUDA-only. To execute canonical actions on a robot, convert relative poses to
absolute using the current end-effector pose (see README).

Setup:
- conda env ``cosmos3`` (see requirements-mac.txt)
- weights downloaded to ./Cosmos3-Edge-Policy-DROID (~9.2 GB, 17 files)

Run:
  /Users/dan/miniconda3/envs/cosmos3/bin/python quickstart_mac.py

Options:
  --device auto|mps|cpu     inference device (default auto: cuda -> mps -> cpu)
  --fp32                    load in float32 instead of bfloat16
  --offload                 keep model weights on CPU, move to device per module
                            (slower; use if unified memory is tight — 24 GB Macs
                            fit the bf16 model without this, but barely)
  --prompt "..."            task instruction
  --image PATH              conditioning frame (PNG/JPG). Default: zero frame
                            (official "no robot needed" smoke test convention)
  --chunk-size N            action chunk length (default 32, as released)
  --steps N                 denoising steps (default 4, as released)
  --guidance F              CFG scale (default 3.0, as released)
"""

import argparse
import os
import time

# Weights are pre-downloaded; avoid Hub access at runtime.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from diffusers import Cosmos3OmniPipeline, CosmosActionCondition

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "Cosmos3-Edge-Policy-DROID")

# Released-policy constants (checkpoint.json / official RoboLab server)
CHUNK_SIZE = 32
CONDITIONING_FPS = 15.0
NUM_STEPS = 4
GUIDANCE = 3.0
DOMAIN = "droid_lerobot"
VIEW_POINT = "concat_view"  # RoboLab concat-view conditioning convention


def parse_args():
    p = argparse.ArgumentParser(description="Cosmos3-Edge-Policy-DROID Mac quickstart (action mode)")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"], help="Inference device")
    p.add_argument("--fp32", action="store_true", help="Load model in float32 (default bfloat16)")
    p.add_argument("--offload", action="store_true", help="CPU-offload weights module-by-module (slower)")
    p.add_argument("--prompt", default="put the banana in the bowl", help="Task instruction")
    p.add_argument("--image", default=None, help="Conditioning frame image path (default: zero frame)")
    p.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    p.add_argument("--steps", type=int, default=NUM_STEPS)
    p.add_argument("--guidance", type=float, default=GUIDANCE)
    return p.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but unavailable")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_conditioning_image(path: str | None) -> np.ndarray:
    if path is None:
        # Official smoke-test convention: a zero frame is the honest no-robot
        # placeholder; it proves the pipeline returns a well-formed action chunk.
        print("Using a zero conditioning frame (no-robot smoke test). Pass --image for a real frame.")
        return np.zeros((540, 640, 3), dtype=np.uint8)
    from PIL import Image

    img = np.asarray(Image.open(path).convert("RGB"))
    if img.ndim != 3 or img.shape[-1] != 3:
        raise ValueError(f"Expected an RGB image, got shape {img.shape}")
    print(f"Using conditioning image: {path} ({img.shape[1]}x{img.shape[0]})")
    return img


def main():
    args = parse_args()

    if not os.path.isfile(os.path.join(MODEL_DIR, "model_index.json")):
        raise FileNotFoundError(
            f"Weights not found at {MODEL_DIR}. Download them first:\n"
            f"  HF_ENDPOINT=https://hf-mirror.com hf download nvidia/Cosmos3-Edge-Policy-DROID "
            f"--local-dir {MODEL_DIR} --exclude 'images/*'"
        )

    device = resolve_device(args.device)
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    print(f"Device: {device} | dtype: {dtype} | weights: {MODEL_DIR}")

    t0 = time.time()
    pipe = Cosmos3OmniPipeline.from_pretrained(
        MODEL_DIR,
        dtype=dtype,
        device_map=None if args.offload else str(device),
        enable_safety_checker=False,
    )
    if args.offload:
        # accelerate moves each module to the device only while it runs
        pipe.enable_model_cpu_offload()
    print(f"Model loaded in {time.time() - t0:.1f}s")

    image = load_conditioning_image(args.image)

    action = CosmosActionCondition(
        mode="policy",  # jointly roll out future video + actions from the first frame
        chunk_size=args.chunk_size,
        domain_name=DOMAIN,
        resolution_tier=480,  # released DROID policy conditioning tier
        image=image,
        view_point=VIEW_POINT,
    )

    print(
        f"Generating action chunk: chunk={args.chunk_size}, domain={DOMAIN}, "
        f"steps={args.steps}, guidance={args.guidance}, fps={CONDITIONING_FPS}"
    )
    t1 = time.time()
    with torch.inference_mode():
        result = pipe(
            prompt=args.prompt,
            action=action,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            fps=CONDITIONING_FPS,
            output_type="latent",  # skip the video VAE decode; action mode only needs the action head
            return_dict=True,
        )
    infer_s = time.time() - t1

    # result.action: list with one [chunk_size, 10] tensor (canonical DROID:
    # 9D relative effector pose + 1D gripper; already sliced to the unpadded width)
    actions = result.action[0].to(torch.float32).numpy()
    print(f"\nInference time: {infer_s:.1f}s ({args.steps} steps)")
    print(f"Action chunk shape: {actions.shape}  (expect [{args.chunk_size}, 10])")
    print(f"  per-dim min: {np.round(actions.min(0), 4)}")
    print(f"  per-dim max: {np.round(actions.max(0), 4)}")
    print(f"  per-dim mean: {np.round(actions.mean(0), 4)}")
    print(f"  first 3 rows:\n{np.round(actions[:3], 4)}")
    print(f"  last 3 rows:\n{np.round(actions[-3:], 4)}")

    gripper = 1.0 - actions[:, -1]  # official serving convention inverts the gripper channel
    print(f"  gripper channel (inverted, 0=closed 1=open): {np.round(gripper[:8], 3)} ...")

    out_path = os.path.join(HERE, "action_chunk.npy")
    np.save(out_path, actions)
    print(f"\nSaved action chunk to {out_path}")


if __name__ == "__main__":
    main()
