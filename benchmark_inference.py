"""Benchmark inference-representation variants for Cosmos3-Edge-Policy-DROID on MPS.

Compares wall time and action deviation (fixed seed, fixed zero-frame obs + fixed
state) across:
  --dtype bf16|fp16          transformer/vae precision (MPS fp16 matmuls are
                             often much faster than bf16)
  --guidance 3.0|1.0         1.0 disables CFG: halves transformer passes; the
                             official Edge recipe applies CFG only at the
                             highest-noise step anyway (guidance-interval 960-1001)
  --seacache                 diffusers' built-in Cosmos3 residual cache (skips
                             full transformer executions when residuals change
                             slowly)
  --baseline PATH            npy file with the reference action chunk (written
                             by the first run)

torchao int4/int8 needs triton, which has no macOS wheel — weight-only torchao
quantization is not currently available on this machine.
"""

import argparse
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "Cosmos3-Edge-Policy-DROID")
STATE = np.array([0.0, -0.5, 0.0, -2.2, 0.0, 1.8, 0.0, 0.0], dtype=np.float32)  # 7 joints + inverted gripper


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    p.add_argument("--guidance", type=float, default=3.0)
    p.add_argument("--seacache", action="store_true")
    p.add_argument("--tag", default=None, help="label for this run")
    p.add_argument("--baseline", default=None, help="reference action npy to compare against")
    p.add_argument("--save", default=None, help="write the action chunk to this npy")
    args = p.parse_args()

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    from diffusers import Cosmos3OmniPipeline, CosmosActionCondition

    pipe = Cosmos3OmniPipeline.from_pretrained(
        MODEL_DIR, dtype=dtype, device_map="mps", enable_safety_checker=False
    )
    if args.seacache:
        from diffusers import SeaCacheConfig

        pipe.transformer.enable_cache(SeaCacheConfig(threshold=0.2, max_consecutive_cached=2))

    image = np.zeros((540, 640, 3), dtype=np.uint8)
    action = CosmosActionCondition(
        mode="policy", chunk_size=32, domain_name="droid_lerobot",
        resolution_tier=480, image=image, view_point="concat_view",
    )
    # inject the clean state row (same patch as state_conditioned_policy)
    from state_conditioned_policy import patch_pipeline_for_state

    patch_pipeline_for_state(pipe, torch.tensor(STATE))
    gen = torch.Generator(device="cpu").manual_seed(0)

    torch.mps.synchronize()
    t0 = time.time()
    with torch.inference_mode():
        result = pipe(
            prompt="put the banana in the bowl",
            action=action,
            num_inference_steps=4,
            guidance_scale=args.guidance,
            fps=15.0,
            output_type="latent",
            return_dict=True,
            generator=gen,
        )
    torch.mps.synchronize()
    dt = time.time() - t0

    stream = result.action[0].to(torch.float32).numpy()
    actions = stream[1:, :8]
    state_err = float(np.abs(stream[0, :8] - STATE).max())

    tag = args.tag or f"{args.dtype}-g{args.guidance}{'-cache' if args.seacache else ''}"
    print(f"\n[{tag}] inference {dt:.1f}s | state row err {state_err:.1e}")
    print(f"  joints[0] {np.round(actions[0, :7], 3)}")
    print(f"  joints[-1] {np.round(actions[-1, :7], 3)}")
    print(f"  gripper(open) [{1-actions[:,7].min():.3f}, {1-actions[:,7].max():.3f}]")

    if args.baseline and os.path.isfile(args.baseline):
        ref = np.load(args.baseline)
        dev = np.abs(actions - ref)
        rel = dev / (np.abs(ref) + 1e-6)
        print(f"  vs baseline: max|d| {dev.max():.4f} rad | mean|d| {dev.mean():.4f} | "
              f"mean rel {np.nanmean(rel):.3f}")
    if args.save:
        np.save(args.save, actions)
        print(f"  saved {args.save}")


if __name__ == "__main__":
    main()
