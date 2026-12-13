"""State-conditioned DROID policy inference on Mac (MPS) — faithful to the official RoboLab server.

The official cosmos-framework server conditions the DROID policy on the current
robot state: the action stream carries a CLEAN state row a0 (7 joints + inverted
gripper) at index 0 followed by 32 noisy action rows (training "Case B"). The
stock diffusers policy mode has no state input, so this script patches the
pipeline *instance* (no library edits):

1. ``prepare_latents``     -> grow the action stream to chunk+1 rows, put the
                              state at row 0 (clean), mark it conditioned, and
                              report ``action_condition_frame_indexes=[0]``
2. ``_prepare_action_segment`` -> use mrope ``start_frame_offset=0`` so action
                              row k aligns with video frame k (row 0 = state =
                              frame 0), matching the training alignment

Zero velocity is applied to conditioned rows during sampling, so row 0 stays
fixed at the input state — output row 0 should reproduce it (built-in check).

Action output: 32 x 8 absolute joint-space actions [joint1..joint7 (rad),
gripper], taken from rows 1..32, gripper channel inverted (official convention:
raw channel g -> open fraction 1 - g).

Run:
  /Users/dan/miniconda3/envs/cosmos3/bin/python state_conditioned_policy.py
  --image PATH --state "0,-0.5,0,-2.2,0,1.8,0" --gripper 1.0
"""

import argparse
import os
import time
import types

# Weights are pre-downloaded; avoid Hub access at runtime.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# MPS (torch 2.7) lacks aten::_upsample_bicubic2d_aa; use the CPU fallback.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from diffusers import Cosmos3OmniPipeline, CosmosActionCondition

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "Cosmos3-Edge-Policy-DROID")

CHUNK_SIZE = 32
CONDITIONING_FPS = 15.0
NUM_STEPS = 4
GUIDANCE = 3.0
DOMAIN = "droid_lerobot"
VIEW_POINT = "concat_view"
ACTION_DIM_RAW = 8  # DROID joint space: 7 joints + gripper (model card: 8D)
ACTION_DIM_MODEL = None  # read from transformer config (64)

# mrope ids helper used by the patched segment builder (same as the library import)
from diffusers.pipelines.cosmos.pipeline_cosmos3_omni import get_3d_mrope_ids_vae_tokens


def parse_args():
    p = argparse.ArgumentParser(description="Cosmos3-Edge-Policy-DROID state-conditioned policy (Mac)")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    p.add_argument("--fp32", action="store_true", help="float32 instead of bfloat16")
    p.add_argument("--prompt", default="put the banana in the bowl")
    p.add_argument("--image", default=None, help="conditioning frame (default: zero frame)")
    p.add_argument("--state", default="0.0,-0.5,0.0,-2.2,0.0,1.8,0.0",
                   help="7 joint positions (rad), comma-separated (Franka-style home)")
    p.add_argument("--gripper", type=float, default=1.0, help="gripper open fraction 0..1")
    p.add_argument("--steps", type=int, default=NUM_STEPS)
    p.add_argument("--guidance", type=float, default=GUIDANCE)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "mps":
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def patch_pipeline_for_state(pipe: Cosmos3OmniPipeline, state_row: torch.Tensor) -> None:
    """Make the pipeline's action stream carry a clean state row at index 0.

    state_row: [ACTION_DIM_RAW] float tensor (joints + inverted gripper, the
    same channel convention the model outputs). The state is stored on the
    pipeline as ``pipe._droid_state`` and re-read on every call, so a closed
    loop can update it per query without re-patching (re-patching would nest
    wrappers and grow the stream each time).
    """
    global ACTION_DIM_MODEL
    ACTION_DIM_MODEL = int(pipe.transformer.config.action_dim)
    pipe._droid_state = state_row.detach().clone().float()

    orig_prepare_latents = pipe.prepare_latents

    def prepare_latents_with_state(*args, **kwargs):
        # The library calls prepare_latents with keyword arguments only; the
        # captured original is already bound to the pipeline instance, so drop
        # the leading `self` that MethodType injects.
        if len(args) > 1:
            raise TypeError("positional arguments are not supported by this patch")
        out = orig_prepare_latents(**kwargs)
        (latents, sound_latents, action_latents, fps_v, fps_s, vision_mask, sound_mask,
         action_mask, action_domain_id, action_image_size, raw_action_dim, action_cond_idx) = out
        if action_latents is None:
            return out
        # Grow the action stream: row 0 = clean state, rows 1..N = the sampled noise.
        device, dtype = action_latents.device, action_latents.dtype
        state = torch.zeros(1, ACTION_DIM_MODEL)
        state[0, : ACTION_DIM_RAW] = pipe._droid_state
        state = state.to(device=device, dtype=dtype)
        action_latents = torch.cat([state, action_latents.to(dtype=dtype)], dim=0)  # [N+1, D_model]
        action_mask = torch.cat(
            [torch.ones(1, 1, device=device, dtype=dtype), action_mask.to(dtype=dtype)], dim=0
        )  # row 0 conditioned
        action_cond_idx = [0]
        return (latents, sound_latents, action_latents, fps_v, fps_s, vision_mask, sound_mask,
                action_mask, action_domain_id, action_image_size, raw_action_dim, action_cond_idx)

    pipe.prepare_latents = types.MethodType(prepare_latents_with_state, pipe)

    def action_segment_with_state(self, input_action_tokens, condition_frame_indexes, mrope_offset,
                                  action_fps, curr, device):
        """Copy of the library _prepare_action_segment with start_frame_offset=0
        (row k of the action stream aligns with video frame k; row 0 = state = frame 0)."""
        config = self.transformer.config
        action_len = input_action_tokens.shape[0]
        cond_frames = {idx for idx in condition_frame_indexes if 0 <= idx < action_len}
        noisy_frame_indexes = torch.tensor(
            [idx for idx in range(action_len) if idx not in cond_frames], device=device, dtype=torch.long
        )
        effective_fps = action_fps if config.enable_fps_modulation else None
        action_mrope_ids, _ = get_3d_mrope_ids_vae_tokens(
            grid_t=action_len,
            grid_h=1,
            grid_w=1,
            temporal_offset=mrope_offset,
            reset_spatial_indices=config.unified_3d_mrope_reset_spatial_ids,
            fps=effective_fps,
            base_fps=float(config.base_fps),
            temporal_compression_factor=1,
            base_temporal_compression_factor=self.vae_scale_factor_temporal,
            start_frame_offset=0,  # PATCH: state row aligns with frame 0 (training Case B)
        )
        sequence_indexes = torch.arange(curr, curr + action_len, dtype=torch.long, device=device)
        return {
            "action_token_shapes": [(action_len, 1, 1)],
            "action_sequence_indexes": sequence_indexes,
            "action_mse_loss_indexes": sequence_indexes[noisy_frame_indexes],
            "action_noisy_frame_indexes": [noisy_frame_indexes],
            "action_mrope_ids": action_mrope_ids.to(device),
            "action_len": action_len,
            "num_noisy_action_tokens": len(noisy_frame_indexes),
        }

    pipe._prepare_action_segment = types.MethodType(action_segment_with_state, pipe)


def load_conditioning_image(path):
    if path is None:
        print("Using a zero conditioning frame (no-robot smoke test). Pass --image for a real frame.")
        return np.zeros((540, 640, 3), dtype=np.uint8)
    from PIL import Image

    img = np.asarray(Image.open(path).convert("RGB"))
    print(f"Using conditioning image: {path} ({img.shape[1]}x{img.shape[0]})")
    return img


def main():
    args = parse_args()

    if not os.path.isfile(os.path.join(MODEL_DIR, "model_index.json")):
        raise FileNotFoundError(f"Weights not found at {MODEL_DIR}")

    device = resolve_device(args.device)
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    print(f"Device: {device} | dtype: {dtype}")

    pipe = Cosmos3OmniPipeline.from_pretrained(
        MODEL_DIR, dtype=dtype, device_map=str(device), enable_safety_checker=False
    )

    from fast_path import patch_vae_first_frame_encode

    patch_vae_first_frame_encode(pipe)  # bit-exact, ~3.6x faster on Mac

    joints = np.array([float(v) for v in args.state.split(",")], dtype=np.float32)
    if joints.shape != (7,):
        raise ValueError(f"--state must have 7 joint values, got {joints.shape[0]}")
    if not (0.0 <= args.gripper <= 1.0):
        raise ValueError("--gripper must be in [0, 1]")
    # Server convention: the gripper channel stores 1 - open_fraction.
    state_row = torch.tensor(np.concatenate([joints, [1.0 - args.gripper]]), dtype=torch.float32)
    print(f"State row (joints + inverted gripper): {np.round(state_row.numpy(), 3)}")

    patch_pipeline_for_state(pipe, state_row)
    print("Pipeline patched: action stream = [state row (clean)] + 32 noisy action rows")

    image = load_conditioning_image(args.image)
    action = CosmosActionCondition(
        mode="policy",
        chunk_size=CHUNK_SIZE,
        domain_name=DOMAIN,
        resolution_tier=480,
        image=image,
        view_point=VIEW_POINT,
    )
    generator = torch.Generator(device="cpu").manual_seed(args.seed)

    print(f"Generating: chunk={CHUNK_SIZE}, steps={args.steps}, guidance={args.guidance}, seed={args.seed}")
    t0 = time.time()
    with torch.inference_mode():
        result = pipe(
            prompt=args.prompt,
            action=action,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            fps=CONDITIONING_FPS,
            output_type="latent",
            return_dict=True,
            generator=generator,
        )
    infer_s = time.time() - t0

    # Action stream is now [33, D]; rows 1..32 are the predicted chunk.
    stream = result.action[0].to(torch.float32).numpy()  # [33, sliced_dim]
    state_out = stream[0, :ACTION_DIM_RAW]
    actions = stream[1:, :ACTION_DIM_RAW]
    gripper_out = 1.0 - actions[:, 7]  # invert back to open fraction

    print(f"\nInference time: {infer_s:.1f}s")
    print(f"Action stream shape: {stream.shape} (expect [33, ...])")
    state_err = float(np.abs(state_out - state_row.numpy()).max())
    print(f"State row check (max abs diff vs input, should be ~0): {state_err:.2e}")
    for i in range(7):
        print(f"  joint{i + 1}: [{actions[:, i].min():+.3f}, {actions[:, i].max():+.3f}] mean {actions[:, i].mean():+.3f}")
    print(f"  gripper (open fraction): [{gripper_out.min():.3f}, {gripper_out.max():.3f}]")
    print(f"  first action row: {np.round(actions[0], 4)}")
    print(f"  last  action row: {np.round(actions[-1], 4)}")

    out_path = os.path.join(HERE, "action_chunk_state_conditioned.npy")
    np.save(out_path, actions)
    print(f"\nSaved 32x8 state-conditioned action chunk to {out_path}")


if __name__ == "__main__":
    main()
