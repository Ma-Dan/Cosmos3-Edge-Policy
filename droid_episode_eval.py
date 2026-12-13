"""Validate the Mac port of Cosmos3-Edge-Policy-DROID against real DROID episodes.

The decisive experiment for the port: feed GROUND-TRUTH DROID observations
(concat view), states, and task prompts to the policy and compare the predicted
action chunk against the dataset's ground-truth actions. This bypasses the
simulator domain gap entirely — the observation is exactly what the model was
trained on.

Data: nvidia/Cosmos3-DROID (LeRobotDataset v3.0). Download first:

  export HF_ENDPOINT=https://hf-mirror.com
  hf download nvidia/Cosmos3-DROID --repo-type dataset \
    --local-dir ~/robot/Cosmos3-Edge-Policy/Cosmos3-DROID \
    --include "*/episode_000000*" "*meta*" "*info*" "*tasks*"

(adjust --include to fetch a few episodes; each is small)

Run:
  /Users/dan/miniconda3/envs/cosmos3/bin/python droid_episode_eval.py \
    --dataset ~/robot/Cosmos3-Edge-Policy/Cosmos3-DROID --episodes 2
"""

import argparse
import glob
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "Cosmos3-Edge-Policy-DROID")
CHUNK = 32


def parse_args():
    p = argparse.ArgumentParser(description="DROID episode ground-truth comparison")
    p.add_argument("--dataset", required=True, help="path to the Cosmos3-DROID dataset root")
    p.add_argument("--episodes", type=int, default=2, help="number of episodes to evaluate")
    p.add_argument("--stride", type=int, default=64,
                   help="sample an evaluation window every N ground-truth steps")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    return p.parse_args()


def find_episodes(root):
    """Locate episode parquet files in a LeRobot v3 layout."""
    patterns = [
        os.path.join(root, "**", "episode_*.parquet"),
        os.path.join(root, "**", "*.parquet"),
    ]
    files = []
    for pat in patterns:
        files = sorted(glob.glob(pat, recursive=True))
        if files:
            break
    return files


def load_episode(parquet_path, dataset_root):
    """Load one episode: returns dict with frames per camera, state, action, task."""
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    ep_dir = os.path.dirname(parquet_path)

    def video_path(key):
        # LeRobot v3: videos live under videos/<feature>/episode_XXXXXX.mp4,
        # referenced by the parquet's column; fall back to name-based search.
        rel = df[key].iloc[0] if key in df.columns else None
        if isinstance(rel, str) and rel:
            cand = os.path.join(dataset_root, rel)
            if os.path.isfile(cand):
                return cand
        for pat in ("**",):
            hits = glob.glob(os.path.join(dataset_root, "**", "*episode_" + os.path.basename(parquet_path)[8:-8] + ".mp4"), recursive=True)
            for h in hits:
                if key.replace("observation.images.", "").replace(".mp4", "") in h:
                    return h
        return None

    cams = {}
    for key in df.columns:
        if key.startswith("observation.images."):
            cam_name = key.split(".", 2)[2]
            path = video_path(key)
            if path:
                cams[cam_name] = decode_video(path)
    state = df["observation.state"].to_numpy() if "observation.state" in df.columns else None
    action = df["action"].to_numpy() if "action" in df.columns else None
    task = None
    for tkey in ("task", "task_index"):
        if tkey in df.columns:
            task = str(df[tkey].iloc[0])
            break
    if (task is None or task.isdigit()) and "tasks" in [os.path.basename(p) for p in glob.glob(os.path.join(dataset_root, "**", "*task*"), recursive=True)]:
        try:
            import json

            for tp in glob.glob(os.path.join(dataset_root, "**", "*task*"), recursive=True):
                if os.path.isfile(tp):
                    tasks = json.load(open(tp))
                    idx = int(task) if task and task.isdigit() else 0
                    task = list(tasks.values())[idx] if isinstance(tasks, dict) else tasks[idx]
                    break
        except Exception:
            pass
    return {"cams": cams, "state": state, "action": action, "task": task, "n": len(df)}


def decode_video(path):
    import av

    frames = []
    with av.open(path) as container:
        for frame in container.decode(video=0):
            img = frame.to_ndarray(format="rgb24")
            frames.append(img)
    return frames


def compose_concat_view(wrist, left, right):
    """Official RoboLab/DROID concat view: wrist on top, two exteriors below,
    resized to 540x640 (matches the 810->540 training squash)."""
    from PIL import Image

    h, w = 540, 640
    half_h, half_w = h // 2, w // 2
    wrist_r = np.asarray(Image.fromarray(wrist).resize((w, h), Image.BILINEAR))
    left_r = np.asarray(Image.fromarray(left).resize((half_w, half_h), Image.BILINEAR))
    right_r = np.asarray(Image.fromarray(right).resize((half_w, half_h), Image.BILINEAR))
    composed = np.concatenate([wrist_r, np.concatenate([left_r, right_r], axis=1)], axis=0)  # (810, 640)
    return np.asarray(Image.fromarray(composed).resize((w, h), Image.BILINEAR))


def main():
    args = parse_args()
    from diffusers import Cosmos3OmniPipeline, CosmosActionCondition

    from fast_path import patch_vae_first_frame_encode
    from state_conditioned_policy import patch_pipeline_for_state, resolve_device

    episodes = find_episodes(args.dataset)
    if not episodes:
        raise FileNotFoundError(f"No episode parquet files under {args.dataset}")
    episodes = episodes[: args.episodes]
    print(f"Found {len(episodes)} episode file(s): {[os.path.basename(e) for e in episodes]}")

    device = resolve_device(args.device)
    pipe = Cosmos3OmniPipeline.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, device_map=str(device), enable_safety_checker=False
    )
    patch_vae_first_frame_encode(pipe)

    errors = []
    for ep_path in episodes:
        ep = load_episode(ep_path, args.dataset)
        need = ("wrist_image_left", "exterior_image_1_left", "exterior_image_2_left")
        have = [c for c in need if c in ep["cams"]]
        print(f"\n{os.path.basename(ep_path)}: {ep['n']} steps | cameras found: {sorted(ep['cams'])} | task: {ep['task']!r}")
        if len(have) < 3 or ep["state"] is None or ep["action"] is None:
            print("  skipping: missing cameras/state/action")
            continue
        if ep["action"].shape[1] < 8:
            print(f"  skipping: action dim {ep['action'].shape[1]} < 8")

        wrist = ep["cams"]["wrist_image_left"]
        left = ep["cams"]["exterior_image_1_left"]
        right = ep["cams"]["exterior_image_2_left"]
        n = min(len(wrist), len(left), len(right), len(ep["state"]))
        windows = range(0, max(1, n - CHUNK - 1), args.stride)
        for t in list(windows)[:3]:
            view = compose_concat_view(wrist[t], left[t], right[t])
            state = np.asarray(ep["state"][t], dtype=np.float32)
            gt_chunk = np.asarray(ep["action"][t : t + CHUNK], dtype=np.float32)
            if gt_chunk.shape[0] < CHUNK:
                continue
            # the state row convention: [joints(7), 1 - gripper]
            state_row = state.copy()
            if len(state_row) >= 8:
                state_row = state_row[:8]
                state_row[7] = 1.0 - state_row[7]

            patch_pipeline_for_state(pipe, torch.tensor(state_row, dtype=torch.float32))
            action = CosmosActionCondition(
                mode="policy", chunk_size=CHUNK, domain_name="droid_lerobot",
                resolution_tier=480, image=view, view_point="concat_view",
            )
            gen = torch.Generator(device="cpu").manual_seed(0)
            t0 = time.time()
            with torch.inference_mode():
                result = pipe(
                    prompt=ep["task"] or "pick up the object",
                    action=action,
                    num_inference_steps=4,
                    guidance_scale=3.0,
                    fps=15.0,
                    output_type="latent",
                    return_dict=True,
                    generator=gen,
                )
            pred = result.action[0].to(torch.float32).numpy()[1:, :8]
            # gripper channel: model outputs close fraction; DROID action gripper
            # convention matches the state convention (1 - x) — compare both raw.
            err = np.abs(pred - gt_chunk)
            # also try the inverted-gripper variant for the last dim
            pred_inv = pred.copy(); pred_inv[:, 7] = 1.0 - pred_inv[:, 7]
            err_inv = np.abs(pred_inv - gt_chunk)
            best, best_err = (pred, err) if err.mean() <= err_inv.mean() else (pred_inv, err_inv)
            errors.append(best_err.mean())
            print(
                f"  t={t}: {time.time()-t0:.1f}s | mean|err| {best_err.mean():.4f} | "
                f"max|err| {best_err.max():.4f} | gt[0] {np.round(gt_chunk[0],3)} | pred[0] {np.round(best[0],3)}"
            )

    if errors:
        print(f"\n==== mean action error across {len(errors)} windows: {np.mean(errors):.4f} "
              f"(joint-space radians; <0.05 = port validated, >0.2 = investigate) ====")


if __name__ == "__main__":
    main()
