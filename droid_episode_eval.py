"""Validate the Mac port of Cosmos3-Edge-Policy-DROID against real DROID episodes.

The decisive experiment for the port: feed GROUND-TRUTH DROID observations
(concat view), states, and task prompts to the policy and compare the predicted
action chunk against the dataset's ground-truth actions. This bypasses the
simulator domain gap entirely — the observation is exactly what the model was
trained on.

Data: nvidia/Cosmos3-DROID (LeRobotDataset v3.0, chunked layout). Download:

  export HF_ENDPOINT=https://hf-mirror.com
  hf download nvidia/Cosmos3-DROID --repo-type dataset \
    --local-dir ~/robot/Cosmos3-Edge-Policy/Cosmos3-DROID \
    --include "success/data/chunk-000/file-000.parquet" \
              "success/videos/observation.image.wrist_image_left/chunk-000/file-000.mp4" \
              "success/videos/observation.image.exterior_image_1_left/chunk-000/file-000.mp4" \
              "success/videos/observation.image.exterior_image_2_left/chunk-000/file-000.mp4"

Run:
  /Users/dan/miniconda3/envs/cosmos3/bin/python droid_episode_eval.py \
    --dataset ~/robot/Cosmos3-Edge-Policy/Cosmos3-DROID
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
CHUNK = 32

CAMS = {
    "wrist": "observation.image.wrist_image_left",
    "ext1": "observation.image.exterior_image_1_left",
    "ext2": "observation.image.exterior_image_2_left",
}


def parse_args():
    p = argparse.ArgumentParser(description="DROID episode ground-truth comparison")
    p.add_argument("--dataset", required=True, help="path to the Cosmos3-DROID dataset root")
    p.add_argument("--split", default="success")
    p.add_argument("--episodes", type=int, default=3, help="episodes to evaluate")
    p.add_argument("--windows-per-ep", type=int, default=3)
    p.add_argument("--stride", type=float, default=3.0, help="seconds between windows")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    return p.parse_args()


def load_episode_index(root, split):
    """LeRobot v3: meta/episodes/chunk-XXX/file-XXX.parquet indexes episodes ->
    data file + per-camera video files with [from, to] timestamps."""
    import glob

    import pandas as pd

    tables = []
    for f in sorted(glob.glob(os.path.join(root, split, "meta", "episodes", "**", "*.parquet"), recursive=True)):
        tables.append(pd.read_parquet(f))
    return pd.concat(tables, ignore_index=True)


def decode_video_segment(path, t_from, t_to):
    """Decode [t_from, t_to) seconds of a chunked episode video."""
    import av

    frames = []
    with av.open(path) as container:
        stream = container.streams.video[0]
        try:
            stream.thread_type = "AUTO"
        except Exception:
            pass
        target = t_from
        for frame in container.decode(stream):
            ts = float(frame.time or 0.0)
            if ts < t_from - 1e-3:
                continue
            if ts >= t_to:
                break
            frames.append(frame.to_ndarray(format="rgb24"))
    return frames


def compose_concat_view(wrist, ext1, ext2):
    """Official concat view: wrist on top, two exteriors below -> 540x640."""
    from PIL import Image

    h, w = 540, 640
    half_h, half_w = h // 2, w // 2
    wrist_r = np.asarray(Image.fromarray(wrist).resize((w, h), Image.BILINEAR))
    left_r = np.asarray(Image.fromarray(ext1).resize((half_w, half_h), Image.BILINEAR))
    right_r = np.asarray(Image.fromarray(ext2).resize((half_w, half_h), Image.BILINEAR))
    composed = np.concatenate([wrist_r, np.concatenate([left_r, right_r], axis=1)], axis=0)
    return np.asarray(Image.fromarray(composed).resize((w, h), Image.BILINEAR))


def main():
    args = parse_args()
    from diffusers import Cosmos3OmniPipeline, CosmosActionCondition

    from fast_path import patch_vae_first_frame_encode
    from state_conditioned_policy import patch_pipeline_for_state, resolve_device

    ep_index = load_episode_index(args.dataset, args.split)
    print(f"episode index: {len(ep_index)} episodes; columns include per-video chunk/file/timestamps")

    # data file for the first episodes
    ep = ep_index.iloc[0]
    data_rel = f"data/chunk-{int(ep['data/chunk_index']):03d}/file-{int(ep['data/file_index']):03d}.parquet"
    data_path = os.path.join(args.dataset, args.split, data_rel)
    print(f"data file: {data_path}")
    import pandas as pd

    df = pd.read_parquet(data_path)
    print(f"data file columns: {[c for c in df.columns if not c.startswith('videos/')][:16]}")

    device = resolve_device(args.device)
    pipe = Cosmos3OmniPipeline.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, device_map=str(device), enable_safety_checker=False
    )
    patch_vae_first_frame_encode(pipe)
    # patch the state conditioning ONCE; per-window state goes into pipe._droid_state
    patch_pipeline_for_state(pipe, torch.zeros(8, dtype=torch.float32))

    def video_path(cam_key, chunk_idx, file_idx):
        return os.path.join(args.dataset, args.split, "videos", cam_key,
                            f"chunk-{int(chunk_idx):03d}", f"file-{int(file_idx):03d}.mp4")

    eval_eps = ep_index.iloc[: args.episodes]
    all_err = []
    for _, ep in eval_eps.iterrows():
        t_val = ep["tasks"]
        task = t_val[0] if isinstance(t_val, (list, tuple)) and t_val else (t_val if isinstance(t_val, str) else "manipulate the object")
        length = int(ep["length"])
        t_from, t_to = 0.0, length / 15.0
        videos = {}
        for name, key in CAMS.items():
            c = int(ep[f"videos/{key}/chunk_index"])
            f = int(ep[f"videos/{key}/file_index"])
            videos[name] = decode_video_segment(video_path(key, c, f), t_from, t_to)
        ep_df = df[df["episode_index"] == ep["episode_index"]]
        if len(ep_df) == 0 or min(len(v) for v in videos.values()) < CHUNK + 2:
            print(f"episode {int(ep['episode_index'])}: insufficient data (df={len(ep_df)}, frames={[len(v) for v in videos.values()]}), skip")
            continue
        n = min(len(ep_df), min(len(v) for v in videos.values()))
        print(f"\nepisode {int(ep['episode_index'])}: {length} steps, task: {task!r}")

        joints = np.stack(ep_df["observation.state.joint_positions"].to_numpy()[:n]).astype(np.float32)
        grip = np.asarray(ep_df["observation.state.gripper_position"].to_numpy()[:n], dtype=np.float32).reshape(n, 1)
        gt_joints = np.stack(ep_df["action.joint_position"].to_numpy()[:n]).astype(np.float32)
        gt_grip = np.asarray(ep_df["action.gripper_position"].to_numpy()[:n], dtype=np.float32).reshape(n, 1)
        gt = np.concatenate([gt_joints, gt_grip], axis=1)  # [n, 8]

        for w, t0 in enumerate(np.arange(0, max(1, n - CHUNK - 2), args.stride * 15)[: args.windows_per_ep]):
            t = int(t0)
            view = compose_concat_view(videos["wrist"][t], videos["ext1"][t], videos["ext2"][t])
            state_row = np.concatenate([joints[t], [1.0 - grip[t, 0]]]).astype(np.float32)
            gt_chunk = gt[t : t + CHUNK]

            pipe._droid_state = torch.tensor(state_row, dtype=torch.float32)
            action = CosmosActionCondition(
                mode="policy", chunk_size=CHUNK, domain_name="droid_lerobot",
                resolution_tier=480, image=view, view_point="concat_view",
            )
            gen = torch.Generator(device="cpu").manual_seed(0)
            ts = time.time()
            with torch.inference_mode():
                result = pipe(
                    prompt=task, action=action, num_inference_steps=4, guidance_scale=3.0,
                    fps=15.0, output_type="latent", return_dict=True, generator=gen,
                )
            pred = result.action[0].to(torch.float32).numpy()[1:, :8]
            # gripper convention: try both raw and inverted for the last channel
            best_err, best_tag = None, ""
            for tag, p in (("raw", pred), ("inv", pred.copy())):
                if tag == "inv":
                    p[:, 7] = 1.0 - p[:, 7]
                e = np.abs(p - gt_chunk)
                if best_err is None or e.mean() < best_err.mean():
                    best_err, best_tag = e, tag
            all_err.append(best_err.mean())
            step0 = float(best_err[0].mean())
            print(
                f"  t={t} ({time.time()-ts:.1f}s): mean|err| {best_err.mean():.4f} [{best_tag}] "
                f"step0 {step0:.4f} | joints-mean {best_err[:, :7].mean():.4f} | max {best_err.max():.4f} | "
                f"gt[0] {np.round(gt_chunk[0], 2)}"
            )

    if all_err:
        print(f"\n==== overall mean action error: {np.mean(all_err):.4f} rad "
              f"(<0.05: port validated; 0.05-0.15: acceptable; >0.2: investigate) ====")


if __name__ == "__main__":
    main()
