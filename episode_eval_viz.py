"""Visualized version of droid_episode_eval.py: ground-truth vs predicted actions.

For every evaluation window, renders one figure:

  row 1  the conditioning observation (official concat view)
  row 2  7 joint trajectories: solid = ground truth, dashed = prediction
  row 3  gripper (gt vs pred) + per-step error (mean / max over joints)

Outputs PNGs to --save-dir (default eval_viz/) and optionally steps through
the figures live with --show. Reuses the loaders from droid_episode_eval.

Run:
  /Users/dan/miniconda3/envs/cosmos3/bin/python episode_eval_viz.py \
    --dataset Cosmos3-DROID --episodes 2 --windows-per-ep 3 [--show]
"""

import argparse
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

from droid_episode_eval import CAMS, compose_concat_view, decode_video_segment, load_episode_index

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "Cosmos3-Edge-Policy-DROID")
CHUNK = 32


def parse_args():
    p = argparse.ArgumentParser(description="DROID ground-truth vs prediction visualization")
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", default="success")
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--windows-per-ep", type=int, default=3)
    p.add_argument("--stride", type=float, default=3.0, help="seconds between windows")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    p.add_argument("--save-dir", default=os.path.join(HERE, "eval_viz"))
    p.add_argument("--show", action="store_true", help="step through the figures live")
    return p.parse_args()


def render_window(view, gt, pred, title, out_path=None, show=None, pause=2.0):
    """One figure: observation + joint trajectories + gripper + error."""
    import matplotlib.pyplot as plt

    steps = np.arange(gt.shape[0])
    err = np.abs(pred - gt)
    joint_err = err[:, :7]

    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(3, 2, height_ratios=[2.2, 1.6, 1.2])
    ax_obs = fig.add_subplot(gs[0, :])
    ax_obs.set_title("conditioning observation (concat view: wrist top / two third-person below)")
    ax_obs.set_xticks([]); ax_obs.set_yticks([])
    ax_obs.imshow(view)

    ax_j = fig.add_subplot(gs[1, :])
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for j in range(7):
        ax_j.plot(steps, gt[:, j], color=colors[j], lw=1.8, label=f"joint{j + 1}")
        ax_j.plot(steps, pred[:, j], color=colors[j], lw=1.4, ls="--")
    ax_j.plot([], [], color="gray", lw=1.8, label="ground truth")
    ax_j.plot([], [], color="gray", lw=1.4, ls="--", label="prediction")
    ax_j.set_title("joint trajectories (solid = ground truth, dashed = prediction)")
    ax_j.set_xlabel("step within chunk"); ax_j.set_ylabel("rad")
    ax_j.legend(ncol=4, fontsize=8, loc="upper right")
    ax_j.grid(alpha=0.25)

    ax_g = fig.add_subplot(gs[2, 0])
    ax_g.plot(steps, gt[:, 7], color=colors[7], lw=1.8, label="ground truth")
    ax_g.plot(steps, pred[:, 7], color=colors[7], lw=1.4, ls="--", label="prediction")
    ax_g.set_title("gripper (inverted convention)")
    ax_g.set_xlabel("step"); ax_g.set_ylim(-0.05, 1.05); ax_g.grid(alpha=0.25); ax_g.legend(fontsize=8)

    ax_e = fig.add_subplot(gs[2, 1])
    ax_e.plot(steps, joint_err.mean(axis=1), color="firebrick", lw=1.6, label="mean |err| (joints)")
    ax_e.fill_between(steps, joint_err.min(axis=1), joint_err.max(axis=1), color="firebrick", alpha=0.2, label="min/max")
    ax_e.axhline(0.05, color="gray", ls=":", lw=1, label="0.05 rad")
    ax_e.set_title("per-step joint error")
    ax_e.set_xlabel("step"); ax_e.set_ylabel("rad"); ax_e.grid(alpha=0.25); ax_e.legend(fontsize=8)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    if out_path:
        fig.savefig(out_path, dpi=110)
        print(f"    saved {out_path}")
    if show is not None:
        show.plt.pause(pause)
    plt.close(fig)


def main():
    args = parse_args()
    from diffusers import Cosmos3OmniPipeline, CosmosActionCondition

    from fast_path import patch_vae_first_frame_encode
    from state_conditioned_policy import patch_pipeline_for_state, resolve_device

    ep_index = load_episode_index(args.dataset, args.split)
    data_rel = f"data/chunk-{int(ep_index.iloc[0]['data/chunk_index']):03d}/file-{int(ep_index.iloc[0]['data/file_index']):03d}.parquet"
    import pandas as pd

    df = pd.read_parquet(os.path.join(args.dataset, args.split, data_rel))
    print(f"data: {data_rel} ({len(df)} rows)")

    device = resolve_device(args.device)
    pipe = Cosmos3OmniPipeline.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, device_map=str(device), enable_safety_checker=False
    )
    patch_vae_first_frame_encode(pipe)
    patch_pipeline_for_state(pipe, torch.zeros(8, dtype=torch.float32))

    live = None
    if args.show:
        import matplotlib.pyplot as plt

        plt.ion()
        live = type("L", (), {"plt": plt})()

    os.makedirs(args.save_dir, exist_ok=True)
    summary = []

    def video_path(cam_key, chunk_idx, file_idx):
        return os.path.join(args.dataset, args.split, "videos", cam_key,
                            f"chunk-{int(chunk_idx):03d}", f"file-{int(file_idx):03d}.mp4")

    for _, ep in ep_index.iloc[: args.episodes].iterrows():
        t_val = ep["tasks"]
        task = t_val[0] if isinstance(t_val, (list, tuple)) and t_val else (t_val if isinstance(t_val, str) else "manipulate the object")
        length = int(ep["length"])
        videos = {}
        for name, key in CAMS.items():
            c = int(ep[f"videos/{key}/chunk_index"]); f = int(ep[f"videos/{key}/file_index"])
            videos[name] = decode_video_segment(video_path(key, c, f), 0.0, length / 15.0)
        ep_df = df[df["episode_index"] == ep["episode_index"]]
        if len(ep_df) == 0 or min(len(v) for v in videos.values()) < CHUNK + 2:
            print(f"episode {int(ep['episode_index'])}: insufficient data, skip")
            continue
        n = min(len(ep_df), min(len(v) for v in videos.values()))
        joints = np.stack(ep_df["observation.state.joint_positions"].to_numpy()[:n]).astype(np.float32)
        grip = np.asarray(ep_df["observation.state.gripper_position"].to_numpy()[:n], dtype=np.float32).reshape(n, 1)
        gt = np.concatenate(
            [np.stack(ep_df["action.joint_position"].to_numpy()[:n]).astype(np.float32),
             np.asarray(ep_df["action.gripper_position"].to_numpy()[:n], dtype=np.float32).reshape(n, 1)],
            axis=1,
        )
        print(f"\nepisode {int(ep['episode_index'])} ({length} steps): {task!r}")

        for t0 in np.arange(0, max(1, n - CHUNK - 2), args.stride * 15)[: args.windows_per_ep]:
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
            pred = result.action[0].to(torch.float32).numpy()[1:, :8].copy()
            pred[:, 7] = 1.0 - pred[:, 7]  # inverted gripper convention (validated)

            step0 = float(np.abs(pred[0] - gt_chunk[0]).mean())
            mean_err = float(np.abs(pred - gt_chunk).mean())
            summary.append((int(ep["episode_index"]), t, step0, mean_err))
            print(f"  t={t} ({time.time()-ts:.1f}s): step0 {step0:.4f} | mean {mean_err:.4f}")

            title = (
                f"episode {int(ep['episode_index'])}  t={t}  task: {task}  |  "
                f"step0 err {step0:.3f} rad  mean err {mean_err:.3f} rad  (32 steps @15 Hz)"
            )
            out_path = os.path.join(args.save_dir, f"ep{int(ep['episode_index']):04d}_t{t:04d}.png")
            render_window(view, gt_chunk, pred, title, out_path=out_path, show=live)

    if summary:
        arr = np.array(summary)
        print(f"\n==== {len(summary)} windows | step0 mean {arr[:,2].mean():.4f} | "
              f"chunk-mean {arr[:,3].mean():.4f} rad | figures in {args.save_dir} ====")


if __name__ == "__main__":
    main()
