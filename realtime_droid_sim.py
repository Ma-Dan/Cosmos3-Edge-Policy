"""Real-time closed-loop simulation of Cosmos3-Edge-Policy-DROID on MuJoCo (Apple Silicon / MPS).

Runs the state-conditioned DROID policy on a Franka Panda in a MuJoCo
banana-in-bowl scene (mujoco_menagerie/franka_emika_panda/droid_scene.xml),
mirroring realtime_libero_test.py from the cosmos-policy port:

- observation: official concat view (wrist on top, two third-person views side
  by side below), composed and resized to 540x640 like the RoboLab server
- state: 7 joint positions + gripper (finger close fraction) as a clean
  conditioning row (state_conditioned_policy.patch_pipeline_for_state)
- control: 32-step action chunks of absolute joint positions + gripper,
  executed open-loop at --hz; the sim pauses while the model thinks (MPS)
- live view: real concat view, joint tracking (target vs actual), gripper

Note: the policy was trained on DROID/RoboLab scenes; this MuJoCo scene is a
domain proxy, so control *quality* is not expected to match the official
benchmark — this validates the real-time closed-loop inference loop on Mac.

Run:
  /Users/dan/miniconda3/envs/cosmos3/bin/python realtime_droid_sim.py
  /Users/dan/miniconda3/envs/cosmos3/bin/python realtime_droid_sim.py --max-chunks 3 --no-render
"""

import argparse
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

from state_conditioned_policy import patch_pipeline_for_state, resolve_device

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "Cosmos3-Edge-Policy-DROID")
# Vendored Franka scene (self-contained); falls back to a local mujoco_menagerie
# checkout if the vendored copy is removed.
SCENE = os.path.join(HERE, "third_party", "franka_emika_panda", "droid_scene.xml")
if not os.path.isfile(SCENE):
    SCENE = "/Users/dan/robot/mujoco_menagerie/franka_emika_panda/droid_scene.xml"

# Released-policy constants
CHUNK_SIZE = 32
CONDITIONING_FPS = 15.0
NUM_STEPS = 4
GUIDANCE = 3.0
DOMAIN = "droid_lerobot"
VIEW_POINT = "concat_view"
ACTION_DIM_RAW = 8

SWAP_EXT = False  # set from CLI in main()

# Home pose from IK: hand at (0.32, 0.26, 0.86) above the table, fingers pointing down
HOME_JOINTS = np.array([0.3607, 0.1542, 0.3882, -0.6018, 0.0466, 0.6945, -0.4])
FINGER_RANGE = 0.04  # panda finger slide range [0, 0.04]


def parse_args():
    p = argparse.ArgumentParser(description="Cosmos3-Edge-Policy-DROID realtime MuJoCo sim (Mac)")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    p.add_argument("--fp32", action="store_true", help="float32 instead of bfloat16")
    p.add_argument("--prompt", default="put the banana in the bowl")
    p.add_argument("--max-chunks", type=int, default=15, help="action chunks to run (default 15)")
    p.add_argument("--hz", type=float, default=CONDITIONING_FPS, help="control rate (default 15)")
    p.add_argument("--steps", type=int, default=NUM_STEPS, help="denoising steps (default 4)")
    p.add_argument("--guidance", type=float, default=GUIDANCE)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-render", action="store_true", help="headless (no live window)")
    p.add_argument("--wrist-euler", default="180,0,0",
                   help="wrist camera euler in degrees (default 180,0,0; try 0,180,0 to rotate the wrist image 180deg)")
    p.add_argument("--swap-ext", action="store_true", help="swap ext_left/ext_right in the concat bottom band")
    p.add_argument("--save-video", action="store_true", help="save the concat-view replay as MP4")
    return p.parse_args()


def load_scene(wrist_euler_deg=(180, 0, 0)):
    """Load droid_scene.xml and attach the wrist camera to the hand body (rigid)."""
    import mujoco

    spec = mujoco.MjSpec.from_file(SCENE)
    hand = spec.body("hand")
    euler = [np.deg2rad(v) for v in wrist_euler_deg]
    hand.add_camera(name="wrist_cam", pos=[0, 0, 0.06], euler=euler, fovy=65)
    # Enlarge the offscreen framebuffer (panda.xml fixes it at 640x480) so the
    # wrist camera can render at the server-exact 540x640.
    spec.visual.global_.offheight = 810
    spec.visual.global_.offwidth = 640
    model = spec.compile()
    data = mujoco.MjData(model)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
    ext_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ext_left")
    ext_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ext_right")
    return model, data, (cam_id, ext_l, ext_r), mujoco


def reset(model, data, mujoco):
    data.qpos[:7] = HOME_JOINTS
    data.qpos[7:9] = 0.0  # fingers open
    data.ctrl[:] = 0
    data.ctrl[:7] = HOME_JOINTS
    mujoco.mj_forward(model, data)
    for _ in range(1500):  # settle (~3 s)
        mujoco.mj_step(model, data)


def observe(renderers, cam_ids, data):
    """Render the three cameras and compose the official concat view (540x640).

    Server-exact geometry: wrist 540x640 on top, two 270x320 third-person views
    side by side below -> (810, 640) -> resized to (540, 640).
    """
    from PIL import Image

    r_w, r_l, r_r = renderers
    frames = []
    for r, cid in [(r_w, cam_ids[0]), (r_l, cam_ids[1]), (r_r, cam_ids[2])]:
        r.update_scene(data, camera=cid)
        frames.append(r.render())
    wrist, left, right = frames
    if SWAP_EXT:
        left, right = right, left
    composed = np.concatenate([wrist, np.concatenate([left, right], axis=1)], axis=0)  # (810, 640, 3)
    view = np.asarray(Image.fromarray(composed).resize((640, 540), Image.BILINEAR))
    return view


def policy_state(data):
    """Model-space state row: [joint1..7, finger close fraction]."""
    joints = data.qpos[:7].copy()
    finger_close = float(np.clip(data.qpos[7:9].mean() / FINGER_RANGE, 0.0, 1.0))
    return np.concatenate([joints, [finger_close]]).astype(np.float32)


class LiveView:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.frames = []
        if not enabled:
            return
        import matplotlib.pyplot as plt

        self.plt = plt
        plt.ion()
        self.fig = plt.figure(figsize=(11, 7))
        gs = self.fig.add_gridspec(2, 2, height_ratios=[3, 2])
        self.ax_view = self.fig.add_subplot(gs[0, :])
        self.ax_view.set_title("robot observation (concat view: wrist top / two third-person below)")
        self.ax_view.set_xticks([]); self.ax_view.set_yticks([])
        self.im = self.ax_view.imshow(np.zeros((540, 640, 3), dtype=np.uint8))
        self.ax_joint = self.fig.add_subplot(gs[1, 0])
        self.ax_joint.set_title("joint tracking (solid=actual, dashed=target)")
        self.ax_joint.set_xlabel("control step"); self.ax_joint.set_ylabel("rad")
        self.joint_lines = []
        self.joint_target_lines = []
        for _j in range(7):
            (line,) = self.ax_joint.plot([], [], lw=1)
            (tline,) = self.ax_joint.plot([], [], ":", lw=1, alpha=0.4)
            self.joint_lines.append(line)
            self.joint_target_lines.append(tline)
        self.ax_grip = self.fig.add_subplot(gs[1, 1])
        self.ax_grip.set_title("gripper (0=closed 1=open)")
        self.ax_grip.set_ylim(-0.05, 1.05); self.ax_grip.set_xlabel("control step")
        (self.grip_line,) = self.ax_grip.plot([], [], lw=1.5)
        (self.grip_target_line,) = self.ax_grip.plot([], [], ":", lw=1, alpha=0.5)
        self.status = self.fig.suptitle("", fontsize=10)
        self.fig.canvas.manager.set_window_title("Cosmos3-Edge-Policy-DROID — realtime MuJoCo sim")
        plt.tight_layout(rect=(0, 0, 1, 0.95))
        plt.show(block=False)
        plt.pause(0.2)

    def update(self, view, hist_t, hist_q, hist_qt, grip_t, grip_q, status):
        if not self.enabled:
            return
        self.im.set_data(view)
        hist_q = np.asarray(hist_q).reshape(-1, 7)
        hist_qt = np.asarray(hist_qt).reshape(-1, 7)
        for j in range(7):
            self.joint_lines[j].set_data(hist_t, hist_q[:, j])
            self.joint_target_lines[j].set_data(hist_t, hist_qt[:, j])
        self.ax_joint.relim(); self.ax_joint.autoscale_view()
        self.grip_line.set_data(hist_t, grip_q)
        self.grip_target_line.set_data(hist_t, grip_t)
        self.status.set_text(status)
        self.plt.pause(0.001)

    def capture(self, fallback=None):
        if self.enabled:
            self.fig.canvas.draw()
            return np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3].copy()
        return fallback.copy() if fallback is not None else None


def main():
    args = parse_args()
    import mujoco

    global SWAP_EXT
    SWAP_EXT = args.swap_ext
    wrist_euler = tuple(float(v) for v in args.wrist_euler.split(","))
    model, data, cam_ids, mujoco = load_scene(wrist_euler)
    steps_per_ctrl = max(1, round((1.0 / args.hz) / model.opt.timestep))
    jnt_lo, jnt_hi = model.jnt_range[:7, 0], model.jnt_range[:7, 1]
    print(f"MuJoCo scene OK: {model.nq} qpos, {model.nu} ctrl, timestep {model.opt.timestep}s "
          f"({steps_per_ctrl} physics steps per control step @ {args.hz:.0f} Hz)")

    device = resolve_device(args.device)
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    print(f"Device: {device} | dtype: {dtype}")
    print("Loading model (a few minutes)...")
    t0 = time.time()
    from diffusers import Cosmos3OmniPipeline, CosmosActionCondition

    pipe = Cosmos3OmniPipeline.from_pretrained(
        MODEL_DIR, dtype=dtype, device_map=str(device), enable_safety_checker=False
    )
    print(f"Model loaded in {time.time() - t0:.1f}s")

    from fast_path import patch_vae_first_frame_encode

    patch_vae_first_frame_encode(pipe)  # bit-exact, ~3.6x faster on Mac

    reset(model, data, mujoco)
    renderers = (
        mujoco.Renderer(model, height=540, width=640),
        mujoco.Renderer(model, height=270, width=320),
        mujoco.Renderer(model, height=270, width=320),
    )
    live = LiveView(enabled=not args.no_render)

    # patch the pipeline ONCE; per-chunk state goes into pipe._droid_state
    patch_pipeline_for_state(pipe, torch.tensor(policy_state(data), dtype=torch.float32))

    # histories for plots
    hist_t, hist_q, hist_qt, hist_gq, hist_gt = [], [], [], [], []
    query_times = []
    banana_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "banana")
    bowl_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bowl")
    banana_qpos_adr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "banana_joint")]

    for chunk_idx in range(args.max_chunks):
        # 1. Observe
        view = observe(renderers, cam_ids, data)
        state = policy_state(data)
        pipe._droid_state = torch.tensor(state, dtype=torch.float32)  # update per-chunk state

        # 2. Query the policy (state-conditioned, faithful to the RoboLab server)
        action = CosmosActionCondition(
            mode="policy",
            chunk_size=CHUNK_SIZE,
            domain_name=DOMAIN,
            resolution_tier=480,
            image=view,
            view_point=VIEW_POINT,
        )
        generator = torch.Generator(device="cpu").manual_seed(args.seed + chunk_idx)
        torch.mps.synchronize() if device.type == "mps" else None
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
        query_s = time.time() - t0
        query_times.append(query_s)

        # 3. Extract the chunk: rows 1..32 of the action stream, 8-dim joint space
        stream = result.action[0].to(torch.float32).numpy()
        actions = stream[1:, :ACTION_DIM_RAW]  # [32, 8]
        state_err = float(np.abs(stream[0, :ACTION_DIM_RAW] - state).max())
        joint_targets = np.clip(actions[:, :7], jnt_lo, jnt_hi)
        gripper_close = np.clip(actions[:, 7], 0.0, 1.0)  # model channel: close fraction
        print(
            f"[chunk {chunk_idx + 1}/{args.max_chunks}] query {query_s:.1f}s | state row err {state_err:.1e} | "
            f"joint move {np.abs(joint_targets[0] - data.qpos[:7]).max():.3f} rad | "
            f"chunk joint span {np.abs(joint_targets - joint_targets[0]).max():.3f} rad | "
            f"gripper close {gripper_close.min():.2f}-{gripper_close.max():.2f}"
        )
        hand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        banana_pos_now = data.qpos[banana_qpos_adr : banana_qpos_adr + 3]
        print(
            f"    hand {np.round(data.xpos[hand_id], 3)} -> target end {np.round(joint_targets[-1], 3)} | "
            f"hand-banana dist {np.linalg.norm(data.xpos[hand_id] - banana_pos_now):.3f} m"
        )

        # 4. Execute the chunk open-loop at the control rate
        for k in range(CHUNK_SIZE):
            data.ctrl[:7] = joint_targets[k]
            data.ctrl[7] = 255.0 * gripper_close[k]
            for _ in range(steps_per_ctrl):
                mujoco.mj_step(model, data)

            hist_t.append(len(hist_t))
            hist_q.append(data.qpos[:7].copy())
            hist_qt.append(joint_targets[k])
            hist_gq.append(1.0 - np.clip(data.qpos[7:9].mean() / FINGER_RANGE, 0, 1))
            hist_gt.append(1.0 - gripper_close[k])

            view = observe(renderers, cam_ids, data)
            live.update(
                view,
                hist_t, hist_q, hist_qt, hist_gt, hist_gq,
                (
                    f"chunk {chunk_idx + 1}/{args.max_chunks}, step {k + 1}/32 | "
                    f"last query {query_s:.0f}s | gripper open {hist_gq[-1]:.2f}"
                ),
            )
            if args.save_video:
                frame = live.capture(fallback=view)
                if frame is not None:
                    live.frames.append(frame)

    # Summary
    banana_pos = data.qpos[banana_qpos_adr : banana_qpos_adr + 3]
    bowl_pos = data.xpos[bowl_id]
    dist = float(np.linalg.norm(banana_pos[:2] - bowl_pos[:2]))
    print(f"\nDone: {args.max_chunks} chunks, {len(query_times)} queries, "
          f"mean {np.mean(query_times):.1f}s, total {np.sum(query_times):.0f}s of inference")
    print(f"banana pos: {np.round(banana_pos, 3)} | bowl pos: {np.round(bowl_pos, 3)} | xy distance: {dist:.3f} m")
    print("banana in bowl!" if dist < 0.075 else "banana not in the bowl")

    if args.save_video and live.frames:
        import imageio

        out_dir = os.path.join(HERE, "rollouts")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"droid_sim--chunks={args.max_chunks}--seed={args.seed}.mp4")
        writer = imageio.get_writer(out_path, fps=int(args.hz))
        for frame in live.frames:
            writer.append_data(frame)
        writer.close()
        print(f"saved replay: {out_path}")

    if not args.no_render:
        live.plt.ioff()
        live.plt.show()


if __name__ == "__main__":
    main()
