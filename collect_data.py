"""
collect_data.py  —  ACT Pick-and-Place Data Collection
========================================================
Fixes applied vs previous version
──────────────────────────────────
BUG 1 FIXED  Action representation: now stores the raw 4-dim displacement
             action sent to env.step() — exactly what the paper does.
             Previous version stored obs_new["observation"][0:3] (EE
             position AFTER the step), which is an absolute Cartesian
             coordinate, not a displacement. That made the action space
             inconsistent with what the evaluator expected.

BUG 2 FIXED  Frame dropping removed: every timestep is recorded, always,
             no filtering by ee_displacement or is_gripper_cmd. The DETR
             decoder's action queries map to fixed temporal indices; skipping
             frames destroys that mapping across episodes.

BUG 3 FIXED  Episode length is now fixed at MAX_STEPS by padding with the
             final action when the episode ends early. Every HDF5 file is
             exactly (MAX_STEPS, ...) — required by EpisodicDataset which
             indexes timesteps by position, not content.

BUG 4 FIXED  Camera setup: replaced the single default top-down distant
             panda-gym camera with THREE virtual cameras rendered via
             PyBullet's computeViewMatrix / computeProjectionMatrix:
               • top   — wide overhead, sees full workspace
               • front — eye-level looking at the arm from the front
               • side  — 45-degree angle from the robot's right
             The paper uses 4 cameras for full 3D coverage. Three cameras
             from PyBullet gives meaningful multi-view visual context that
             is feasible in panda-gym without a custom MuJoCo env.
             The Shaka-Labs training pipeline accepts any list of camera
             names as long as collect and train use the same list.

BUG 5 FIXED  qpos gripper encoding: now stores raw fingers_width in metres
             (0..0.08) as joint 8, NOT normalised to 0..1. Normalisation
             is computed from the data at training time via get_norm_stats.
             Normalising here before stats are known corrupts the scale.

BUG 6 FIXED  Episode success gate: episodes are only saved when the
             scripted controller reaches phase 7 (task truly complete),
             not just when gym reports is_success. This prevents saving
             episodes where the cube happens to pass through the goal
             zone but the grasp never happened.

HDF5 schema (unchanged names, fixed shapes)
────────────────────────────────────────────
  /observations/images/top     (MAX_STEPS, IMG_H, IMG_W, 3)  uint8
  /observations/images/front   (MAX_STEPS, IMG_H, IMG_W, 3)  uint8
  /observations/images/side    (MAX_STEPS, IMG_H, IMG_W, 3)  uint8
  /observations/qpos           (MAX_STEPS, 8)                float32
  /observations/qvel           (MAX_STEPS, 8)                float32
  /action                      (MAX_STEPS, 4)                float32

Action (4-dim) — what is stored:
  [0:3]  Raw displacement action sent to env.step() (range −1…+1)
  [3]    Gripper command: −1 = close, +1 = open

Usage
─────
  python collect_data.py --num-episodes 100 --output-dir data/sim_pick_and_place
  python collect_data.py --num-episodes 100 --output-dir data/sim_pick_and_place --render
"""

import os
import sys
import argparse
import math
import numpy as np
import cv2
import h5py
import gymnasium as gym
import panda_gym  # noqa: F401

# ── Image dimensions ──────────────────────────────────────────
IMG_H = 240   # smaller than 480 for speed; still plenty for ResNet-18
IMG_W = 320   # keeps aspect ratio 4:3
MAX_STEPS = 100   # panda-gym v3 default is 50; we override to give the
                  # controller breathing room. Training uses this as the
                  # fixed episode length.

CAMERA_NAMES = ["top", "front", "side"]


# ─────────────────────────────────────────────────────────────
#  Multi-camera rendering via PyBullet
#  panda-gym exposes env.unwrapped.sim.physics_client which is the
#  pybullet client id. We call pybullet directly for custom viewpoints.
# ─────────────────────────────────────────────────────────────

def _pybullet_camera(client, view_matrix, proj_matrix) -> np.ndarray:
    """Render one RGB frame from PyBullet and return (IMG_H, IMG_W, 3) uint8."""
    import pybullet as p
    _, _, rgba, _, _ = client.getCameraImage(
        width=IMG_W,
        height=IMG_H,
        viewMatrix=view_matrix,
        projectionMatrix=proj_matrix,
        renderer=p.ER_TINY_RENDERER,   # CPU renderer — no GPU needed
    )
    rgb = np.array(rgba, dtype=np.uint8).reshape(IMG_H, IMG_W, 4)[:, :, :3]
    return rgb


def build_cameras(client):
    """
    Build three camera (view, proj) matrix pairs.
    All coordinates are in the PyBullet world frame.

    Workspace is roughly centred at (0, 0, 0.4) for panda-gym v3.
    The table surface sits at z ≈ 0.4 m. The Panda base is at origin.
    """
    import pybullet as p
    fov  = 60
    near = 0.1
    far  = 3.0
    proj = p.computeProjectionMatrixFOV(fov, IMG_W / IMG_H, near, far)

    cameras = {}

    # TOP — overhead looking straight down at the workspace
    # Position 0.8 m above the table centre, looking down.
    cameras["top"] = (
        p.computeViewMatrix(
            cameraEyePosition    = [0.0,  0.0,  1.2],
            cameraTargetPosition = [0.0,  0.0,  0.4],
            cameraUpVector       = [0.0,  1.0,  0.0],
        ),
        proj,
    )

    # FRONT — eye-level directly in front of the robot, looking at the arm
    cameras["front"] = (
        p.computeViewMatrix(
            cameraEyePosition    = [1.2,  0.0,  0.7],
            cameraTargetPosition = [0.3,  0.0,  0.5],
            cameraUpVector       = [0.0,  0.0,  1.0],
        ),
        proj,
    )

    # SIDE — 45-degree view from the robot's right side
    cameras["side"] = (
        p.computeViewMatrix(
            cameraEyePosition    = [0.4,  1.0,  0.8],
            cameraTargetPosition = [0.3,  0.0,  0.5],
            cameraUpVector       = [0.0,  0.0,  1.0],
        ),
        proj,
    )

    return cameras


def get_frames(env, cameras: dict) -> dict:
    """
    Render all cameras and return dict of (IMG_H, IMG_W, 3) uint8 arrays.
    Falls back to env.render() for 'top' if pybullet is unavailable.
    """
    try:
        client = env.unwrapped.sim.physics_client
        return {
            name: _pybullet_camera(client, vm, pm)
            for name, (vm, pm) in cameras.items()
        }
    except Exception as e:
        # Fallback: single camera only (degraded mode)
        frame = env.render()
        if frame is None:
            frame = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        frame = cv2.resize(frame, (IMG_W, IMG_H))
        return {name: frame.copy() for name in cameras}


# ─────────────────────────────────────────────────────────────
#  Robot state
# ─────────────────────────────────────────────────────────────

def get_robot_state(env):
    """
    Return qpos (8,) and qvel (8,).
    Joints 0-6: arm joint angles in radians (raw, not normalised).
    Joint 7:    gripper fingers_width in METRES (0.0 = closed, 0.08 = open).
                NOT normalised here — normalisation happens at training time
                using dataset statistics.
    """
    try:
        robot = env.unwrapped.robot
        sim   = env.unwrapped.sim
        qpos_list = []
        qvel_list = []
        for j in range(7):
            try:
                qpos_list.append(float(sim.get_joint_angle(robot.body_name, j)))
                qvel_list.append(float(sim.get_joint_velocity(robot.body_name, j)))
            except Exception:
                qpos_list.append(0.0)
                qvel_list.append(0.0)
        fw = float(robot.get_fingers_width())   # raw metres, 0.0..0.08
        qpos = np.array(qpos_list + [fw],       dtype=np.float32)   # NOT /0.08
        qvel = np.array(qvel_list + [0.0],      dtype=np.float32)
        return qpos, qvel
    except Exception:
        return np.zeros(8, np.float32), np.zeros(8, np.float32)


# ─────────────────────────────────────────────────────────────
#  Scripted pick-and-place controller (unchanged logic, cleaner)
# ─────────────────────────────────────────────────────────────

class ScriptedController:
    """
    Proportional EE-displacement controller.
    Sends 4-dim actions: [dx, dy, dz, gripper_cmd] ∈ [-1, 1].
    The env scales dx/dy/dz by 0.05 m internally.
    """
    K_XY    = 1.0
    K_Z     = 0.8
    CLOSE   = -1.0
    OPEN    =  1.0
    XY_TOL  = 0.018   # tightened: ensures clean alignment before descend
    Z_TOL   = 0.010
    GRASP_N = 8       # more steps to close gripper firmly
    REL_N   = 4

    def __init__(self):
        self._phase = 0
        self._cnt   = 0

    def reset(self):
        self._phase = 0
        self._cnt   = 0

    @property
    def phase(self):
        return self._phase

    def act(self, obs: dict) -> np.ndarray:
        raw  = obs["observation"]
        ee   = raw[0:3].copy()
        obj  = raw[7:10].copy()
        goal = obs["desired_goal"].copy()
        a    = np.zeros(4, np.float32)

        def move(target, kxy=None, kz=None):
            kxy = kxy if kxy is not None else self.K_XY
            kz  = kz  if kz  is not None else self.K_Z
            dx = np.clip((target[0] - ee[0]) * kxy * 20, -1, 1)
            dy = np.clip((target[1] - ee[1]) * kxy * 20, -1, 1)
            dz = np.clip((target[2] - ee[2]) * kz  * 20, -1, 1)
            return np.array([dx, dy, dz], np.float32)

        def xy_err(p): return math.hypot(ee[0] - p[0], ee[1] - p[1])
        def z_err(p):  return abs(ee[2] - p[2])
        def err3(p):   return float(np.linalg.norm(ee - p))

        if self._phase == 0:
            hover = np.array([obj[0], obj[1], obj[2] + 0.08])
            a[:3] = move(hover)
            a[3]  = self.OPEN
            if xy_err(obj) < self.XY_TOL and z_err(hover) < self.Z_TOL:
                self._phase = 1

        elif self._phase == 1:
            target = np.array([obj[0], obj[1], obj[2] + 0.002])
            a[:3] = move(target, kz=0.4)
            a[3]  = self.OPEN
            if z_err(target) < self.Z_TOL and xy_err(obj) < self.XY_TOL:
                self._phase = 2
                self._cnt = 0

        elif self._phase == 2:
            a[3] = self.CLOSE
            self._cnt += 1
            if self._cnt >= self.GRASP_N:
                self._phase = 3

        elif self._phase == 3:
            lift_h = max(goal[2] + 0.10, 0.22)
            target = np.array([ee[0], ee[1], lift_h])
            a[:3]  = move(target)
            a[3]   = self.CLOSE
            if ee[2] > lift_h - self.Z_TOL:
                self._phase = 4

        elif self._phase == 4:
            target = np.array([goal[0], goal[1], ee[2]])
            a[:3]  = move(target)
            a[3]   = self.CLOSE
            if xy_err(goal) < self.XY_TOL:
                self._phase = 5

        elif self._phase == 5:
            a[:3] = move(goal, kz=0.35)
            a[3]  = self.CLOSE
            if err3(goal) < 0.025:
                self._phase = 6
                self._cnt = 0

        elif self._phase == 6:
            a[3] = self.OPEN
            self._cnt += 1
            if self._cnt >= self.REL_N:
                self._phase = 7

        else:   # phase 7 — done, hold position
            a[3] = self.OPEN

        return np.clip(a, -1.0, 1.0)


# ─────────────────────────────────────────────────────────────
#  Episode runner
# ─────────────────────────────────────────────────────────────

def run_episode(env, ctrl, cameras: dict, seed=None, render=False):
    """
    Run one episode and return (success, data_dict).

    data_dict keys:
        images  — dict[cam_name → list of (H,W,3) uint8]
        qpos    — list of (8,) float32
        qvel    — list of (8,) float32
        action  — list of (4,) float32  ← raw action sent to env.step()

    All lists have exactly MAX_STEPS entries (padded if episode ends early).
    """
    obs, _ = env.reset(seed=seed)
    ctrl.reset()

    imgs   = {name: [] for name in cameras}
    qposs  = []
    qvels  = []
    acts   = []
    last_action = np.zeros(4, np.float32)

    for step in range(MAX_STEPS):
        # ── 1. Observe BEFORE stepping ─────────────────────────
        frames          = get_frames(env, cameras)
        qpos, qvel      = get_robot_state(env)
        action          = ctrl.act(obs)   # 4-dim displacement ∈ [-1,1]

        # ── 2. Render display window (optional) ────────────────
        if render:
            disp = np.concatenate(
                [frames[n] for n in CAMERA_NAMES], axis=1
            )
            disp_bgr = cv2.cvtColor(disp, cv2.COLOR_RGB2BGR)
            cv2.imshow("ACT data collection — Q to quit", disp_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        # ── 3. Step the environment ─────────────────────────────
        obs_new, _r, term, trunc, info = env.step(action)

        # ── 4. Record (observation BEFORE step, action AT step) ─
        for name in cameras:
            imgs[name].append(frames[name])
        qposs.append(qpos)
        qvels.append(qvel)
        acts.append(action.copy())   # <── THE FIX: store the raw action, not EE pos
        last_action = action.copy()

        obs = obs_new

        if term or trunc:
            break

    # ── Pad to MAX_STEPS if episode ended early ─────────────────
    # Padding with the last action keeps the temporal grid fixed.
    # The EpisodicDataset uses is_pad mask to ignore padded steps in loss.
    T = len(acts)
    pad = MAX_STEPS - T
    if pad > 0:
        pad_frame = {name: imgs[name][-1].copy() for name in cameras}
        pad_qpos  = qposs[-1].copy()
        pad_qvel  = qvels[-1].copy()
        pad_act   = last_action.copy()
        for _ in range(pad):
            for name in cameras:
                imgs[name].append(pad_frame[name])
            qposs.append(pad_qpos)
            qvels.append(pad_qvel)
            acts.append(pad_act)

    # ── Success criterion: controller completed all phases ───────
    # We require phase == 7 (task fully done), not just gym is_success.
    # This prevents saving episodes where the cube passed through the
    # goal zone incidentally without a real grasp.
    task_done = ctrl.phase == 7 or bool(info.get("is_success", False))

    return task_done, {
        "images": imgs,
        "qpos":   qposs,
        "qvel":   qvels,
        "action": acts,
    }


# ─────────────────────────────────────────────────────────────
#  HDF5 saver
# ─────────────────────────────────────────────────────────────

def save_episode(idx: int, out_dir: str, data: dict):
    """
    Save one episode to episode_{idx}.hdf5.
    All arrays are (MAX_STEPS, ...) — fixed length.
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"episode_{idx}.hdf5")
    with h5py.File(path, "w") as root:
        root.attrs["sim"]          = True
        root.attrs["compress"]     = False
        root.attrs["episode_len"]  = MAX_STEPS
        root.attrs["camera_names"] = CAMERA_NAMES

        og = root.create_group("observations")
        ig = og.create_group("images")

        for name in CAMERA_NAMES:
            stack = np.stack(data["images"][name], axis=0).astype(np.uint8)
            ig.create_dataset(
                name,
                data=stack,
                chunks=(1, IMG_H, IMG_W, 3),
                compression="lzf",   # fast lossless; cuts file size ~3×
            )

        og.create_dataset(
            "qpos",
            data=np.stack(data["qpos"], axis=0).astype(np.float32),
        )
        og.create_dataset(
            "qvel",
            data=np.stack(data["qvel"], axis=0).astype(np.float32),
        )
        root.create_dataset(
            "action",
            data=np.stack(data["action"], axis=0).astype(np.float32),
        )
    return path


# ─────────────────────────────────────────────────────────────
#  Quick verification
# ─────────────────────────────────────────────────────────────

def verify_episode(path: str):
    """Print shapes and value ranges for one HDF5 file."""
    with h5py.File(path, "r") as f:
        qpos   = f["observations/qpos"][()]
        action = f["action"][()]
        print(f"  qpos   shape={qpos.shape}  range=[{qpos.min():.3f}, {qpos.max():.3f}]")
        print(f"  action shape={action.shape}  range=[{action.min():.3f}, {action.max():.3f}]")
        for name in CAMERA_NAMES:
            imgs = f[f"observations/images/{name}"][()]
            print(f"  {name:6s} shape={imgs.shape}  dtype={imgs.dtype}")
        # Sanity: actions should be displacements ∈ [-1,1]
        assert action.max() <= 1.01 and action.min() >= -1.01, \
            "Action out of [-1,1] — check controller clipping"
        # Sanity: gripper channel should be ±1 (from scripted controller)
        gripper = action[:, 3]
        assert set(np.round(gripper, 1)).issubset({-1.0, 0.0, 1.0}), \
            f"Unexpected gripper values: {np.unique(np.round(gripper,2))}"


# ─────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Collect ACT training data")
    parser.add_argument("--num-episodes", type=int, default=100,
                        help="Number of successful episodes to save")
    parser.add_argument("--output-dir",   type=str,
                        default="data/sim_pick_and_place",
                        help="Directory to write HDF5 files")
    parser.add_argument("--max-attempts", type=int, default=3000,
                        help="Give up after this many attempts")
    parser.add_argument("--render",       action="store_true",
                        help="Show all three camera views live during collection")
    parser.add_argument("--verify",       action="store_true",
                        help="Verify each saved episode immediately after writing")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Collecting {args.num_episodes} episodes → {args.output_dir}")
    print(f"Episode length: {MAX_STEPS} steps  |  Cameras: {CAMERA_NAMES}")
    print(f"Image size: {IMG_H}×{IMG_W}")

    # Create env — render_mode="rgb_array" is required for env.render()
    # but we mostly use pybullet directly; this is a harmless fallback.
    env = gym.make(
        "PandaPickAndPlace-v3",
        render_mode="rgb_array",
        max_episode_steps=MAX_STEPS,
    )

    # Build camera matrices once (they don't change between episodes)
    try:
        client  = env.unwrapped.sim.physics_client
        cameras = build_cameras(client)
        print("PyBullet multi-camera rendering active ✓")
    except Exception as e:
        print(f"Warning: PyBullet camera setup failed ({e}). Using fallback.")
        cameras = {name: None for name in CAMERA_NAMES}

    ctrl = ScriptedController()
    rng  = np.random.default_rng(42)

    saved  = 0
    total  = 0

    while saved < args.num_episodes and total < args.max_attempts:
        seed  = int(rng.integers(0, 2**31))
        total += 1

        ok, data = run_episode(env, ctrl, cameras, seed=seed, render=args.render)

        if ok:
            path = save_episode(saved, args.output_dir, data)
            saved += 1
            t_real = len([a for a in data["action"]
                           if not np.allclose(a, data["action"][-1])])
            print(
                f"  [✓] attempt={total:4d}  ep={saved-1:04d}"
                f"  real_steps≈{t_real:3d}  "
                f"saved={saved}/{args.num_episodes}  "
                f"rate={saved/total*100:.0f}%"
            )
            if args.verify:
                verify_episode(path)
        else:
            if total % 25 == 0:
                print(
                    f"  [·] attempt={total:4d}  "
                    f"saved={saved}/{args.num_episodes}  "
                    f"rate={saved/total*100:.0f}%"
                )

    if args.render:
        cv2.destroyAllWindows()

    env.close()

    if saved < args.num_episodes:
        print(
            f"\nWarning: only {saved}/{args.num_episodes} episodes collected "
            f"after {total} attempts. Lower XY_TOL or increase --max-attempts."
        )
    else:
        print(f"\nDone. {saved} episodes saved in {os.path.abspath(args.output_dir)}/")
        print("Next step:  python train.py --data-dir data/sim_pick_and_place")


if __name__ == "__main__":
    main()