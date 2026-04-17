"""
Phase 2: Expert Data Collection for PandaPickAndPlace-v3
=========================================================
Generates N successful episodes using a scripted controller and saves
them in the HDF5 format expected by Shaka-Labs/ACT.

Usage:
    /opt/miniconda3/envs/act_env2/bin/python collect_data.py \
        --num-episodes 100 --output-dir data/sim_pick_and_place

HDF5 layout per episode_N.hdf5:
    attrs:  sim=True
    /observations/images/top  (T, 480, 640, 3)  uint8
    /observations/qpos        (T, 8)             float32  ← 7 arm joints + gripper width
    /observations/qvel        (T, 8)             float32
    /action                   (T, 4)             float32  ← [dx,dy,dz, gripper_cmd]

panda-gym v3 observation layout (19-dim):
    [0:3]   EE position (world)
    [3:6]   EE velocity (world)
    [6]     fingers_width   (0=closed, ~0.08=open)
    [7:10]  object position (world)   ← `achieved_goal`
    [10:13] object rotation (euler)
    [13:16] object velocity
    [16:19] object angular velocity

Action (4-dim):
    [0:3]  EE displacement, scaled ×0.05 m by the env (range −1…+1)
    [3]    gripper: incremental finger width change ×0.2 (positive=open)

Notes:
  - panda-gym sets max_episode_steps = 50
  - distance_threshold (success) = 0.05 m
"""

import os, argparse
import numpy as np
import cv2, h5py
import gymnasium as gym
import panda_gym  # noqa: F401

# ─── constants ────────────────────────────────────────────────
IMG_H, IMG_W   = 480, 640
MAX_STEPS      = 50


def resize(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(frame, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)


# ─── robot state (8-dim joint state) ──────────────────────────
def get_robot_state(env):
    """
    Return qpos (8,) and qvel (8,).
    7 arm joint angles (from PyBullet) + 1 gripper width (normalised 0→1).
    """
    try:
        robot = env.unwrapped.robot
        sim   = env.unwrapped.sim
        qpos_list, qvel_list = [], []
        for j in range(7):
            try:
                qpos_list.append(float(sim.get_joint_angle(robot.body_name, j)))
                qvel_list.append(float(sim.get_joint_velocity(robot.body_name, j)))
            except Exception:
                qpos_list.append(0.0); qvel_list.append(0.0)
        fw = float(robot.get_fingers_width())   # 0..0.08 m
        qpos = np.array(qpos_list + [fw / 0.08], dtype=np.float32)   # normalise
        qvel = np.array(qvel_list + [0.0],        dtype=np.float32)
        return qpos, qvel
    except Exception as exc:
        return np.zeros(8, np.float32), np.zeros(8, np.float32)


# ─── scripted pick-and-place controller ───────────────────────
class ScriptedController:
    """
    Fast waypoint controller that completes in ≤ 50 steps.

    Observation indices used:
        ee  = obs[0:3]
        obj = obs[7:10]   ← object position
    Goal = desired_goal (3,)
    """
    # tunable gains
    K_XY    = 1.0          # gain for xy movement
    K_Z     = 0.8          # gain for z movement
    CLOSE   = -1.0         # gripper close command
    OPEN    = 1.0          # gripper open command
    XY_TOL  = 0.020        # m
    Z_TOL   = 0.012        # m
    GRASP_N = 6            # steps to close gripper
    REL_N   = 5            # steps to open gripper

    def __init__(self):
        self._phase = 0
        self._cnt   = 0

    def reset(self):
        self._phase = 0
        self._cnt   = 0

    def act(self, obs: dict) -> np.ndarray:
        raw  = obs["observation"]
        ee   = raw[0:3].copy()
        obj  = raw[7:10].copy()
        goal = obs["desired_goal"].copy()
        fw   = raw[6]                 # fingers_width (0=closed, 0.08=open)
        a    = np.zeros(4, np.float32)

        def move(t, kxy=None, kz=None):
            """Proportional displacement toward target t."""
            kxy = kxy or self.K_XY
            kz  = kz  or self.K_Z
            dx = np.clip((t[0]-ee[0]) * kxy * 20, -1, 1)
            dy = np.clip((t[1]-ee[1]) * kxy * 20, -1, 1)
            dz = np.clip((t[2]-ee[2]) * kz  * 20, -1, 1)
            return np.array([dx, dy, dz], np.float32)

        def xy_err(p): return np.sqrt((ee[0]-p[0])**2 + (ee[1]-p[1])**2)
        def z_err(p):  return abs(ee[2]-p[2])
        def err3(p):   return np.linalg.norm(ee-p)

        # ── 0: approach object from above ─────────────────────
        if self._phase == 0:
            hover = np.array([obj[0], obj[1], obj[2] + 0.07])
            a[:3] = move(hover)
            a[3]  = self.OPEN
            if xy_err(obj) < self.XY_TOL and z_err(hover) < self.Z_TOL:
                self._phase = 1

        # ── 1: descend onto object ─────────────────────────────
        elif self._phase == 1:
            target = np.array([obj[0], obj[1], obj[2] + 0.005])
            a[:3] = move(target, kz=0.5)
            a[3]  = self.OPEN
            if z_err(target) < self.Z_TOL and xy_err(obj) < self.XY_TOL:
                self._phase = 2; self._cnt = 0

        # ── 2: close gripper ──────────────────────────────────
        elif self._phase == 2:
            a[3] = self.CLOSE
            self._cnt += 1
            if self._cnt >= self.GRASP_N:
                self._phase = 3

        # ── 3: lift ───────────────────────────────────────────
        elif self._phase == 3:
            lift_h = max(goal[2] + 0.07, 0.20)
            target = np.array([ee[0], ee[1], lift_h])
            a[:3]  = move(target)
            a[3]   = self.CLOSE
            if ee[2] > lift_h - self.Z_TOL:
                self._phase = 4

        # ── 4: move over goal (xy) ────────────────────────────
        elif self._phase == 4:
            target = np.array([goal[0], goal[1], ee[2]])
            a[:3]  = move(target)
            a[3]   = self.CLOSE
            if xy_err(goal) < self.XY_TOL:
                self._phase = 5

        # ── 5: lower to goal ──────────────────────────────────
        elif self._phase == 5:
            a[:3] = move(goal, kz=0.4)
            a[3]  = self.CLOSE
            if err3(goal) < self.Z_TOL:
                self._phase = 6; self._cnt = 0

        # ── 6: release ────────────────────────────────────────
        elif self._phase == 6:
            a[3] = self.OPEN
            self._cnt += 1
            if self._cnt >= self.REL_N:
                self._phase = 7

        # ── 7: done ───────────────────────────────────────────
        else:
            a[3] = self.OPEN

        return np.clip(a, -1.0, 1.0)


# ─── episode runner ───────────────────────────────────────────
def run_episode(env, ctrl, seed=None, render=False):
    obs, _ = env.reset(seed=seed)
    ctrl.reset()
    imgs, qposs, qvels, acts, info = [], [], [], [], {}
    for _ in range(MAX_STEPS):
        frame        = resize(env.render())
        qpos, qvel   = get_robot_state(env)
        action       = ctrl.act(obs)
        
        ee_displacement = np.linalg.norm(action[:3])
        is_gripper_cmd = abs(action[3]) > 0.5
        
        if render:
            cv2.imshow("Data Collection Expert (Press Q to quit)", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            if cv2.waitKey(50) & 0xFF == ord('q'):
                break

        obs_new, _r, term, trunc, info = env.step(action)
        
        if ee_displacement > 0.01 or is_gripper_cmd:
            abs_action = np.zeros(4, np.float32)
            abs_action[:3] = obs_new["observation"][0:3]
            abs_action[3]  = action[3]
            
            imgs.append(frame); qposs.append(qpos)
            qvels.append(qvel); acts.append(abs_action.copy())
            
        obs = obs_new
        if term or trunc: break
    
    if render:
        # Give a small pause exactly when episode finishes
        cv2.waitKey(200)

    return bool(info.get("is_success", False)), imgs, qposs, qvels, acts


# ─── HDF5 saver ───────────────────────────────────────────────
def save_episode(idx, out_dir, imgs, qposs, qvels, acts):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"episode_{idx}.hdf5")
    with h5py.File(path, "w") as root:
        root.attrs["sim"] = True; root.attrs["compress"] = False
        og = root.create_group("observations")
        ig = og.create_group("images")
        ig.create_dataset("top",
            data=np.stack(imgs, 0).astype(np.uint8),
            chunks=(1, IMG_H, IMG_W, 3))
        og.create_dataset("qpos", data=np.stack(qposs, 0).astype(np.float32))
        og.create_dataset("qvel", data=np.stack(qvels, 0).astype(np.float32))
        root.create_dataset("action", data=np.stack(acts, 0).astype(np.float32))
    return path


# ─── main ─────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--output-dir",   type=str, default="data/sim_pick_and_place")
    parser.add_argument("--max-attempts", type=int, default=2000)
    parser.add_argument("--render",       action="store_true", help="Show cv2 popup window of the expert process")
    args = parser.parse_args()

    print(f"Target: {args.num_episodes} successful episodes → {args.output_dir}")
    env  = gym.make("PandaPickAndPlace-v3", render_mode="rgb_array")
    ctrl = ScriptedController()
    rng  = np.random.default_rng(0)
    saved = total = 0

    while saved < args.num_episodes and total < args.max_attempts:
        seed = int(rng.integers(0, 2**31))
        total += 1
        ok, imgs, qposs, qvels, acts = run_episode(env, ctrl, seed, render=args.render)
        if ok:
            save_episode(saved, args.output_dir, imgs, qposs, qvels, acts)
            saved += 1
            print(f"  [✓] {total:4d} → ep_{saved-1:04d}  T={len(imgs):2d}  "
                  f"saved={saved}/{args.num_episodes}  rate={saved/total*100:.0f}%")
        else:
            if total % 20 == 0:
                print(f"  [·] {total:4d} attempts, {saved} saved  ({saved/total*100:.0f}%)")

    if args.render:
        cv2.destroyAllWindows()

    env.close()
    print(f"\nFinished: {saved}/{total} episodes  ({saved/total*100:.1f}% success rate)")
    print(f"Data: {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
