"""
Phase 4: Evaluate Trained ACT Policy on PandaPickAndPlace-v3
============================================================
Usage:
    conda run -n act_env2 python evaluate_policy.py \
        --ckpt-path checkpoints/sim_pick_and_place/policy_last.ckpt \
        --stats-path checkpoints/sim_pick_and_place/dataset_stats.pkl \
        --num-episodes 50 \
        --render

Metrics printed:
    - Success Rate
    - Average episode length
    - Std. dev. of episode length
"""

import os
import sys
import pickle
import argparse
import numpy as np
import cv2
import torch
import gymnasium as gym
import panda_gym  # noqa: F401
import torchvision.transforms as transforms

# ── Add the Shaka-Labs ACT repo to path ───────────────────────
# Expects ACT/ in the same directory as this script.
_here = os.path.dirname(os.path.abspath(__file__))
_candidate = os.path.join(_here, "ACT")

if os.path.isdir(_candidate):
    sys.path.insert(0, _candidate)
else:
    raise RuntimeError("Cannot find ACT/ directory. "
                       "Ensure it is located in the same directory as evaluate_policy.py.")

# ── constants ─────────────────────────────────────────────────
IMG_H, IMG_W   = 240, 320
MAX_STEPS      = 100
DEVICE = "cuda" if torch.cuda.is_available() else \
         ("mps"  if torch.backends.mps.is_available() else "cpu")
os.environ["DEVICE"] = DEVICE
CAMERA_NAMES = ["top", "front", "side"]

from training.policy import ACTPolicy  # noqa: E402
from config.config import POLICY_CONFIG  # noqa: E402


# ─────────────────────────────────────────────────────────────
#  Multi-camera rendering via PyBullet
# ─────────────────────────────────────────────────────────────

def _pybullet_camera(client, view_matrix, proj_matrix) -> np.ndarray:
    import pybullet as p
    _, _, rgba, _, _ = client.getCameraImage(
        width=IMG_W,
        height=IMG_H,
        viewMatrix=view_matrix,
        projectionMatrix=proj_matrix,
        renderer=p.ER_TINY_RENDERER,
    )
    rgb = np.array(rgba, dtype=np.uint8).reshape(IMG_H, IMG_W, 4)[:, :, :3]
    return rgb

def build_cameras(client):
    import pybullet as p
    fov  = 60
    near = 0.1
    far  = 3.0
    proj = p.computeProjectionMatrixFOV(fov, IMG_W / IMG_H, near, far)

    cameras = {}
    cameras["top"] = (
        p.computeViewMatrix(
            cameraEyePosition    = [0.0,  0.0,  1.2],
            cameraTargetPosition = [0.0,  0.0,  0.4],
            cameraUpVector       = [0.0,  1.0,  0.0],
        ),
        proj,
    )
    cameras["front"] = (
        p.computeViewMatrix(
            cameraEyePosition    = [1.2,  0.0,  0.7],
            cameraTargetPosition = [0.3,  0.0,  0.5],
            cameraUpVector       = [0.0,  0.0,  1.0],
        ),
        proj,
    )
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
    try:
        client = env.unwrapped.sim.physics_client
        return {
            name: _pybullet_camera(client, vm, pm)
            for name, (vm, pm) in cameras.items()
        }
    except Exception:
        frame = env.render()
        if frame is None:
            frame = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        frame = cv2.resize(frame, (IMG_W, IMG_H))
        return {name: frame.copy() for name in CAMERA_NAMES}


def get_robot_state(env):
    """8-dim qpos / qvel from PyBullet. Raw gripper width in meters."""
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
        fw   = float(robot.get_fingers_width())
        qpos = np.array(qpos_list + [fw], np.float32)
        qvel = np.array(qvel_list + [0.0], np.float32)
        return qpos, qvel
    except Exception:
        return np.zeros(8, np.float32), np.zeros(8, np.float32)


# ── Policy loader ─────────────────────────────────────────────
def load_policy(ckpt_path: str, stats_path: str, chunk_size: int):
    with open(stats_path, "rb") as f:
        stats = pickle.load(f)

    policy_config = {**POLICY_CONFIG}
    policy_config.update({
        "state_dim":    8,
        "action_dim":   4,
        "camera_names": CAMERA_NAMES,
        "num_queries":  chunk_size,
        "device":       DEVICE,
    })

    import sys
    sys.argv = sys.argv[:1]

    policy = ACTPolicy(policy_config)
    checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    policy.load_state_dict(checkpoint["model"])
    policy.to(DEVICE)
    policy.eval()

    return policy, stats



# ── Inference helpers ─────────────────────────────────────────
_normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])


def preprocess_obs(frames: dict, qpos: np.ndarray, stats: dict):
    """
    frames: dict of (H, W, 3) uint8 arrays
    qpos  : (8,)
    Returns image_tensor (1, num_cam, 3, H, W) and qpos_tensor (1, 8) on DEVICE.
    """
    # Combine images for all cameras
    all_cam_images = []
    for name in CAMERA_NAMES:
        all_cam_images.append(frames[name])
    all_cam_images = np.stack(all_cam_images, axis=0) # (num_cam, H, W, 3)

    img = torch.from_numpy(all_cam_images).float() / 255.0  # (num_cam, H, W, 3)
    img = img.permute(0, 3, 1, 2)                           # (num_cam, 3, H, W)
    
    # normalize each camera image
    img = torch.stack([_normalize(i) for i in img])         # (num_cam, 3, H, W)
    img = img.unsqueeze(0)                                  # (1, num_cam, 3, H, W)

    # qpos → normalised
    q_mean = torch.from_numpy(stats["qpos_mean"]).float()
    q_std  = torch.from_numpy(stats["qpos_std"]).float()
    q = (torch.from_numpy(qpos).float() - q_mean) / q_std
    q = q.unsqueeze(0)                                      # (1,8)

    return img.to(DEVICE), q.to(DEVICE)


def unnorm_action(action_norm: np.ndarray, stats: dict) -> np.ndarray:
    """Un-normalise a (K,4) chunk of actions."""
    mean = stats["action_mean"]
    std  = stats["action_std"]
    return action_norm * std + mean


# ── Evaluation loop ───────────────────────────────────────────
def evaluate(policy, stats, env, cameras: dict, num_episodes: int, chunk_size: int = 50, render: bool = False):
    success_list, len_list = [], []

    for ep_idx in range(num_episodes):
        obs, _ = env.reset(seed=ep_idx * 7919)
        ep_success = False

        # buffer to hold all predictions (max queries = chunk_size)
        all_time_actions = np.zeros([MAX_STEPS, MAX_STEPS + chunk_size, 4])
        all_time_actions_mask = np.zeros([MAX_STEPS, MAX_STEPS + chunk_size], dtype=bool)

        for step in range(MAX_STEPS):
            frames       = get_frames(env, cameras)
            qpos, _qvel  = get_robot_state(env)

            if render:
                disp = np.concatenate([frames[n] for n in CAMERA_NAMES], axis=1)
                cv2.imshow("Evaluation: ACT Policy (Press Q to quit)", cv2.cvtColor(disp, cv2.COLOR_RGB2BGR))
                if cv2.waitKey(50) & 0xFF == ord('q'):
                    break

            # ── query policy at EVERY step ──────────────
            with torch.inference_mode():
                img_t, q_t = preprocess_obs(frames, qpos, stats)
                a_hat = policy(q_t, img_t)              # (1, chunk_size, 4)
                a_hat = a_hat.squeeze(0).cpu().numpy()  # (chunk_size, 4)
                a_hat = unnorm_action(a_hat, stats)
            
            # Store all predicted actions inside the tracking buffer
            all_time_actions[step, step:step+chunk_size] = a_hat
            all_time_actions_mask[step, step:step+chunk_size] = True

            # Extract overlapping actions for the CURRENT step
            actions_for_this_step = all_time_actions[:, step][all_time_actions_mask[:, step]]

            # Temporal ensembling exponential weighting
            exp_weights = np.exp(-0.25 * np.arange(len(actions_for_this_step))[::-1])
            exp_weights = exp_weights / exp_weights.sum()
            agg_action  = np.sum(actions_for_this_step * exp_weights[:, None], axis=0)
            
            # The action directly predicted is the raw displacement + gripper
            action = np.clip(agg_action, -1.0, 1.0)

            obs, _r, terminated, truncated, info = env.step(action)

            if info.get("is_success", False):
                ep_success = True
            if terminated or truncated:
                break

        success_list.append(ep_success)
        len_list.append(step + 1)

        status = "✓" if ep_success else "✗"
        print(f"  [{status}] ep {ep_idx:3d}  steps={step+1:2d}  "
              f"success={ep_success}  running_rate={np.mean(success_list):.2f}")

    return np.array(success_list), np.array(len_list)


# ── Main ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-path",    type=str,
                        default="checkpoints/sim_pick_and_place/policy_last.ckpt")
    parser.add_argument("--stats-path",   type=str,
                        default="checkpoints/sim_pick_and_place/dataset_stats.pkl")
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--chunk-size",   type=int, default=50)
    parser.add_argument("--render",       action="store_true", help="Show cv2 popup window of the policy evaluation")
    args = parser.parse_args()

    print(f"Device: {DEVICE}")
    print(f"Loading policy from: {args.ckpt_path}")
    policy, stats = load_policy(args.ckpt_path, args.stats_path, args.chunk_size)
    print("Policy loaded successfully.\n")

    env = gym.make("PandaPickAndPlace-v3", render_mode="rgb_array", max_episode_steps=MAX_STEPS)

    try:
        client  = env.unwrapped.sim.physics_client
        cameras = build_cameras(client)
    except Exception:
        cameras = {name: None for name in CAMERA_NAMES}

    print(f"Evaluating for {args.num_episodes} episodes …")
    success_arr, len_arr = evaluate(
        policy, stats, env, cameras,
        num_episodes=args.num_episodes,
        chunk_size=args.chunk_size,
        render=args.render
    )
    
    if args.render:
        cv2.destroyAllWindows()
    
    env.close()

    # ── Metrics ───────────────────────────────────────────────
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"  Success Rate       : {success_arr.mean()*100:.1f}%  "
          f"({success_arr.sum()}/{len(success_arr)})")
    print(f"  Avg Episode Length : {len_arr.mean():.1f} steps")
    print(f"  Std Episode Length : {len_arr.std():.1f} steps")
    print(f"  Min/Max Length     : {len_arr.min()} / {len_arr.max()}")
    print("="*50)


if __name__ == "__main__":
    main()
