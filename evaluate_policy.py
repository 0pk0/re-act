"""
Phase 4: Evaluate Trained ACT Policy on PandaPickAndPlace-v3
============================================================
Usage:
    /opt/miniconda3/envs/act_env2/bin/python evaluate_policy.py \
        --ckpt-path checkpoints/sim_pick_and_place/policy_last.ckpt \
        --stats-path checkpoints/sim_pick_and_place/dataset_stats.pkl \
        --num-episodes 50 \
        --video-path evaluation_video.mp4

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

# ── Add dependencies to path ───────────────────────
_here = os.path.dirname(os.path.abspath(__file__))
_act_candidate = os.path.join(_here, "ACT")
_detr_candidate = os.path.join(_here, "scratch", "detr_local")

if os.path.isdir(_act_candidate):
    sys.path.insert(0, _act_candidate)
else:
    raise RuntimeError(f"Cannot find ACT/ directory at {_act_candidate}. "
                       "Ensure it is located in the same directory as evaluate_policy.py.")

if os.path.isdir(_detr_candidate):
    sys.path.insert(0, _detr_candidate)
else:
    print(f"Warning: Cannot find local DETR at {_detr_candidate}. Using installed version.")

# ── constants ─────────────────────────────────────────────────
IMG_H, IMG_W   = 480, 640
MAX_STEPS      = 400
# Force CPU for evaluation to ensure numerical stability and rule out MPS feature bugs
DEVICE = "cpu"
os.environ["DEVICE"] = DEVICE


from training.policy import ACTPolicy  # noqa: E402
from config.config import POLICY_CONFIG, TASK_CONFIG  # noqa: E402


def get_dual_frames(env):
    """
    Returns a dictionary of frames from two distinct viewpoints.
    """
    import pybullet as p
    sim = env.unwrapped.sim
    client = sim.physics_client
    frames = {}
    
    # Cam 1: Top-Tilted
    c1_target, c1_dist, c1_yaw, c1_pitch, c1_fov = [0.28, 0.0, 0.0], 1.0, 90, -60, 55
    v1 = client.computeViewMatrixFromYawPitchRoll(c1_target, c1_dist, c1_yaw, c1_pitch, 0, 2)
    p1 = client.computeProjectionMatrixFOV(c1_fov, float(IMG_W)/IMG_H, 0.1, 10.0)
    (_, _, px1, _, _) = client.getCameraImage(IMG_W, IMG_H, v1, p1, renderer=p.ER_TINY_RENDERER)
    frames['top'] = np.reshape(px1, (IMG_H, IMG_W, 4))[:, :, :3].astype(np.uint8)
    
    # Cam 2: Global-Isometric
    c2_target, c2_dist, c2_yaw, c2_pitch, c2_fov = [0.22, 0.0, 0.1], 1.5, 135, -40, 45
    v2 = client.computeViewMatrixFromYawPitchRoll(c2_target, c2_dist, c2_yaw, c2_pitch, 0, 2)
    p2 = client.computeProjectionMatrixFOV(c2_fov, float(IMG_W)/IMG_H, 0.1, 10.0)
    (_, _, px2, _, _) = client.getCameraImage(IMG_W, IMG_H, v2, p2, renderer=p.ER_TINY_RENDERER)
    frames['front'] = np.reshape(px2, (IMG_H, IMG_W, 4))[:, :, :3].astype(np.uint8)
    
    return frames


def get_robot_state(env):
    """8-dim qpos / qvel from PyBullet."""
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
        qpos = np.array(qpos_list + [fw / 0.08], np.float32)
        qvel = np.array(qvel_list + [0.0],        np.float32)
        return qpos, qvel
    except Exception:
        return np.zeros(8, np.float32), np.zeros(8, np.float32)


# ── Policy loader ─────────────────────────────────────────────
def load_policy(ckpt_path: str, stats_path: str):
    with open(stats_path, "rb") as f:
        stats = pickle.load(f)

    policy_config = {**POLICY_CONFIG}
    policy_config.update({
        "state_dim":    8,
        "action_dim":   8,
        "camera_names": ["top", "front"],
        "num_queries":  50,
        "device":       DEVICE,
    })

    # Clear sys.argv to avoid conflicts with DETR's internal argparser
    import sys
    sys.argv = sys.argv[:1]

    policy = ACTPolicy(policy_config)
    state_dict = torch.load(ckpt_path, map_location=DEVICE)
    policy.load_state_dict(state_dict)
    policy.to(DEVICE)
    policy.eval()

    return policy, stats



# ── Inference helpers ─────────────────────────────────────────
_normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])


def preprocess_obs(frames: dict, qpos: np.ndarray, stats: dict):
    """
    frames : {'top': (H,W,3), 'front': (H,W,3)}
    qpos   : (8,)
    Returns image_tensor (1,2,3,H,W) and qpos_tensor (1,8) on DEVICE.
    """
    # Process both cameras in order
    image_tensors = []
    for cam_name in ["top", "front"]:
        img = torch.from_numpy(frames[cam_name]).float() / 255.0
        img = img.permute(2, 0, 1) # (3,H,W)

        img = _normalize(img)
        image_tensors.append(img)

    
    # Stack cameras: (2,3,H,W) -> (1,2,3,H,W)
    img_stack = torch.stack(image_tensors).unsqueeze(0)

    # qpos → normalised
    q_mean = torch.from_numpy(stats["qpos_mean"]).float()
    q_std  = torch.from_numpy(stats["qpos_std"]).float()
    q = (torch.from_numpy(qpos).float() - q_mean) / q_std
    q = q.unsqueeze(0) # (1,8)

    return img_stack.to(DEVICE), q.to(DEVICE)


def unnorm_action(action_norm: np.ndarray, stats: dict) -> np.ndarray:
    """Un-normalise a (K,8) chunk of actions."""
    mean = stats["action_mean"]
    std  = stats["action_std"]
    return action_norm * std + mean


def qpos_to_env_action(qpos: np.ndarray, robot):
    """
    Maps absolute joint positions (radians) to the [-1, 1] range expected by 
    the panda-gym JointControl mode.
    """
    # Standard Panda joint limits (7 joints + 1 gripper)
    # Joints: -2.8973 to 2.8973, etc.
    # Gripper: 0.0 to 0.08 (mapped to normalized 0→1 in our data)
    # Joints mapping relaxed to match panda-gym physical limits observed in diagnosis
    low = np.array([-2.8973, -1.7628, -2.8973, -3.1416, -2.8973, -0.0175, -2.8973, 0.0], dtype=np.float32)
    high = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.8224, 2.8973, 1.0], dtype=np.float32)

    
    # Scale qpos (absolute) to [-1, 1]
    action = 2 * (qpos - low) / (high - low) - 1
    return np.clip(action, -1.0, 1.0)


# ── Evaluation loop ───────────────────────────────────────────
def evaluate(policy, stats, env, num_episodes: int, chunk_size: int = 50, render: bool = False):
    success_list, len_list = [], []

    for ep_idx in range(num_episodes):
        obs, _ = env.reset(seed=ep_idx * 7919)
        robot = env.unwrapped.robot
        ep_success = False

        # buffer to hold all predictions (max queries = chunk_size)
        all_time_actions = np.zeros([MAX_STEPS, MAX_STEPS + chunk_size, 8])
        all_time_actions_mask = np.zeros([MAX_STEPS, MAX_STEPS + chunk_size], dtype=bool)

        for step in range(MAX_STEPS):
            frames       = get_dual_frames(env)
            qpos, _qvel  = get_robot_state(env)

            if render:
                # Show top-down Action view
                cv2.imshow("Evaluation: ACT Policy (Press Q to quit)", cv2.cvtColor(frames['top'], cv2.COLOR_RGB2BGR))
                if cv2.waitKey(50) & 0xFF == ord('q'):
                    break

            # ── query policy at EVERY step ──────────────
            with torch.inference_mode():
                img_t, q_t = preprocess_obs(frames, qpos, stats)
                a_hat = policy(q_t, img_t)              # (1, chunk_size, 8)
                a_hat = a_hat.squeeze(0).cpu().numpy()  # (chunk_size, 8)
                a_hat = unnorm_action(a_hat, stats)

            # Store all predicted actions inside the tracking buffer
            all_time_actions[step, step:step+chunk_size] = a_hat
            all_time_actions_mask[step, step:step+chunk_size] = True

            # Extract overlapping actions for the CURRENT step
            actions_for_this_step = all_time_actions[:, step][all_time_actions_mask[:, step]]

            # Temporal ensembling exponential weighting
            exp_weights = np.exp(-0.25 * np.arange(len(actions_for_this_step))[::-1])
            exp_weights = exp_weights / exp_weights.sum()
            agg_qpos    = np.sum(actions_for_this_step * exp_weights[:, None], axis=0)
            
            # Map absolute qpos to the environment's [-1, 1] joint action space
            action = qpos_to_env_action(agg_qpos, robot)

            # Binary Gripper Thresholding: Prevent "soft grasps" by forcing firm open/close signals
            if agg_qpos[7] < 0.5:
                action[7] = -1.0 # Force full close
            else:
                action[7] = 1.0  # Force full open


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
    policy, stats = load_policy(args.ckpt_path, args.stats_path)
    print("Policy loaded successfully.\n")

    env = gym.make("PandaPickAndPlace-v3", render_mode="rgb_array", max_episode_steps=MAX_STEPS, control_type="joints")

    print(f"Evaluating for {args.num_episodes} episodes …")
    success_arr, len_arr = evaluate(
        policy, stats, env,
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
