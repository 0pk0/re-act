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
IMG_H, IMG_W   = 480, 640
MAX_STEPS      = 150
DEVICE = "cuda" if torch.cuda.is_available() else \
         ("mps"  if torch.backends.mps.is_available() else "cpu")
os.environ["DEVICE"] = DEVICE

from training.policy import ACTPolicy  # noqa: E402
from config.config import POLICY_CONFIG, TASK_CONFIG  # noqa: E402


def resize(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(frame, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)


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
        "action_dim":   4,
        "camera_names": ["top"],
        "num_queries":  50,  # Matches the padded sequence length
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


def preprocess_obs(frame: np.ndarray, qpos: np.ndarray, stats: dict):
    """
    frame : (H, W, 3) uint8
    qpos  : (8,)
    Returns image_tensor (1,1,3,H,W) and qpos_tensor (1,8) on DEVICE.
    """
    # image → normalised tensor
    img = torch.from_numpy(frame).float() / 255.0  # (H,W,3)
    img = img.permute(2, 0, 1)                      # (3,H,W)
    img = _normalize(img)
    img = img.unsqueeze(0).unsqueeze(0)             # (1,1,3,H,W)

    # qpos → normalised
    q_mean = torch.from_numpy(stats["qpos_mean"]).float()
    q_std  = torch.from_numpy(stats["qpos_std"]).float()
    q = (torch.from_numpy(qpos).float() - q_mean) / q_std
    q = q.unsqueeze(0)                              # (1,8)

    return img.to(DEVICE), q.to(DEVICE)


def unnorm_action(action_norm: np.ndarray, stats: dict) -> np.ndarray:
    """Un-normalise a (K,4) chunk of actions."""
    mean = stats["action_mean"]
    std  = stats["action_std"]
    return action_norm * std + mean


# ── Evaluation loop ───────────────────────────────────────────
def evaluate(policy, stats, env, num_episodes: int, chunk_size: int = 50, render: bool = False):
    success_list, len_list = [], []

    for ep_idx in range(num_episodes):
        obs, _ = env.reset(seed=ep_idx * 7919)
        ep_success = False

        # buffer to hold all predictions (max queries = chunk_size)
        all_time_actions = np.zeros([MAX_STEPS, MAX_STEPS + chunk_size, 4])
        all_time_actions_mask = np.zeros([MAX_STEPS, MAX_STEPS + chunk_size], dtype=bool)

        for step in range(MAX_STEPS):
            frame        = resize(env.render())
            qpos, _qvel  = get_robot_state(env)

            if render:
                cv2.imshow("Evaluation: ACT Policy (Press Q to quit)", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                if cv2.waitKey(50) & 0xFF == ord('q'):
                    break

            # ── query policy at EVERY step ──────────────
            with torch.inference_mode():
                img_t, q_t = preprocess_obs(frame, qpos, stats)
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
            
            ee = obs["observation"][0:3]
            cmd = np.zeros(4, np.float32)
            cmd[0] = (agg_action[0] - ee[0]) * 20.0
            cmd[1] = (agg_action[1] - ee[1]) * 20.0
            cmd[2] = (agg_action[2] - ee[2]) * 20.0
            cmd[3] = agg_action[3]
            
            action = np.clip(cmd, -1.0, 1.0)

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

    env = gym.make("PandaPickAndPlace-v3", render_mode="rgb_array", max_episode_steps=150)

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
