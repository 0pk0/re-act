# ACT: Action Chunking with Transformers
## Pick-and-Place Task — Franka Panda Robot

A PyTorch implementation of **Action Chunking with Transformers (ACT)** for robotic manipulation. This project learns to perform a pick-and-place task using **imitation learning**, training a CVAE + Transformer-based policy on demonstrations from a scripted expert.

**Paper:** Zhao et al. (2023). [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://arxiv.org/abs/2304.13705). *Robotics: Science and Systems (RSS).*

---

## Overview

ACT predicts a chunk of k future actions in parallel rather than a single action at each timestep, reducing compounding errors in long-horizon manipulation tasks. The architecture combines:

- **ResNet-18 visual backbone** — processes multi-view RGB observations
- **Transformer encoder** — fuses visual features with robot state via self-attention
- **DETR-style decoder** — generates action chunks in parallel via cross-attention
- **Conditional VAE** — models action variability during training, enables deterministic inference

The policy learns from ~100 scripted demonstrations and achieves high success rates on the pick-and-place task in simulation.

---

## Project Structure

```
act-panda/
├── collect_data.py          # Data collection with scripted expert
├── train.py                 # Local training (M1 Mac / NVIDIA / CPU)
├── evaluate_policy.py       # Policy evaluation and rollout
├── ACT/                     # Shaka-Labs/ACT repository (clone separately)
├── data/
│   └── sim_pick_and_place/
│       ├── episode_0.hdf5
│       ├── episode_1.hdf5
│       └── ...
├── checkpoints/
│   └── sim_pick_and_place/
│       ├── policy_best.ckpt
│       ├── policy_last.ckpt
│       └── dataset_stats.pkl
└── README.md
```

---

## Installation

### Prerequisites

- Python 3.10+
- PyTorch 2.0+ (with MPS support for M1 Mac, or CUDA for NVIDIA GPU)
- PyBullet / Panda-Gym v3
- OpenCV, h5py, einops

### Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/act-panda.git
   cd act-panda
   ```

2. **Clone the ACT repository (Shaka-Labs):**
   ```bash
   git clone https://github.com/Shaka-Labs/ACT.git
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   Or manually:
   ```bash
   pip install torch torchvision torchaudio
   pip install panda-gym gymnasium
   pip install h5py opencv-python einops tqdm matplotlib
   pip install 'git+https://github.com/Shaka-Labs/detr.git'
   ```

4. **Verify the environment:**
   ```bash
   python -c "import torch; print(f'Device: {torch.device(\"mps\" if torch.backends.mps.is_available() else \"cuda\" if torch.cuda.is_available() else \"cpu\")}')"
   ```

---

## Usage

### 1. Collect Demonstration Data

Run the scripted expert to generate training episodes:

```bash
python collect_data.py \
    --num-episodes 100 \
    --output-dir data/sim_pick_and_place \
    --render
```

**Options:**
- `--num-episodes` — Number of successful episodes to collect (default: 100)
- `--output-dir` — Directory to save HDF5 files (default: `data/sim_pick_and_place`)
- `--max-attempts` — Maximum failed attempts before giving up (default: 3000)
- `--render` — Show live camera feeds during collection
- `--verify` — Verify each episode immediately after saving

**Output format (HDF5):**
```
episode_N.hdf5
  /observations/images/
    /top      (100, 240, 320, 3)  uint8
    /front    (100, 240, 320, 3)  uint8
    /side     (100, 240, 320, 3)  uint8
  /observations/qpos   (100, 8)   float32
  /observations/qvel   (100, 8)   float32
  /action              (100, 4)   float32
```

Each episode is exactly 100 timesteps. Actions are 4-dimensional: `[dx, dy, dz, gripper]` where xyz are end-effector displacements and gripper is the finger width command.

---

### 2. Train the Policy

Run training locally using PyTorch with automatic device selection:

```bash
python train.py \
    --data-dir data/sim_pick_and_place \
    --ckpt-dir checkpoints/sim_pick_and_place \
    --epochs 2000 \
    --batch-size 8 \
    --lr 1e-5
```

**Device selection (automatic):**
- **Apple Silicon (M1/M2/M3)** → MPS backend
- **NVIDIA GPU** → CUDA with mixed precision
- **CPU** → Full precision (slow, for testing only)

**Options:**
- `--data-dir` — Path to collected episodes
- `--ckpt-dir` — Directory to save checkpoints
- `--camera-names` — Camera views to use (default: `top front side`)
- `--state-dim` — Joint state dimension (default: 8)
- `--action-dim` — Action dimension (default: 4)
- `--chunk-size` — Number of future actions to predict (default: 50)
- `--hidden-dim` — Transformer hidden dimension (default: 512)
- `--batch-size` — Training batch size (default: 8; reduce to 4 or 2 if OOM)
- `--epochs` — Number of training epochs (default: 2000)
- `--lr` — Learning rate (default: 1e-5)
- `--kl-weight` — KL divergence weight in CVAE loss (default: 10)
- `--seed` — Random seed (default: 42)

**Outputs:**
- `policy_best.ckpt` — Best checkpoint by validation loss (recommended for eval)
- `policy_last.ckpt` — Final checkpoint at epoch N
- `dataset_stats.pkl` — Normalization statistics (automatically saved)
- `training_curves.png` — Loss curves plot

**Training time estimates:**
- **M1 Mac (MPS):** ~12–18 hours for 2000 epochs (batch size 8)
- **NVIDIA RTX 3090:** ~4–6 hours
- **NVIDIA T4 (Colab):** ~6–8 hours

---

### 3. Evaluate the Policy

Run the trained policy on the pick-and-place task:

```bash
python evaluate_policy.py \
    --ckpt-path checkpoints/sim_pick_and_place/policy_best.ckpt \
    --stats-path checkpoints/sim_pick_and_place/dataset_stats.pkl \
    --num-episodes 50 \
    --render
```

**Options:**
- `--ckpt-path` — Path to the trained checkpoint
- `--stats-path` — Path to normalization stats
- `--num-episodes` — Number of evaluation rollouts (default: 50)
- `--chunk-size` — Action chunk size (must match training; default: 50)
- `--render` — Display all three camera views during evaluation

**Output:**
```
==================================================
EVALUATION RESULTS
==================================================
  Success Rate       : 72.5%  (29/40)
  Avg Episode Length : 87.3 steps
  Std Episode Length : 12.4 steps
  Min/Max Length     : 45 / 115
==================================================
```

---

## Architecture Details

### Multi-View Camera Setup

Three cameras render each observation from different viewpoints to give the model triangulated 3D coverage:

| Camera | Position | Target | Use |
|--------|----------|--------|-----|
| **top** | 0.8m overhead | workspace center | full scene, object location |
| **front** | 1.2m ahead, eye-level | 0.3m in front, 0.5m high | EE-cube relationship, grasp approach |
| **side** | 0.4m right, 45° | workspace center | depth and xy disambiguation |

All cameras render at 240×320 resolution into separate streams. ResNet-18 processes each stream independently, producing 300 spatial feature tokens per camera (1200 total). The transformer encoder fuses these via self-attention.

### Transformer Configuration

| Component | Setting |
|-----------|---------|
| Encoder layers | 4 |
| Decoder layers | 7 |
| Hidden dimension | 512 |
| Attention heads | 8 |
| Action queries (chunk size) | 50 |
| CVAE latent dimension | 32 |
| KL weight (β) | 10 |

### Training Objective

The model is trained with a Conditional VAE loss:

```
L_total = L_recon + β × L_KL

L_recon = MSE(predicted_actions, expert_actions)  [only on non-padded steps]
L_KL    = KL(q(z|a,s) || N(0,I))                 [regularize latent style]
```

At inference, z is set to 0 (the prior mean), enabling deterministic action prediction from visual input and joint state.

---

## Data Format

### Input (observation):
- **Images:** 3 × (240×320×3) uint8 RGB frames from top, front, side cameras
- **Joint state (qpos):** 8 floats = 7 Franka joint angles (radians) + gripper width (metres)
- **Joint velocity (qvel):** 8 floats = 7 joint velocities + gripper width velocity

All continuous values are normalized to zero mean, unit variance using statistics computed from the training split.

### Output (action):
- **4-dimensional displacement:** `[dx, dy, dz, gripper_cmd]`
- **Range:** `[-1.0, 1.0]` per channel
- **Scaling:** xyz displacements are scaled by 0.05m per unit (i.e., 1.0 = 5cm move)
- **Gripper:** -1.0 = close, +1.0 = open

### Padding:
Episodes shorter than 100 timesteps are padded with the final action. An `is_pad` mask marks padded timesteps during training; the reconstruction loss ignores these steps.

---

## Performance

**Expected results on the scripted expert task:**
- **Data collection success rate:** 75–85% (1 successful episode per 1.2–1.3 attempts)
- **Training loss:** Reconstruction ~0.002–0.01, KL ~0.05–0.3
- **Evaluation success rate:** 60–80% (varies with hyperparameters)

**Typical failure modes:**
- Drops or loses grip during transport (late grasp release)
- Places cube slightly off-target (±5cm) but within threshold
- Rare: Approaches wrong location or misses object entirely

---

## Troubleshooting

### Out of Memory (OOM)

If you get CUDA/MPS out-of-memory errors:

1. Reduce batch size:
   ```bash
   python train.py --batch-size 4  # or 2
   ```

2. Reduce hidden dimension:
   ```bash
   python train.py --hidden-dim 256
   ```

3. Reduce number of cameras (in both collect_data.py and train.py):
   ```python
   CAMERA_NAMES = ["top"]  # use only top camera
   ```

### Poor Success Rate

- **Confirm data quality:** Run `collect_data.py --verify` to check episode shapes and value ranges
- **Check normalisation:** Verify that `dataset_stats.pkl` has reasonable mean/std values
- **Increase training:** Try 3000 epochs instead of 2000
- **Increase episodes:** Collect 150–200 demonstrations instead of 100

### Device Detection Issues

Force a specific device:

```bash
# Force MPS (Apple Silicon)
DEVICE=mps python train.py ...

# Force CUDA
DEVICE=cuda python train.py ...

# Force CPU
DEVICE=cpu python train.py ...
```

---

## References

**Paper:**
```bibtex
@inproceedings{zhao2023act,
  title={Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware},
  author={Zhao, Tony Z and Kumar, Vikash and Levine, Sergei and others},
  booktitle={Robotics: Science and Systems (RSS)},
  year={2023}
}
```

**Repositories:**
- Official Shaka-Labs ACT: https://github.com/Shaka-Labs/ACT
- DETR backbone: https://github.com/Shaka-Labs/detr
- Panda-Gym: https://github.com/qgallouedec/panda-gym

---

## License

This implementation is provided as-is for educational purposes. See the Shaka-Labs ACT repository for the original code license.

---

## Contact

For questions or issues, please open a GitHub issue.

