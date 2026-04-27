# RE-ACT: Cartesian Action Chunking on Panda-Gym

This repository contains an implementation of **Action Chunking with Transformers (ACT)** applied to the `PandaPickAndPlace-v3` environment from `panda-gym`.

The project tested how the model performs when predicting **Absolute Cartesian Displacements** instead of standard joint-angle actions. By using this approach, the model learns spatial movements directly from multiple camera viewpoints, passing displacement targets directly to the simulated controller.

## Project Architecture

1. **Multi-Camera Visual Encoding:** The environment captures RGB feeds from three distinct viewpoints (`top`, `front`, and `side`) at 240x320 resolution using PyBullet's custom CPU renderer.
2. **Action Space Mapping:** The data collection phase directly records 4-dimensional absolute displacement deltas (`[dx, dy, dz, gripper_cmd]`) instead of absolute coordinates or relative joint positions.
3. **State Representation:** The robot's proprioception is explicitly mapped to an 8-dimensional space (7 raw arm joints + 1 raw gripper width in meters).

## Structure

* `collect_data.py`: An automated script to generate successful pick-and-place episodes. It dynamically sets up multi-view cameras via PyBullet and records raw displacements.
* `train.py`: A local, self-contained training script replacing the previous Colab environment. Supports GPU, CPU, and Apple Silicon (`mps`). Automatically handles padding, missing normalizations, gradient scaling, and periodic checkpointing/plotting.
* `evaluate_policy.py`: Evaluates the trained model against the simulation, correctly extracting multi-view perspectives, properly conditioning the inputs, and executing displacement commands.
* `Report.md`: A formal analysis of the project findings and failure modes.

## Technical Modifications

To integrate the Panda-Gym environment with the ACT pipeline, several structural modifications were made:

### Configuration & Data Flow
- **`state_dim`**: Set to **8** (7 arm joints + 1 unnormalized raw gripper width).
- **`action_dim`**: Set to **4** (Displacement Cartesian X, Y, Z + Gripper command).
- **`episode_len`**: Rigidly padded to **100 steps** via strict zero-padding of actions to maintain temporal structure.
- **`camera_names`**: Configured as **`["top", "front", "side"]`**.

### Architecture Patch
The underlying DETR-VAE uses Shaka-Labs' original implementation. A symlink or installation to the `ACT/` repository must be present at the root of this directory. Training and execution scripts correctly bridge the dimensionality differences between the PyBullet simulator and the ACT `EpisodicDataset` handlers.

## Requirements

The `panda-gym` environment and ACT dependencies are required for the simulation.

```bash
pip install panda-gym cv2 einops h5py
# Ensure Torch 2.0+ is installed
```

## Running the Pipeline

**1. Data Collection:**
Run the automated expert to generate training data.
```bash
python collect_data.py --num-episodes 100 --output-dir data/sim_pick_and_place
```

**2. Training:**
Train the policy locally on MPS/CUDA. The script automatically determines dataset statistics. By default, it runs for 1000 epochs and automatically saves the checkpoint (`policy_last.ckpt`) and updates the loss graph (`training_curves.png`) every 25 epochs.
```bash
python train.py --data-dir data/sim_pick_and_place
```

**3. Evaluation:**
Evaluate the locally trained `policy_last.ckpt` model and statistics inside `checkpoints/sim_pick_and_place/`.
```bash
python evaluate_policy.py --render
```
