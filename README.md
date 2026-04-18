# RE-ACT: Joint-Space ACT Robot Policy on Panda-Gym

This repository contains a high-fidelity implementation of **Action Chunking with Transformers (ACT)** applied to the `PandaPickAndPlace-v3` robotic environment in `panda-gym`.

## Overview

The goal of this project is to achieve a successful pick-and-place task using a visual policy that predicts robot joint configurations. Unlike purely Cartesian controllers, this implementation maps camera images directly to the **8-dimensional Joint Space** (7 arm joints + 1 gripper) of the Franka Panda robot.

### Key Technical Breakthroughs

During development, several critical real-world robotics pipeline issues were identified and resolved:

*   **Normalization Synchronization**: Discovered and fixed a "Double-Normalization" bug. The model was trained with both dataset-level and policy-level ImageNet normalization. Synchronizing these during evaluation restored the model's ability to "see" and react to randomized object positions.
*   **Joint Limit Relaxation**: Identified that the physical limits of the `panda-gym` simulation (e.g., Joint 4 at -3.14 rad) exceeded theoretical limits. Relaxing these limits in the control mapping prevented the robot from saturating and "freezing" at the edge of its range.
*   **Binary Gripper Thresholding**: Implemented a firm threshold for gripper control. Instead of a "soft" predicted width, the policy now sends a binary open/close signal to the environment, ensuring a robust grasp on the target cube.
*   **Stable Inference**: Evaluation is optimized for CPU inference to avoid numerical instability and feature-zeroing bugs observed in `mps` (Apple Silicon) Transformer kernels.

## Repository Structure

*   `collect_data.py`: Automated expert collection script using a scripted controller to generate training demonstrations in Joint Space.
*   `ACT_Colab_Train.ipynb`: Dedicated training pipeline for Google Colab. Configured to patch the DETR-VAE architecture for 8-dim state/action spaces.
*   `evaluate_policy.py`: Optimized inference script with temporal ensembling, double-normalization, and relaxed joint mapping.
*   `Report.md`: In-depth analysis of the project's evolution from Cartesian to Joint-Space control.

## Setup & Usage

### 1. Requirements

Install the necessary dependencies including the `panda-gym` simulation environment:

```bash
pip install panda-gym gymnasium torchvision torch h5py tqdm einops
```

### 2. Data Collection
Generate successful expert demonstrations for the model to learn from.
```bash
python collect_data.py --num-episodes 100
```

### 3. Training
Use the provided `ACT_Colab_Train.ipynb` on a T4 GPU. The notebook automatically handles dataset normalization and architecture patching. Save the resulting `policy_last.ckpt` and `dataset_stats.pkl`.

### 4. Evaluation
Evaluate the policy in the simulation.
```bash
python evaluate_policy.py --num-episodes 50 --render
```

## Implementation Details

The policy utilizes a **DETR-VAE** architecture with a **ResNet18** backbone.
- **State Dimension**: 8 (Joints 1-7 + Gripper Width)
- **Action Dimension**: 8 (Target Joint Positions)
- **Cameras**: Dual viewpoints ("top" and "front") rendered at 640x480.
- **Temporal Aggregation**: Exponential weighting (decay = 0.25) across overlapping 50-step action chunks.
