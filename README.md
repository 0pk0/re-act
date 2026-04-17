# RE-ACT: Cartesian Action Chunking on Panda-Gym

This repository contains an implementation of **Action Chunking with Transformers (ACT)** applied to the `PandaPickAndPlace-v3` environment from `panda-gym`.

The project tested how the model performs when predicting **Absolute Cartesian Coordinates** instead of the standard joint-angle actions. By using this approach, the goal was to see if the model could learn spatial movements directly from camera images.

## Project Analysis
During the evaluation phase, the model struggled to generalize to the task. Although it learned to move to specific areas on the table, it did not adapt its trajectory based on where the object was located. This led to a "mode collapse" where the robot arm moved to the same average location regardless of the visual input. 

This experiment provided useful evidence that for this specific task and dataset size, aligning the observation and action spaces (using joint angles for both) is a more reliable approach.

## Structure

* `collect_data.py`: An automated script to generate successful pick and place episodes. It records the RGB camera feed, joint states, and Cartesian targets.
* `ACT_Colab_Train.ipynb`: A notebook for training the model on a GPU. It handles the dataset processing and patches the underlying model configuration.
* `evaluate_policy.py`: A script to run the trained model in the simulation. It uses temporal ensembling to smooth the predicted movements.
* `Report.md`: A detailed formal analysis of the project findings and failure modes.

## Technical Modifications

To integrate the Panda-Gym environment with the ACT pipeline, several modifications were made to the core model architecture and configuration:

### 1. Configuration Patches (`config/config.py`)
The environment parameters were updated to match the Panda robot's specification:
- **`state_dim`**: Set to **8** (7 arm joints + 1 normalized gripper width).
- **`action_dim`**: Set to **4** (Absolute Cartesian X, Y, Z + Gripper command).
- **`episode_len`**: Padded to **50 steps** to match the expert demonstration length.
- **`camera_names`**: Unified to use the **"top"** camera feed.

### 2. DETR Architecture Patches (`detr/models/detr_vae.py`)
The underlying DETR-VAE implementation was patched to accommodate the custom input/output dimensions:
- **Projection Layers**: The `encoder_action_proj`, `encoder_joint_proj`, and `input_proj_robot_state` layers were resized to match the 8-dim state and 4-dim action space.
- **Action Head**: Modified the final linear layer to output exactly 4 actions regardless of the `state_dim` setting, ensuring compatibility with Cartesian targets.
- **Hardcoding**: `state_dim` was internally hardcoded to 8 within the model logic to prevent dimension mismatches during training.

## Requirements

The `panda-gym` environment is required for the simulation.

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
Training is best done via a GPU. The `ACT_Colab_Train.ipynb` notebook manages this process. After training, download the `policy_last.ckpt` and `dataset_stats.pkl` files.

**3. Evaluation:**
Place the downloaded checkpoint files into `checkpoints/sim_pick_and_place/` and run the evaluation script.
```bash
python evaluate_policy.py --render
```
