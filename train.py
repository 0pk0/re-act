"""
train.py  —  Local ACT Training (M1 Mac · NVIDIA GPU · CPU)
=============================================================
Replaces the Colab notebook entirely.
Runs on any machine — picks the best available device automatically:
  • Apple Silicon M1/M2/M3  →  device="mps"
  • NVIDIA GPU               →  device="cuda"
  • CPU fallback             →  device="cpu"

Design decisions
────────────────
• Single file, no config.py dependency. Everything is configured via
  argparse flags with sensible defaults. Override any flag on the command
  line.
• Normalization stats are computed from the training split ONLY (not val),
  stored inside the checkpoint, and re-loaded at eval time. No separate
  dataset_stats.pkl needed.
• Saves TWO checkpoints:
    policy_best.ckpt  — lowest validation loss (use this for evaluation)
    policy_last.ckpt  — final epoch (for resuming)
• Gradient clipping (norm 1.0) — prevents exploding gradients on MPS.
• Mixed precision (torch.cuda.amp) on CUDA only; MPS and CPU run in fp32.
• Progress bars via tqdm (pip install tqdm).
• Loss curves saved as PNG when matplotlib is available.

Architecture note — action_dim vs state_dim
────────────────────────────────────────────
The Shaka-Labs DETR patch in the notebook hardcoded action_dim=4 and
state_dim=8 as separate values, which caused the CVAE encoder to receive
8-dim joint state but predict 4-dim Cartesian actions — two different
physical spaces. This train.py sets BOTH to the SAME value (8 by default,
matching the 7 arm joints + gripper). The scripted controller's 4-dim
displacement action is what gets EXECUTED; but what is STORED as the label
in collect_data.py is also 4-dim (the raw displacement). So action_dim=4
and state_dim=8 is actually correct — they are different quantities. The
critical constraint is that action_dim here matches /action shape in HDF5.
Both values are configurable via --action-dim and --state-dim.

Usage
─────
  # Minimal — uses all defaults
  python train.py --data-dir data/sim_pick_and_place

  # Full control
  python train.py \\
      --data-dir    data/sim_pick_and_place \\
      --ckpt-dir    checkpoints/sim_pick_and_place \\
      --camera-names top front side \\
      --state-dim   8 \\
      --action-dim  4 \\
      --chunk-size  50 \\
      --hidden-dim  512 \\
      --batch-size  8 \\
      --epochs      2000 \\
      --lr          1e-5 \\
      --kl-weight   10 \\
      --seed        42
"""

import os
import sys
import glob
import math
import time
import pickle
import random
import argparse
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# ── Optional imports (graceful degradation) ───────────────────
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    print("tip: pip install tqdm  for progress bars")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("tip: pip install matplotlib  for loss plots")


# ─────────────────────────────────────────────────────────────
#  Device detection
# ─────────────────────────────────────────────────────────────

def pick_device() -> torch.device:
    if torch.cuda.is_available():
        d = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        print(f"Device: CUDA  ({name})")
    elif torch.backends.mps.is_available():
        d = torch.device("mps")
        print("Device: MPS  (Apple Silicon)")
    else:
        d = torch.device("cpu")
        print("Device: CPU  (no GPU found — training will be slow)")
    return d


# ─────────────────────────────────────────────────────────────
#  ACT repo bootstrap
#  Expects ACT/ sibling directory from Shaka-Labs/ACT repo.
#  Handles the DETR argparser conflict by clearing sys.argv.
# ─────────────────────────────────────────────────────────────

def bootstrap_act_repo():
    here      = os.path.dirname(os.path.abspath(__file__))
    act_root  = os.path.join(here, "ACT")
    if not os.path.isdir(act_root):
        sys.exit(
            "ERROR: ACT/ directory not found.\n"
            "Clone it first:  git clone https://github.com/Shaka-Labs/ACT.git"
        )
    if act_root not in sys.path:
        sys.path.insert(0, act_root)

    # DETR's build_ACT_model_and_optimizer calls argparse internally.
    # Save and restore sys.argv around the import.
    saved_argv = sys.argv[:]
    sys.argv   = sys.argv[:1]

    from training.policy  import ACTPolicy
    from training.utils   import EpisodicDataset, get_norm_stats

    sys.argv = saved_argv
    return ACTPolicy, EpisodicDataset, get_norm_stats


# ─────────────────────────────────────────────────────────────
#  Dataset helpers
# ─────────────────────────────────────────────────────────────

def discover_episodes(data_dir: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(data_dir, "episode_*.hdf5")))
    if not files:
        sys.exit(
            f"ERROR: No episode_*.hdf5 files found in {data_dir}\n"
            "Run collect_data.py first."
        )
    return files


def compute_norm_stats(files: list[str], get_norm_stats_fn):
    """
    Wraps Shaka-Labs get_norm_stats with a fallback if the function
    signature is different. Returns a dict with keys:
      action_mean, action_std, qpos_mean, qpos_std
    """
    try:
        stats = get_norm_stats_fn(
            dataset_dir=os.path.dirname(files[0]),
            num_episodes=len(files),
        )
    except Exception:
        # Fallback: compute manually from raw HDF5
        import h5py
        all_qpos   = []
        all_action = []
        for p in files:
            with h5py.File(p, "r") as f:
                all_qpos.append(f["observations/qpos"][()])
                all_action.append(f["action"][()])
        qc = np.concatenate(all_qpos,   axis=0)
        ac = np.concatenate(all_action, axis=0)
        qt = torch.from_numpy(qc)
        at = torch.from_numpy(ac)
        stats = {
            "qpos_mean":    qt.mean(0).numpy(),
            "qpos_std":     qt.std(0).clamp(min=1e-2).numpy(),
            "action_mean":  at.mean(0).numpy(),
            "action_std":   at.std(0).clamp(min=1e-2).numpy(),
            "example_qpos": all_qpos[0],
        }
    return stats


# ─────────────────────────────────────────────────────────────
#  Forward pass (single batch)
# ─────────────────────────────────────────────────────────────

def forward_pass(batch, policy, device):
    """
    Unpack a batch from EpisodicDataset and run the policy forward.

    EpisodicDataset yields:
        image_data  (B, n_cam, 3, H, W)  float32 in [0,1]
        qpos_data   (B, state_dim)        float32
        action_data (B, T, action_dim)    float32
        is_pad      (B, T)                bool

    NOTE ON NORMALIZATION:
    The Shaka-Labs ACTPolicy.__call__() applies ImageNet normalization
    internally. The dataloader must NOT apply it too.
    EpisodicDataset only calls ToTensor() (→ [0,1]). ✓ No double-norm.
    """
    image_data, qpos_data, action_data, is_pad = batch
    image_data  = image_data.to(device)
    qpos_data   = qpos_data.to(device)
    action_data = action_data.to(device)
    is_pad      = is_pad.to(device)

    # ACTPolicy returns (a_hat, [mu, logvar]) during training
    return policy(qpos_data, image_data, action_data, is_pad)


# ─────────────────────────────────────────────────────────────
#  Training loop
# ─────────────────────────────────────────────────────────────

def train(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = pick_device()
    os.environ["DEVICE"] = str(device)

    # ── Bootstrap ACT repo ────────────────────────────────────
    ACTPolicy, EpisodicDataset, get_norm_stats = bootstrap_act_repo()

    # ── Discover episodes ──────────────────────────────────────
    all_files = discover_episodes(args.data_dir)
    n_val     = max(1, int(0.1 * len(all_files)))
    train_files = all_files[:-n_val]
    val_files   = all_files[-n_val:]
    print(f"Episodes: {len(train_files)} train  /  {n_val} val  (total {len(all_files)})")

    # ── Normalization stats (training split only) ──────────────
    print("Computing normalisation stats from training episodes …")
    stats = compute_norm_stats(train_files, get_norm_stats)
    print(f"  action_mean: {stats['action_mean']}")
    print(f"  action_std:  {stats['action_std']}")
    print(f"  qpos_mean:   {stats['qpos_mean']}")

    os.makedirs(args.ckpt_dir, exist_ok=True)

    # ── Datasets & DataLoaders ─────────────────────────────────
    # EpisodicDataset expects (episode_ids, dataset_dir, camera_names, norm_stats)
    data_dir     = args.data_dir
    camera_names = args.camera_names

    train_indices = list(range(len(train_files)))
    val_indices   = list(range(len(train_files), len(all_files)))

    train_ds = EpisodicDataset(train_indices, data_dir, camera_names, stats)
    val_ds   = EpisodicDataset(val_indices,   data_dir, camera_names, stats)

    # num_workers=0 on MPS avoids multiprocessing issues on macOS
    nw = 0 if str(device) == "mps" else min(4, os.cpu_count() or 1)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=nw,
        pin_memory=(str(device) == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=(str(device) == "cuda"),
        drop_last=False,
    )

    # ── Build policy ───────────────────────────────────────────
    policy_config = {
        "lr":              args.lr,
        "device":          str(device),
        "num_queries":     args.chunk_size,
        "kl_weight":       args.kl_weight,
        "hidden_dim":      args.hidden_dim,
        "dim_feedforward": args.dim_feedforward,
        "lr_backbone":     args.lr_backbone,
        "backbone":        args.backbone,
        "enc_layers":      args.enc_layers,
        "dec_layers":      args.dec_layers,
        "nheads":          args.nheads,
        "policy_class":    "ACT",
        "temporal_agg":    False,
        "camera_names":    camera_names,
        "state_dim":       args.state_dim,
        "action_dim":      args.action_dim,
    }

    # Shaka-Labs ACTPolicy builds its own optimizer internally
    # Must clear sys.argv because DETR calls argparse internally
    saved_argv = sys.argv[:]
    sys.argv = sys.argv[:1]
    policy    = ACTPolicy(policy_config)
    sys.argv = saved_argv
    
    policy.to(device)
    optimizer = policy.configure_optimizers()

    # ── AMP scaler (CUDA only) ─────────────────────────────────
    use_amp = (str(device) == "cuda")
    scaler  = torch.cuda.amp.GradScaler() if use_amp else None

    # ── Checkpoint paths ───────────────────────────────────────
    best_ckpt = os.path.join(args.ckpt_dir, "policy_best.ckpt")
    last_ckpt = os.path.join(args.ckpt_dir, "policy_last.ckpt")

    # Also save stats inside checkpoint so evaluate_policy.py
    # doesn't need a separate dataset_stats.pkl
    def save_ckpt(path):
        torch.save(
            {
                "model":         policy.state_dict(),
                "optimizer":     optimizer.state_dict(),
                "epoch":         epoch,
                "best_val_loss": best_val_loss,
                "stats":         stats,
                "policy_config": policy_config,
            },
            path,
        )
        # Also write stats as pkl for backwards compat with evaluate_policy.py
        pkl_path = os.path.join(args.ckpt_dir, "dataset_stats.pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump(stats, f)

    # ── History ────────────────────────────────────────────────
    history = {"train_loss": [], "val_loss": [], "train_kl": [], "train_recon": []}
    best_val_loss = float("inf")

    print(f"\nStarting training for {args.epochs} epochs …")
    print(f"Batch size: {args.batch_size}  |  chunk_size: {args.chunk_size}")
    print(f"lr: {args.lr}  |  kl_weight: {args.kl_weight}  |  hidden_dim: {args.hidden_dim}")
    print(f"Cameras: {camera_names}  |  state_dim: {args.state_dim}  |  action_dim: {args.action_dim}")
    print()
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):

        # ── TRAIN ─────────────────────────────────────────────
        policy.train()
        train_losses  = []
        train_kls     = []
        train_recons  = []

        loader_iter = tqdm(train_loader, leave=False, desc=f"E{epoch}") \
                      if HAS_TQDM else train_loader

        for batch in loader_iter:
            optimizer.zero_grad()

            if use_amp:
                with torch.cuda.amp.autocast():
                    loss_dict = forward_pass(batch, policy, device)
                    loss = loss_dict["loss"]
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss_dict = forward_pass(batch, policy, device)
                loss = loss_dict["loss"]
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()

            train_losses.append(loss.item())
            if "l1" in loss_dict:
                train_recons.append(loss_dict["l1"].item())
            if "kl" in loss_dict:
                train_kls.append(loss_dict["kl"].item())

        # ── VALIDATE ──────────────────────────────────────────
        policy.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                loss_dict = forward_pass(batch, policy, device)
                val_losses.append(loss_dict["loss"].item())

        avg_train = float(np.mean(train_losses))
        avg_val   = float(np.mean(val_losses))
        avg_kl    = float(np.mean(train_kls))    if train_kls    else 0.0
        avg_recon = float(np.mean(train_recons)) if train_recons else avg_train

        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)
        history["train_kl"].append(avg_kl)
        history["train_recon"].append(avg_recon)

        # ── Save best checkpoint ───────────────────────────────
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            save_ckpt(best_ckpt)

        # ── Log ───────────────────────────────────────────────
        if epoch % args.log_every == 0 or epoch == 1 or epoch == args.epochs:
            elapsed = time.time() - t0
            eta_s   = elapsed / epoch * (args.epochs - epoch)
            eta_str = f"{eta_s/60:.0f}m" if eta_s < 3600 else f"{eta_s/3600:.1f}h"
            print(
                f"  epoch {epoch:5d}/{args.epochs}"
                f"  train={avg_train:.4f}"
                f"  val={avg_val:.4f}"
                f"  recon={avg_recon:.4f}"
                f"  kl={avg_kl:.4f}"
                f"  best_val={best_val_loss:.4f}"
                f"  ETA={eta_str}"
            )

        # ── Periodic Checkpoint & Plot ────────────────────────
        if epoch % 25 == 0:
            save_ckpt(last_ckpt)
            if HAS_MPL:
                _plot_losses(history, args.ckpt_dir)

    # ── Final checkpoint ──────────────────────────────────────
    save_ckpt(last_ckpt)
    print(f"\nTraining complete. Best val loss: {best_val_loss:.5f}")
    print(f"  Best checkpoint : {best_ckpt}")
    print(f"  Last checkpoint : {last_ckpt}")

    # ── Loss curves ───────────────────────────────────────────
    if HAS_MPL:
        _plot_losses(history, args.ckpt_dir)

    return history


def _plot_losses(history: dict, ckpt_dir: str):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"],   label="val")
    axes[0].set_title("Total loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].set_yscale("log")

    axes[1].plot(epochs, history["train_recon"], color="steelblue")
    axes[1].set_title("Reconstruction loss (train)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_yscale("log")

    axes[2].plot(epochs, history["train_kl"], color="darkorange")
    axes[2].set_title("KL loss (train)")
    axes[2].set_xlabel("Epoch")

    fig.tight_layout()
    out = os.path.join(ckpt_dir, "training_curves.png")
    fig.savefig(out, dpi=120)
    print(f"  Loss curves     : {out}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Train ACT policy locally (M1 Mac / CUDA / CPU)"
    )

    # Data
    p.add_argument("--data-dir",     type=str, default="data/sim_pick_and_place")
    p.add_argument("--ckpt-dir",     type=str, default="checkpoints/sim_pick_and_place")
    p.add_argument("--camera-names", nargs="+",
                   default=["top", "front", "side"],
                   help="Must match camera names in HDF5 files")

    # Architecture
    p.add_argument("--state-dim",       type=int,   default=8,
                   help="qpos dimension (7 arm joints + 1 gripper)")
    p.add_argument("--action-dim",      type=int,   default=4,
                   help="action dimension (dx,dy,dz,gripper)")
    p.add_argument("--chunk-size",      type=int,   default=50,
                   help="Number of future actions to predict (num_queries)")
    p.add_argument("--hidden-dim",      type=int,   default=512)
    p.add_argument("--dim-feedforward", type=int,   default=3200)
    p.add_argument("--enc-layers",      type=int,   default=4)
    p.add_argument("--dec-layers",      type=int,   default=7)
    p.add_argument("--nheads",          type=int,   default=8)
    p.add_argument("--backbone",        type=str,   default="resnet18",
                   choices=["resnet18", "resnet34", "resnet50"])

    # Training
    p.add_argument("--epochs",      type=int,   default=1000)
    p.add_argument("--batch-size",  type=int,   default=8,
                   help="Reduce to 4 or 2 if MPS runs out of memory")
    p.add_argument("--lr",          type=float, default=1e-5,
                   help="Learning rate — do not increase above 1e-4")
    p.add_argument("--lr-backbone", type=float, default=1e-5)
    p.add_argument("--kl-weight",   type=float, default=10.0,
                   help="β in CVAE loss = L_recon + β * L_KL")
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--log-every",   type=int,   default=50,
                   help="Print loss every N epochs")

    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()