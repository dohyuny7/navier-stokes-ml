"""
ml_init.py — ML-Accelerated Flow State Initialization (PCA-compressed)

Predicts the FULL flow state (u, v, p) — not just pressure.
The velocity fields (u, v) are O(1) and dominate solver iteration cost.
Pressure alone is O(0.001) in the cavity, so p-only init gives no speedup.

Architecture:
    1. Concatenate (u, v, p) into a single state vector per Re
    2. PCA on training states → ~20-30 components capture 99%+ variance
    3. Small MLP: Re → PCA coefficients
    4. Inference: predict coefficients → PCA reconstruct → split into u, v, p

Usage:
    python ml_init.py --train --data ./ml_data
    python ml_init.py --predict --Re 750
"""

import argparse
import os
import sys
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(__file__))

MODEL_PATH = "./ml_model.pt"


# ==================================================================
# Network
# ==================================================================
class FlowNetPCA(nn.Module):
    """MLP: Re (scalar) → PCA coefficients for combined (u, v, p) state."""

    def __init__(self, n_components=30, hidden=64):
        super().__init__()
        self.n_components = n_components

        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_components),
        )

        # Normalization
        self.register_buffer('re_mean', torch.tensor(0.0))
        self.register_buffer('re_std', torch.tensor(1.0))

        # PCA basis
        self.register_buffer('pca_components', torch.zeros(n_components, 1))
        self.register_buffer('pca_mean', torch.zeros(1))
        self.register_buffer('coeff_mean', torch.zeros(n_components))
        self.register_buffer('coeff_std', torch.ones(n_components))

        # Field layout info (set during training)
        self.register_buffer('field_sizes', torch.zeros(3, dtype=torch.long))
        self.Nx = 128
        self.Ny = 128

    def forward(self, re_normalized):
        return self.net(re_normalized)

    def reconstruct(self, coeffs_normalized):
        """PCA coefficients → full state vector (u, v, p concatenated)."""
        coeffs = coeffs_normalized * self.coeff_std + self.coeff_mean
        return coeffs @ self.pca_components + self.pca_mean


# ==================================================================
# Dataset
# ==================================================================
class FlowStateDataset(Dataset):
    def __init__(self, re_arr, coeffs, re_mean, re_std, coeff_mean, coeff_std):
        self.re_arr = re_arr.astype(np.float32)
        self.coeffs = coeffs.astype(np.float32)
        self.re_mean = re_mean
        self.re_std = re_std
        self.coeff_mean = coeff_mean
        self.coeff_std = coeff_std

    def __len__(self):
        return len(self.re_arr)

    def __getitem__(self, idx):
        re_norm = (self.re_arr[idx] - self.re_mean) / self.re_std
        c_norm = (self.coeffs[idx] - self.coeff_mean) / self.coeff_std
        return torch.tensor([re_norm]), torch.tensor(c_norm)


# ==================================================================
# State vector packing/unpacking
# ==================================================================
def pack_state(u, v, p):
    """Concatenate (u, v, p) into a single flat vector."""
    return np.concatenate([u.ravel(), v.ravel(), p.ravel()])


def unpack_state(state_vec, Nx, Ny):
    """Split flat state vector back into (u, v, p) arrays."""
    nu = Ny * (Nx + 1)
    nv = (Ny + 1) * Nx
    np_ = Ny * Nx

    u = state_vec[:nu].reshape(Ny, Nx + 1)
    v = state_vec[nu:nu+nv].reshape(Ny + 1, Nx)
    p = state_vec[nu+nv:nu+nv+np_].reshape(Ny, Nx)
    return u, v, p


# ==================================================================
# PCA
# ==================================================================
def compute_pca(fields, n_components=30, variance_target=0.999):
    """PCA on state vectors. Returns (components, mean, coeffs, var_explained, n_kept)."""
    mean_field = fields.mean(axis=0)
    centered = fields - mean_field

    U, S, Vt = np.linalg.svd(centered, full_matrices=False)

    var_explained = S**2 / np.sum(S**2)
    cumvar = np.cumsum(var_explained)

    n_keep = min(n_components, np.searchsorted(cumvar, variance_target) + 1)
    n_keep = max(n_keep, 5)

    components = Vt[:n_keep]
    coeffs = centered @ components.T

    print(f"  PCA: {n_keep} components explain {cumvar[n_keep-1]*100:.2f}% variance")
    print(f"  State vector size: {fields.shape[1]} "
          f"(u:{Ny*(Nx+1)} + v:{(Ny+1)*Nx} + p:{Ny*Nx})"
          if 'Nx' in dir() else f"  State vector size: {fields.shape[1]}")

    return components, mean_field, coeffs, var_explained[:n_keep], n_keep


# Need grid size for print statement — set globally during training
Nx, Ny = 128, 128


# ==================================================================
# Training
# ==================================================================
def train_model(data_dir, epochs=3000, lr=1e-3, hidden=64,
                n_components=30, batch_size=16, val_frac=0.2,
                patience=300, save_path=MODEL_PATH):
    """Train FlowNetPCA on combined (u, v, p) state vectors."""
    global Nx, Ny

    # --- Load all data ---
    re_values = np.load(os.path.join(data_dir, 're_values.npy'))

    # Load first sample to get dimensions
    Re0 = int(re_values[0])
    u0 = np.load(os.path.join(data_dir, f"Re{Re0:05d}_u.npy"))
    v0 = np.load(os.path.join(data_dir, f"Re{Re0:05d}_v.npy"))
    p0 = np.load(os.path.join(data_dir, f"Re{Re0:05d}.npy"))
    Ny, Nx_plus1 = u0.shape
    Nx = Nx_plus1 - 1

    nu_size = u0.size    # Ny * (Nx+1)
    nv_size = v0.size    # (Ny+1) * Nx
    np_size = p0.size    # Ny * Nx
    state_size = nu_size + nv_size + np_size

    print(f"\n  Loading {len(re_values)} flow states...")
    print(f"  Grid: {Nx}x{Ny}")
    print(f"  State vector: u({u0.shape}) + v({v0.shape}) + p({p0.shape}) "
          f"= {state_size} values")

    states = []
    for Re in re_values:
        Re_int = int(Re)
        u = np.load(os.path.join(data_dir, f"Re{Re_int:05d}_u.npy")).astype(np.float32)
        v = np.load(os.path.join(data_dir, f"Re{Re_int:05d}_v.npy")).astype(np.float32)
        p = np.load(os.path.join(data_dir, f"Re{Re_int:05d}.npy")).astype(np.float32)
        states.append(pack_state(u, v, p))

    states = np.stack(states)  # (N_samples, state_size)

    # --- Train/val split ---
    n = len(re_values)
    all_idx = np.arange(n)
    step = max(1, int(1.0 / val_frac))
    val_idx = all_idx[::step]
    train_idx = np.setdiff1d(all_idx, val_idx)

    train_re = re_values[train_idx]
    val_re = re_values[val_idx]

    # --- PCA on training states only ---
    print(f"\n  Computing PCA on {len(train_idx)} training states...")
    components, mean_state, train_coeffs_all, var_expl, n_keep = compute_pca(
        states[train_idx], n_components=n_components)

    # Project all states onto PCA basis
    all_coeffs = (states - mean_state) @ components.T
    train_coeffs = all_coeffs[train_idx]
    val_coeffs = all_coeffs[val_idx]

    # --- Normalization ---
    re_mean = float(re_values.mean())
    re_std = float(re_values.std())
    coeff_mean = train_coeffs.mean(axis=0)
    coeff_std = train_coeffs.std(axis=0)
    coeff_std[coeff_std < 1e-10] = 1.0

    # --- Datasets ---
    train_set = FlowStateDataset(train_re, train_coeffs, re_mean, re_std,
                                  coeff_mean, coeff_std)
    val_set = FlowStateDataset(val_re, val_coeffs, re_mean, re_std,
                                coeff_mean, coeff_std)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=len(val_set))

    # --- Model ---
    model = FlowNetPCA(n_components=n_keep, hidden=hidden)
    model.Nx = Nx
    model.Ny = Ny
    model.re_mean = torch.tensor(re_mean)
    model.re_std = torch.tensor(re_std)
    model.pca_components = torch.tensor(components, dtype=torch.float32)
    model.pca_mean = torch.tensor(mean_state, dtype=torch.float32)
    model.coeff_mean = torch.tensor(coeff_mean, dtype=torch.float32)
    model.coeff_std = torch.tensor(coeff_std, dtype=torch.float32)
    model.field_sizes = torch.tensor([nu_size, nv_size, np_size], dtype=torch.long)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Training FlowNetPCA")
    print(f"  PCA components: {n_keep}, Hidden: {hidden}, Params: {n_params:,}")
    print(f"  Train: {len(train_set)}, Val: {len(val_set)}, Device: {device}")
    print(f"  Early stopping patience: {patience}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()

    history = {'train_loss': [], 'val_loss': [], 'epoch': []}
    best_val_loss = float('inf')
    wait = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for re_batch, c_batch in train_loader:
            re_batch = re_batch.to(device)
            c_batch = c_batch.to(device)
            pred = model(re_batch)
            loss = criterion(pred, c_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * re_batch.size(0)

        scheduler.step()
        train_loss /= len(train_set)

        model.eval()
        with torch.no_grad():
            for re_batch, c_batch in val_loader:
                re_batch = re_batch.to(device)
                c_batch = c_batch.to(device)
                pred = model(re_batch)
                val_loss = criterion(pred, c_batch).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            wait = 0
        else:
            wait += 1

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['epoch'].append(epoch)

        if epoch % 200 == 0 or epoch <= 5 or epoch == epochs:
            print(f"    Epoch {epoch:4d}/{epochs} | "
                  f"Train: {train_loss:.6e} | Val: {val_loss:.6e} | "
                  f"Best: {best_val_loss:.6e} | Wait: {wait}")

        if wait >= patience:
            print(f"    Early stopping at epoch {epoch}")
            break

    model.load_state_dict(torch.load(save_path, weights_only=True))
    model.eval()

    hist_path = save_path.replace('.pt', '_history.npz')
    np.savez(hist_path,
             epoch=history['epoch'],
             train_loss=history['train_loss'],
             val_loss=history['val_loss'],
             train_re=train_re,
             val_re=val_re)

    print(f"\n  Model saved to {save_path}")
    print(f"  History saved to {hist_path}")
    print(f"  Best val loss: {best_val_loss:.6e}")

    return model, history


# ==================================================================
# Inference
# ==================================================================
def load_model(path=MODEL_PATH, device=None):
    """Load a trained FlowNetPCA."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    state = torch.load(path, map_location=device, weights_only=True)

    n_components = state['net.4.weight'].shape[0]
    hidden = state['net.0.weight'].shape[0]
    n_state = state['pca_mean'].shape[0]

    model = FlowNetPCA(n_components=n_components, hidden=hidden)

    # Resize buffers to match checkpoint
    model.pca_components = torch.zeros(n_components, n_state)
    model.pca_mean = torch.zeros(n_state)
    model.coeff_mean = torch.zeros(n_components)
    model.coeff_std = torch.ones(n_components)
    model.field_sizes = torch.zeros(3, dtype=torch.long)

    model.load_state_dict(state)

    # Infer grid size from field_sizes: u = Ny*(Nx+1), p = Ny*Nx
    # field_sizes = [nu_size, nv_size, np_size]
    np_size = model.field_sizes[2].item()
    Nx = Ny = int(np.sqrt(np_size))
    model.Nx = Nx
    model.Ny = Ny

    model = model.to(device)
    model.eval()
    return model


def predict_state(model, Re):
    """
    Predict full flow state (u, v, p) for a given Re.

    Returns: (u, v, p) numpy arrays with correct shapes.
    """
    device = next(model.parameters()).device

    re_norm = (Re - model.re_mean.item()) / model.re_std.item()
    re_tensor = torch.tensor([[re_norm]], dtype=torch.float32, device=device)

    with torch.no_grad():
        coeffs_norm = model(re_tensor)
        state_flat = model.reconstruct(coeffs_norm).cpu().numpy().ravel()

    Nx, Ny = model.Nx, model.Ny
    return unpack_state(state_flat, Nx, Ny)


def predict_pressure(model, Re):
    """Backward-compatible: predict only pressure field."""
    _, _, p = predict_state(model, Re)
    return p


# ==================================================================
# CLI
# ==================================================================
def main():
    parser = argparse.ArgumentParser(description="ML Flow State Initialization (PCA)")
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--predict', action='store_true')
    parser.add_argument('--data', type=str, default='./ml_data')
    parser.add_argument('--model', type=str, default=MODEL_PATH)
    parser.add_argument('--Re', type=float, default=750)
    parser.add_argument('--epochs', type=int, default=3000)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--n_components', type=int, default=30)
    parser.add_argument('--patience', type=int, default=300)
    args = parser.parse_args()

    if args.train:
        train_model(args.data, epochs=args.epochs, hidden=args.hidden,
                    n_components=args.n_components, patience=args.patience,
                    save_path=args.model)

    if args.predict:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        model = load_model(args.model)
        u_pred, v_pred, p_pred = predict_state(model, args.Re)

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        im0 = axes[0].contourf(p_pred, levels=30, cmap='RdBu_r')
        plt.colorbar(im0, ax=axes[0])
        axes[0].set_title(f'Pressure (Re={args.Re})')
        axes[0].set_aspect('equal')

        speed = np.sqrt(
            (0.5*(u_pred[:, :-1]+u_pred[:, 1:]))**2 +
            (0.5*(v_pred[:-1, :]+v_pred[1:, :]))**2
        )
        im1 = axes[1].contourf(speed, levels=30, cmap='coolwarm')
        plt.colorbar(im1, ax=axes[1])
        axes[1].set_title(f'Speed (Re={args.Re})')
        axes[1].set_aspect('equal')

        # u along vertical centerline
        Nx = model.Nx
        u_center = u_pred[:, Nx//2]
        axes[2].plot(u_center, np.linspace(0, 1, len(u_center)), 'b-', lw=1.5)
        axes[2].set_xlabel('u / U_lid'); axes[2].set_ylabel('y / L')
        axes[2].set_title(f'u centerline (Re={args.Re})')
        axes[2].grid(True, alpha=0.3)

        fig.suptitle(f'ML Predicted Flow State — Re={args.Re}', fontweight='bold')
        plt.tight_layout()
        os.makedirs('./results', exist_ok=True)
        plt.savefig('./results/ml_prediction.png', dpi=150)
        plt.close()
        print(f"  Saved: ./results/ml_prediction.png")


if __name__ == "__main__":
    main()