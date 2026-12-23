"""
ml_init.py — ML initialization of the flow state (PCA + MLP)

Predicts the converged (u, v, p) state for a given Re, for use as the solver's
starting point.

    1. Flatten and concatenate (u, v, p) into one state vector per Re
    2. PCA on the training states
    3. Small MLP: Re -> PCA coefficients
    4. Inference: coefficients -> PCA reconstruction -> (u, v, p)

Usage:
    python ml_init.py --data ./ml_data
"""

import argparse
import glob
import os

import numpy as np
import torch
import torch.nn as nn

MODEL_PATH = "./ml_model.pt"


class FlowNetPCA(nn.Module):
    """MLP from Re to PCA coefficients of the (u, v, p) state."""

    def __init__(self, n_components, n_state, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, n_components),
        )
        # Normalization and PCA basis, saved with the weights
        self.register_buffer('re_mean', torch.zeros(1))
        self.register_buffer('re_std', torch.ones(1))
        self.register_buffer('coeff_mean', torch.zeros(n_components))
        self.register_buffer('coeff_std', torch.ones(n_components))
        self.register_buffer('pca_mean', torch.zeros(n_state))
        self.register_buffer('pca_components', torch.zeros(n_components, n_state))

    def forward(self, Re):
        """Normalized PCA coefficients for a (batch, 1) tensor of Re."""
        return self.net((Re - self.re_mean) / self.re_std)

    def predict_state_vector(self, Re):
        coeffs = self(Re) * self.coeff_std + self.coeff_mean
        return coeffs @ self.pca_components + self.pca_mean


# ==================================================================
# State vectors
# ==================================================================
def pack_state(u, v, p):
    return np.concatenate([u.ravel(), v.ravel(), p.ravel()])


def unpack_state(state, N):
    """Split a flat state on an N x N grid back into (u, v, p)."""
    n_face = N * (N + 1)
    return (state[:n_face].reshape(N, N + 1),
            state[n_face:2 * n_face].reshape(N + 1, N),
            state[2 * n_face:].reshape(N, N))


def grid_size(n_state):
    """Invert n_state = 2 N (N+1) + N^2."""
    return int(round((-2 + np.sqrt(4 + 12 * n_state)) / 6))


def load_states(folder):
    """All saved states, sorted by Re: (Re array, state matrix)."""
    files = sorted(glob.glob(os.path.join(folder, 'Re*.npz')))
    if not files:
        raise SystemExit(f"No training data in {folder}. Run generate_data.py.")
    Re = np.array([int(os.path.basename(f)[2:-4]) for f in files], dtype=float)
    states = []
    for f in files:
        with np.load(f) as z:
            states.append(pack_state(z['u'], z['v'], z['p']))
    return Re, np.stack(states)


def split_indices(n):
    """Every fifth case is held out. The first and last Re stay in training,
    so validation measures interpolation."""
    val = np.arange(2, n - 1, 5)
    return np.setdiff1d(np.arange(n), val), val


# ==================================================================
# Training
# ==================================================================
def compute_pca(states, variance_target, max_components):
    mean = states.mean(axis=0)
    _, S, Vt = np.linalg.svd(states - mean, full_matrices=False)
    cumvar = np.cumsum(S**2) / np.sum(S**2)
    n = min(int(np.searchsorted(cumvar, variance_target)) + 1, max_components)
    print(f"  PCA: {n} components hold {cumvar[n-1]*100:.3f}% of the variance")
    return Vt[:n], mean


def train_model(data_dir, epochs=3000, lr=1e-3, hidden=64, max_components=30,
                variance_target=0.99999, batch_size=16, patience=300, seed=0,
                save_path=MODEL_PATH):
    torch.manual_seed(seed)
    Re, states = load_states(data_dir)
    train, val = split_indices(len(Re))
    print(f"  {len(train)} training and {len(val)} validation states, "
          f"{states.shape[1]} values each")

    # The basis and all normalization use the training states only
    components, mean = compute_pca(states[train], variance_target, max_components)
    coeffs = (states - mean) @ components.T
    c_mean, c_std = coeffs[train].mean(axis=0), coeffs[train].std(axis=0)

    model = FlowNetPCA(len(components), states.shape[1], hidden)
    for name, value in dict(re_mean=[Re[train].mean()], re_std=[Re[train].std()],
                            coeff_mean=c_mean, coeff_std=c_std,
                            pca_mean=mean, pca_components=components).items():
        getattr(model, name).copy_(torch.as_tensor(np.asarray(value),
                                                   dtype=torch.float32))

    x = torch.tensor(Re[:, None], dtype=torch.float32)
    y = torch.tensor((coeffs - c_mean) / c_std, dtype=torch.float32)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  {n_params:,} trainable parameters")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.MSELoss()
    history, best, wait = [], float('inf'), 0

    for epoch in range(1, epochs + 1):
        for batch in torch.as_tensor(train)[torch.randperm(len(train))].split(batch_size):
            optimizer.zero_grad()
            loss_fn(model(x[batch]), y[batch]).backward()
            optimizer.step()
        scheduler.step()

        with torch.no_grad():
            pred = model(x)
            train_loss = loss_fn(pred[train], y[train]).item()
            val_loss = loss_fn(pred[val], y[val]).item()
        history.append((train_loss, val_loss))

        if val_loss < best:
            best, wait = val_loss, 0
            torch.save(model.state_dict(), save_path)
        else:
            wait += 1
        if epoch % 500 == 0:
            print(f"    epoch {epoch}: train {train_loss:.2e}, val {val_loss:.2e}")
        if wait >= patience:
            print(f"    early stop at epoch {epoch}")
            break

    train_loss, val_loss = np.array(history).T
    np.savez(history_path(save_path), train_loss=train_loss, val_loss=val_loss,
             train_re=Re[train], val_re=Re[val])
    print(f"  Best validation loss {best:.2e}, saved to {save_path}")


def history_path(model_path):
    return os.path.splitext(model_path)[0] + '_history.npz'


# ==================================================================
# Inference
# ==================================================================
def load_model(path=MODEL_PATH):
    state = torch.load(path, map_location='cpu', weights_only=True)
    n_components, n_state = state['pca_components'].shape
    model = FlowNetPCA(n_components, n_state, hidden=len(state['net.0.weight']))
    model.load_state_dict(state)
    return model.eval()


def predict_state(model, Re):
    """Predicted (u, v, p) arrays for one Re."""
    with torch.no_grad():
        state = model.predict_state_vector(torch.tensor([[float(Re)]]))[0].numpy()
    return unpack_state(state, grid_size(len(state)))


def main():
    parser = argparse.ArgumentParser(description="Train the ML initialization")
    parser.add_argument('--data', default='./ml_data')
    parser.add_argument('--model', default=MODEL_PATH)
    parser.add_argument('--epochs', type=int, default=3000)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--max_components', type=int, default=30)
    parser.add_argument('--patience', type=int, default=300)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    train_model(args.data, epochs=args.epochs, hidden=args.hidden,
                max_components=args.max_components, patience=args.patience,
                seed=args.seed, save_path=args.model)


if __name__ == "__main__":
    main()
