"""
Time-series forecasting models for HPC system metrics prediction.
Implements LSTM-based and lightweight Transformer-based architectures
with leakage-free normalization and causal step-by-step inference.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Tuple, Optional
from torch.utils.data import Dataset, DataLoader


class TimeSeriesDataset(Dataset):
    """Sliding-window dataset for multivariate time series."""

    def __init__(self, data: np.ndarray, window: int = 24, horizon: int = 6):
        self.window = window
        self.horizon = horizon
        self.data = torch.FloatTensor(data)
        self.n_samples = len(data) - window - horizon + 1

    def __len__(self):
        return max(0, self.n_samples)

    def __getitem__(self, idx):
        x = self.data[idx: idx + self.window]
        y = self.data[idx + self.window: idx + self.window + self.horizon]
        return x, y


class LSTMForecaster(nn.Module):
    def __init__(
        self,
        input_dim: int = 5,
        hidden_dim: int = 128,
        num_layers: int = 2,
        output_dim: int = 5,
        horizon: int = 6,
        dropout: float = 0.2,
        semantic_dim: int = 0,
    ):
        super().__init__()
        self.horizon = horizon
        self.output_dim = output_dim

        effective_input = input_dim + semantic_dim
        self.lstm = nn.LSTM(
            effective_input, hidden_dim, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, output_dim * horizon)

    def forward(self, x: torch.Tensor,
                semantic_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        if semantic_emb is not None:
            sem = semantic_emb.unsqueeze(1).expand(-1, x.size(1), -1)
            x = torch.cat([x, sem], dim=-1)
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        return out.view(-1, self.horizon, self.output_dim)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class TransformerForecaster(nn.Module):
    def __init__(
        self,
        input_dim: int = 5,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
        output_dim: int = 5,
        horizon: int = 6,
        dropout: float = 0.1,
        semantic_dim: int = 0,
    ):
        super().__init__()
        self.horizon = horizon
        self.output_dim = output_dim

        effective_input = input_dim + semantic_dim
        self.input_proj = nn.Linear(effective_input, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc = nn.Linear(d_model, output_dim * horizon)

    def forward(self, x: torch.Tensor,
                semantic_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        if semantic_emb is not None:
            sem = semantic_emb.unsqueeze(1).expand(-1, x.size(1), -1)
            x = torch.cat([x, sem], dim=-1)
        x = self.input_proj(x)
        x = self.pos_enc(x)
        x = self.encoder(x)
        out = self.fc(x[:, -1, :])
        return out.view(-1, self.horizon, self.output_dim)


def prepare_data(
    metrics_df: pd.DataFrame,
    feature_cols: list = None,
    window: int = 24,
    horizon: int = 6,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> Tuple[DataLoader, DataLoader, DataLoader, np.ndarray, np.ndarray]:
    if feature_cols is None:
        feature_cols = ["cpu_utilization", "gpu_utilization",
                        "memory_utilization", "power_kw", "temperature_c"]
    data = metrics_df[feature_cols].values.astype(np.float32)

    n = len(data)
    n_train = int(n * train_ratio)
    n_val = int(n * (train_ratio + val_ratio))

    mu = data[:n_train].mean(axis=0)
    sigma = data[:n_train].std(axis=0) + 1e-8
    data_norm = (data - mu) / sigma

    train_ds = TimeSeriesDataset(data_norm[:n_train], window, horizon)
    val_ds = TimeSeriesDataset(data_norm[n_train:n_val], window, horizon)
    test_ds = TimeSeriesDataset(data_norm[n_val:], window, horizon)

    train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=64)
    test_dl = DataLoader(test_ds, batch_size=64)

    return train_dl, val_dl, test_dl, mu, sigma


def train_model(
    model: nn.Module,
    train_dl: DataLoader,
    val_dl: DataLoader,
    epochs: int = 50,
    lr: float = 1e-3,
    device: str = "cpu",
) -> dict:
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5
    )
    criterion = nn.MSELoss()

    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                val_losses.append(criterion(pred, yb).item())

        t_loss = np.mean(train_losses)
        v_loss = np.mean(val_losses) if val_losses else t_loss
        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        scheduler.step(v_loss)

        if v_loss < best_val:
            best_val = v_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= 10:
                break

    model.load_state_dict(best_state)
    return history


def evaluate_model(
    model: nn.Module,
    test_dl: DataLoader,
    mu: np.ndarray,
    sigma: np.ndarray,
    device: str = "cpu",
) -> dict:
    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for xb, yb in test_dl:
            xb = xb.to(device)
            pred = model(xb).cpu().numpy()
            all_pred.append(pred)
            all_true.append(yb.numpy())

    preds = np.concatenate(all_pred) * sigma + mu
    trues = np.concatenate(all_true) * sigma + mu

    mae = np.mean(np.abs(preds - trues), axis=(0, 1))
    rmse = np.sqrt(np.mean((preds - trues) ** 2, axis=(0, 1)))

    return {"mae": mae, "rmse": rmse, "predictions": preds, "ground_truth": trues}


def build_causal_forecast_series(
    eval_metrics_df: pd.DataFrame,
    feature_cols: list,
    mode: str = "lstm",
    model: Optional[nn.Module] = None,
    mu: Optional[np.ndarray] = None,
    sigma: Optional[np.ndarray] = None,
    window: int = 24,
    device: str = "cpu",
) -> dict:
    timestamps = eval_metrics_df["timestamp"].values.astype(np.float64)
    raw = eval_metrics_df[feature_cols].values.astype(np.float32)
    n = len(raw)

    if mode == "none" or n == 0:
        return {}

    if mode == "persistence":
        preds = raw.copy()
    elif mode in ("lstm", "transformer"):
        assert model is not None and mu is not None and sigma is not None
        model.eval()
        norm = (raw - mu) / sigma
        preds = raw.copy()
        if n > window:
            windows = np.stack([norm[i - window : i] for i in range(window, n)], axis=0)
            with torch.no_grad():
                xb = torch.FloatTensor(windows).to(device)
                out = model(xb).cpu().numpy()[:, 0, :]
            preds[window:] = out * sigma + mu
    else:
        raise ValueError(f"Unknown forecast mode: {mode}")

    return {
        "timestamps": timestamps,
        "cpu_util": np.clip(preds[:, 0], 0.0, 1.0),
        "gpu_util": np.clip(preds[:, 1], 0.0, 1.0),
        "power_kw": np.maximum(0.0, preds[:, 3]),
        "temperature_c": preds[:, 4],
    }
