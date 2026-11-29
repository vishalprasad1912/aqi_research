import argparse
import csv
import json
import time
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset

from src.models.baselines.gat_lstm import GATLSTM
from src.models.baselines.gcn_lstm import GCNLSTM
from src.evaluation.metrics import compute_all
from src.models.baselines.lstm import LSTMModel
from src.models.model_utils import count_parameters
from src.utils.paths import CONFIG_DIR, MODELS_SAVED_DIR, PROCESSED_DIR, RESULTS_DIR, SPLITS_DIR
from src.utils.seed import set_seed
from src.visualization.model_results_test import plot_loss_curves, plot_test_series

MODELS = {
    "lstm": (LSTMModel, "baselines"),
    "gcn_lstm": (GCNLSTM, "baselines"),
    "gat_lstm": (GATLSTM, "baselines")
}

def load_station_df(station):
    data = np.load(PROCESSED_DIR / "stations_data.npz", allow_pickle=True)
    station_names = data["station_names"]
    station_to_idx = {name: idx for idx, name in enumerate(station_names)}
    all_values = np.stack([data[f"station_{i}"][:, 1:].astype(np.float32) for i in station_names], axis=0)
    all_values = np.transpose(all_values, (1, 0, 2))
    values = data[f"station_{station}"]
    ts = pd.to_datetime(values[:, 0])
    target_idx = station_to_idx[station]
    return ts, target_idx, all_values

def make_windows(all_values, T, H, target_idx, model_type, features_idx=[0, 1]):
    # Non-overlapping (rolling) window
    instances = ((len(all_values) - T - H) // H) + 1
    if model_type == "lstm":
        X = np.stack([all_values[i*H:i*H + T, None, target_idx] for i in range(instances)]) # (instances, T, 1, F)
        Y = np.stack([all_values[i*H + T:i*H + T + H, None, target_idx, features_idx] for i in range(instances)])  # (instances, H, 2)
    else:
        X = np.stack([all_values[i*H:i*H + T] for i in range(instances)]) # (instances, T, N, F)
        Y = np.stack([all_values[i*H + T:i*H + T + H, :, features_idx] for i in range(instances)])  # (instances, H, 2)
    return X, Y

def prepare(config, station, T, H, model_type):
    ts, target_idx, all_values = load_station_df(station)
    instances = ((all_values.shape[0] - T - H) // H) + 1
    tr_instances = int(instances * config["split"]["train"])
    vl_instances = int(instances * config["split"]["val"])

    train_end = (tr_instances - 1) * H + T + H
    train_rows = all_values[: train_end]
    vmin = np.min(train_rows, axis=0)
    vmax = np.max(train_rows, axis=0)
    scale = np.where(vmax - vmin == 0, 1.0, vmax - vmin)
    scaled = (all_values - vmin) / scale

    X, Y = make_windows(scaled, T, H, target_idx, model_type)
    sl = {
        "train": slice(0, tr_instances),
        "val": slice(tr_instances, tr_instances + vl_instances),
        "test": slice(tr_instances + vl_instances, instances)
    }
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    with open(SPLITS_DIR / f"{station}_T{T}_H{H}.json", "w") as f:
        json.dump({k: [s.start, s.stop] for k, s in sl.items()}, f)

    data = {k: (torch.from_numpy(X[s]), torch.from_numpy(Y[s])) for k, s in sl.items()}
    meta = dict(target_idx=target_idx, in_dim=X.shape[-1], num_nodes=X.shape[2], y_min=vmin[target_idx, [0,1]],
                y_scale=scale[target_idx, [0,1]], timestamps=np.asarray(ts), test_start=sl["test"].start)
    return data, meta

# model train and eval
def run_epoch(model, loader, device, optimizer=None, grad_clip=None, target_idx=None):
    train = optimizer is not None
    model.train(train)
    criterion, total_loss, instance_count = nn.MSELoss(), 0.0, 0

    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device) # x-> [B, T, N, F], y-> [B, H, N, 2]

            if isinstance(model, LSTMModel):
                x = x.squeeze(2)
                y = y.squeeze(2)
            else:
                y = y[:, :, target_idx, :]
            batch_pred = model(x)
            batch_loss = criterion(batch_pred, y)
            if train:
                optimizer.zero_grad()
                batch_loss.backward()
                if grad_clip:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total_loss += batch_loss.item() * len(x)
            instance_count += len(x)
    return total_loss / instance_count

@torch.no_grad()
def predict(model, X, device, bs=256):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        # if isinstance(model, LSTMModel):
        #     X = X.squeeze(2)
        out.append(model(X[i:i + bs].to(device)).cpu().numpy())
    return np.concatenate(out)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--station", default=None)
    parser.add_argument("--config", default=str(CONFIG_DIR / "config.yaml"))
    parser.add_argument("--input_steps", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--gcn_layers", type=int, default=None)
    parser.add_argument("--gat_layers", type=int, default=None)
    parser.add_argument("--lstm_layers", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--exp_comment", type=str, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    exp_comment = args.exp_comment
    station = args.station or config["station"]
    T = args.input_steps or config["input_steps"]
    H = args.horizon or config["horizon"]
    tc = config["train"]
    lstm_layers = args.lstm_layers or tc["lstm_layers"]
    gcn_layers = args.gcn_layers or tc["gcn_layers"] if args.model == "gcn_lstm" else 0
    gat_layers = args.gat_layers or tc["gat_layers"] if args.model == "gat_lstm" else 0

    epochs, lr = args.epochs or tc["epochs"], args.lr or tc["lr"]
    seed = args.seed if args.seed is not None else config["seed"]
    dropout = args.dropout if args.dropout != None else config["model"]["dropout"]

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, meta = prepare(config, station, T, H, str(args.model))
    cls, group = MODELS[args.model]

    if args.model == "gcn_lstm":
        model = cls(in_dim=meta["in_dim"], gcn_layers=gcn_layers, lstm_layers=lstm_layers, horizon=H,
                    hidden=config["model"]["hidden"], target_idx=meta["target_idx"], dropout=dropout).to(device)
    elif args.model == "gat_lstm":
        model = cls(in_dim=meta["in_dim"], gat_layers=gat_layers, lstm_layers=lstm_layers, horizon=H,
                    hidden=config["model"]["hidden"], target_idx=meta["target_idx"], dropout=dropout).to(device)
    else:
        model = cls(in_dim=meta["in_dim"], lstm_layers=lstm_layers, horizon=H,
                    hidden=config["model"]["hidden"], dropout=dropout).to(device)

    if args.model == "gcn_lstm":
        print(
            f"{args.model} | {station} | T={T} H={H} | gcn_layers={gcn_layers} | "
            f"lstm_layers={lstm_layers} | params={count_parameters(model):,} | device={device}")
    elif args.model == "gat_lstm":
        print(
            f"{args.model} | {station} | T={T} H={H} | gat_layers={gat_layers} | "
            f"lstm_layers={lstm_layers} | params={count_parameters(model):,} | device={device}")
    else:
        print(
            f"{args.model} | {station} | T={T} H={H} | "
            f"lstm_layers={lstm_layers} | params={count_parameters(model):,} | device={device}")

    train_dl = DataLoader(
        TensorDataset(*data["train"]),
        batch_size=tc["batch_size"],
        shuffle=False,
        num_workers=tc["num_workers"],
        persistent_workers=tc["num_workers"] > 0,
        prefetch_factor=2 if tc["num_workers"] > 0 else None
    )

    val_dl = DataLoader(
        TensorDataset(*data["val"]),
        batch_size=tc["batch_size"],
        shuffle=False,
        num_workers=tc["num_workers"],
        persistent_workers=tc["num_workers"] > 0,
        prefetch_factor=2 if tc["num_workers"] > 0 else None
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=tc["weight_decay"])

    if args.model == "gcn_lstm":
        tag = f"{args.model}_{station}_T{T}_H{H}_gcn_l{gcn_layers}_lstm_l{lstm_layers}_s{seed}"
    elif args.model == "gat_lstm":
        tag = f"{args.model}_{station}_T{T}_H{H}_gat_l{gat_layers}_lstm_l{lstm_layers}_s{seed}"
    else:
        tag = f"{args.model}_{station}_T{T}_H{H}_lstm_l{lstm_layers}_s{seed}"

    checkpoint_dir = MODELS_SAVED_DIR / "checkpoints"
    best_model_path = checkpoint_dir / group / f"{tag}.pt"
    fig_dir = RESULTS_DIR / "figures"

    for p in (checkpoint_dir, best_model_path.parent, RESULTS_DIR / "metrics", RESULTS_DIR / "predictions", RESULTS_DIR / "logs", fig_dir):
        p.mkdir(parents=True, exist_ok=True)

    best_rmse, history, best_epoch, t0 = float("inf"), [], 0, time.time()
    report_val_rmse, report_val_mae, report_val_r2 = 0.0, 0.0, 0.0

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_dl, device, optimizer, tc["grad_clip"], target_idx=meta["target_idx"])
        val_loss = run_epoch(model, val_dl, device, target_idx=meta["target_idx"])
        X_val, Y_val = data["val"]
        pred = predict(model, X_val, device)
        if args.model == "lstm":
            Y_val = Y_val.squeeze(2)
        else:
            Y_val = Y_val[:, :, meta["target_idx"], :]
        # Y_val = Y_val.reshape(-1, 2)
        # pred = pred.reshape(-1, 2)
        Y_val_scaled = (Y_val.cpu().numpy() * meta["y_scale"]) + meta["y_min"]
        pred_val_scaled = (pred * meta["y_scale"]) + meta["y_min"]
        val_metrics = compute_all(Y_val_scaled, pred_val_scaled)

        val_rmse, val_mae, val_r2 = val_metrics["RMSE"], val_metrics["MAE"], val_metrics["R2"]
        history.append({"epoch": epoch, "train_mse_scaled": train_loss, "val_mse_scaled": val_loss,
                        "val_rmse": val_rmse, "val_mae": val_mae})
        print(f"epoch {epoch:3d} | train MSE (scaled) {train_loss:.4f} | val MSE (scaled) {val_loss:.4f}"
              f" | val RMSE {val_rmse:.3f} | val MAE {val_mae:.3f}")
        if val_rmse < best_rmse:
            best_rmse, best_epoch = val_rmse, epoch
            report_val_rmse, report_val_mae, report_val_r2 = val_rmse, val_mae, val_r2
            torch.save(model.state_dict(), best_model_path)
        torch.save(model.state_dict(), checkpoint_dir / f"{tag}_last.pt")

    # test
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    X_test, Y_test = data["test"]
    pred = predict(model, X_test, device)
    if args.model == "lstm":
        Y_test = Y_test.squeeze(2)
    else:
        Y_test = Y_test[:, :, meta["target_idx"], :]
    # Y_test = Y_test.reshape(-1, 2)
    # pred = pred.reshape(-1, 2)
    Y_test_scaled = (Y_test.cpu().numpy() * meta["y_scale"]) + meta["y_min"]
    pred_test_scaled = (pred * meta["y_scale"]) + meta["y_min"]
    metrics = {"overall": compute_all(Y_test_scaled, pred_test_scaled),
               **{f"step_{h + 1}": compute_all(Y_test_scaled[:, h, :], pred_test_scaled[:, h, :]) for h in range(H)},
               ** {f"target_feature_{t + 1}": compute_all(Y_test_scaled[:, :, t], pred_test_scaled[:, :, t]) for t in range(Y_test_scaled.shape[2])}
               }
    print("TEST:", json.dumps(metrics["overall"], indent=2))

    df = pd.DataFrame()
    for h in range(Y_test_scaled.shape[1]):
        df[f"PM2.5_Actual_H{h + 1}"] = Y_test_scaled[:, h, 0]
        df[f"PM2.5_Pred_H{h + 1}"] = pred_test_scaled[:, h, 0]
        df[f"PM10_Actual_H{h + 1}"] = Y_test_scaled[:, h, 1]
        df[f"PM10_Pred_H{h + 1}"] = pred_test_scaled[:, h, 1]
    start = (meta["test_start"] + np.arange(len(X_test)))[:, None] * H
    # df["Time"] = pd.to_datetime(meta["timestamps"][start + T + np.arange(H)])
    # df["Time"] = pd.to_datetime(df["Time"].apply(lambda x: x[0]))
    # df.set_index("Time", inplace=True)
    future_times = meta["timestamps"][start + T + np.arange(H)]
    df["Time"] = pd.to_datetime(future_times[:, 0])
    df.set_index("Time", inplace=True)
    df.to_csv(RESULTS_DIR / "predictions" / f"{tag}.csv", index=True)

    with open(RESULTS_DIR / "metrics" / f"{tag}.json", "w") as f:
        json.dump({"exp_comment": exp_comment, "model": args.model, "station": station, "T": T, "H": H,
                   "gat_layers": gat_layers, "gcn_layers": gcn_layers,
                   "lstm_layers": lstm_layers, "seed": seed, "lr": lr,
                   "best_val_rmse": best_rmse, "test": metrics}, f, indent=2)

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(RESULTS_DIR / "logs" / f"{tag}_history.csv", index=False)

    # plots
    start = (meta["test_start"] + np.arange(len(X_test)))[:, None] * H
    future_times = meta["timestamps"][start + T + np.arange(H)]

    plot_loss_curves(hist_df, fig_dir / f"{tag}_loss.png", best_epoch=best_epoch,
                     title=f"{args.model} - {station}: training vs validation loss")

    plot_test_series(Y_test_scaled, pred_test_scaled, fig_dir / f"{tag}_H{0}_test_series.png", times=future_times[:, 0],
                     horizon_step=0, title=f"{args.model} - {station}: real vs predicted (test set)")

    if H>1:
        plot_test_series(Y_test_scaled, pred_test_scaled, fig_dir / f"{tag}_H{H-1}_test_series.png", times=future_times[:, 0],
                     horizon_step=H-1, title=f"{args.model} - {station}: real vs predicted (test set)")

    log = CONFIG_DIR / "experiment_log.csv"
    new = not log.exists()
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "exp_comment", "model", "station", "T", "H", "lr", "epochs_run", "dropout",
                        "gat_layers", "gcn_layers", "lstm_layers",
                        "val_RMSE", "val_MAE", "val_R2", "test_RMSE", "test_MAE", "test_R2", "minutes"])
        o = metrics["overall"]
        w.writerow([datetime.now().isoformat(timespec="seconds"), exp_comment, args.model, station, T, H, lr,
                    len(history), dropout, gat_layers, gcn_layers, lstm_layers,
                    f"{report_val_rmse:.4f}", f"{report_val_mae:.4f}",
                    f"{report_val_r2:.4f}", f"{o['RMSE']:.4f}",
                    f"{o['MAE']:.4f}", f"{o['R2']:.4f}", f"{(time.time() - t0) / 60:.2f}"])

if __name__ == "__main__":
    main()