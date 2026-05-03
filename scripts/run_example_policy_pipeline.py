#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def load_episode(episode_dir: Path) -> list[dict]:
    with (episode_dir / "data.json").open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload["data"]


def image_features(image_path: Path) -> np.ndarray:
    image = Image.open(image_path).convert("RGB").resize((32, 18))
    arr = np.asarray(image, dtype=np.float64) / 255.0
    return np.concatenate([arr.mean(axis=(0, 1)), arr.std(axis=(0, 1))])


def frame_features(frame: dict, episode_dir: Path) -> np.ndarray:
    state_body = np.asarray(frame["state_body"], dtype=np.float64)
    state_hand_left = np.asarray(frame["state_hand_left"], dtype=np.float64)
    state_hand_right = np.asarray(frame["state_hand_right"], dtype=np.float64)
    state_neck = np.asarray(frame["state_neck"], dtype=np.float64)
    img_feat = image_features(episode_dir / frame["rgb"])
    return np.concatenate([state_body, state_hand_left, state_hand_right, state_neck, img_feat])


def frame_target(frame: dict) -> np.ndarray:
    action_body = np.asarray(frame["action_body"], dtype=np.float64)
    action_hand_left = np.asarray(frame["action_hand_left"], dtype=np.float64)
    action_hand_right = np.asarray(frame["action_hand_right"], dtype=np.float64)
    action_neck = np.asarray(frame["action_neck"], dtype=np.float64)
    return np.concatenate([action_body, action_hand_left, action_hand_right, action_neck])


def build_dataset(dataset_root: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    episodes = sorted([path for path in dataset_root.iterdir() if path.is_dir() and path.name.startswith("episode_")])
    features = []
    targets = []
    episode_ids = []
    for episode_dir in episodes:
        frames = load_episode(episode_dir)
        for frame in frames[:-1]:
            features.append(frame_features(frame, episode_dir))
            targets.append(frame_target(frame))
            episode_ids.append(episode_dir.name)
    return np.vstack(features), np.vstack(targets), episode_ids


def fit_ridge_regression(x: np.ndarray, y: np.ndarray, reg: float) -> np.ndarray:
    ones = np.ones((x.shape[0], 1), dtype=np.float64)
    x_aug = np.hstack([x, ones])
    eye = np.eye(x_aug.shape[1], dtype=np.float64)
    eye[-1, -1] = 0.0
    return np.linalg.solve(x_aug.T @ x_aug + reg * eye, x_aug.T @ y)


def predict(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    ones = np.ones((x.shape[0], 1), dtype=np.float64)
    x_aug = np.hstack([x, ones])
    return x_aug @ weights


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    diff = y_true - y_pred
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(np.abs(diff)))
    body_mse = float(np.mean((y_true[:, :35] - y_pred[:, :35]) ** 2))
    body_mae = float(np.mean(np.abs(y_true[:, :35] - y_pred[:, :35])))
    return {
        "mse": mse,
        "mae": mae,
        "body_mse": body_mse,
        "body_mae": body_mae,
    }


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a baseline TWIST2 example policy pipeline.")
    parser.add_argument("--dataset-root", default="data/twist2_example_dataset", help="TWIST-format dataset root.")
    parser.add_argument("--output-dir", default="outputs/twist2_example_pipeline", help="Directory for outputs.")
    parser.add_argument("--reg", type=float, default=1e-3, help="Ridge regularization strength.")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    x, y, episode_ids = build_dataset(dataset_root)
    unique_episodes = sorted(set(episode_ids))
    split_idx = max(1, int(round(len(unique_episodes) * 0.75)))
    train_episodes = set(unique_episodes[:split_idx])
    train_mask = np.array([episode_id in train_episodes for episode_id in episode_ids], dtype=bool)
    val_mask = ~train_mask
    if not np.any(val_mask):
        val_mask[-1] = True
        train_mask[-1] = False

    x_train = x[train_mask]
    y_train = y[train_mask]
    x_val = x[val_mask]
    y_val = y[val_mask]

    x_mean = x_train.mean(axis=0)
    x_std = x_train.std(axis=0)
    x_std[x_std < 1e-6] = 1.0
    y_mean = y_train.mean(axis=0)
    y_std = y_train.std(axis=0)
    y_std[y_std < 1e-6] = 1.0

    x_train_norm = (x_train - x_mean) / x_std
    x_val_norm = (x_val - x_mean) / x_std
    y_train_norm = (y_train - y_mean) / y_std

    weights = fit_ridge_regression(x_train_norm, y_train_norm, args.reg)
    train_pred = predict(x_train_norm, weights) * y_std + y_mean
    val_pred = predict(x_val_norm, weights) * y_std + y_mean

    report = {
        "dataset_root": str(dataset_root),
        "num_samples": int(x.shape[0]),
        "feature_dim": int(x.shape[1]),
        "target_dim": int(y.shape[1]),
        "train_episodes": sorted(train_episodes),
        "val_episodes": sorted(set(unique_episodes) - train_episodes),
        "train_samples": int(x_train.shape[0]),
        "val_samples": int(x_val.shape[0]),
        "train_metrics": metrics(y_train, train_pred),
        "val_metrics": metrics(y_val, val_pred),
    }

    save_json(output_dir / "report.json", report)
    save_json(
        output_dir / "preview.json",
        {
            "first_val_target": y_val[0].round(6).tolist(),
            "first_val_prediction": val_pred[0].round(6).tolist(),
        },
    )
    np.savez(
        output_dir / "baseline_model.npz",
        weights=weights,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
