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


def img_stats(image_path: Path) -> np.ndarray:
    image = Image.open(image_path).convert("RGB").resize((32, 18))
    arr = np.asarray(image, dtype=np.float64) / 255.0
    return np.concatenate([arr.mean(axis=(0, 1)), arr.std(axis=(0, 1))])


def feature_vector(frame: dict, episode_dir: Path) -> np.ndarray:
    left = img_stats(episode_dir / frame["rgb_left"])
    right = img_stats(episode_dir / frame["rgb_right"])
    state_body = np.asarray(frame["state_body"], dtype=np.float64)
    state_hand_left = np.asarray(frame["state_hand_left"], dtype=np.float64)
    state_hand_right = np.asarray(frame["state_hand_right"], dtype=np.float64)
    state_neck = np.asarray(frame["state_neck"], dtype=np.float64)
    return np.concatenate([state_body, state_hand_left, state_hand_right, state_neck, left, right])


def target_vector(frame: dict) -> np.ndarray:
    action_body = np.asarray(frame["action_body"], dtype=np.float64)
    action_hand_left = np.asarray(frame["action_hand_left"], dtype=np.float64)
    action_hand_right = np.asarray(frame["action_hand_right"], dtype=np.float64)
    action_neck = np.asarray(frame["action_neck"], dtype=np.float64)
    return np.concatenate([action_body, action_hand_left, action_hand_right, action_neck])


def build_dataset(dataset_root: Path) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, int]]:
    episodes = sorted([path for path in dataset_root.iterdir() if path.is_dir() and path.name.startswith("episode_")])
    features = []
    targets = []
    episode_ids = []
    frame_counts: dict[str, int] = {}
    for episode_dir in episodes:
        frames = load_episode(episode_dir)
        frame_counts[episode_dir.name] = len(frames)
        for frame in frames:
            features.append(feature_vector(frame, episode_dir))
            targets.append(target_vector(frame))
            episode_ids.append(episode_dir.name)
    return np.vstack(features), np.vstack(targets), episode_ids, frame_counts


def fit_ridge_regression(x: np.ndarray, y: np.ndarray, reg: float) -> np.ndarray:
    ones = np.ones((x.shape[0], 1), dtype=np.float64)
    x_aug = np.hstack([x, ones])
    eye = np.eye(x_aug.shape[1], dtype=np.float64)
    eye[-1, -1] = 0.0
    return np.linalg.solve(x_aug.T @ x_aug + reg * eye, x_aug.T @ y)


def predict(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    ones = np.ones((x.shape[0], 1), dtype=np.float64)
    return np.hstack([x, ones]) @ weights


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mse": mse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "body_mse": mse(y_true[:, :35], y_pred[:, :35]),
        "body_mae": mae(y_true[:, :35], y_pred[:, :35]),
        "hand_left_mse": mse(y_true[:, 35:42], y_pred[:, 35:42]),
        "hand_right_mse": mse(y_true[:, 42:49], y_pred[:, 42:49]),
        "neck_mse": mse(y_true[:, 49:51], y_pred[:, 49:51]),
    }


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def rollout_preview(
    dataset_root: Path,
    episode_name: str,
    weights: np.ndarray,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    horizon: int = 20,
) -> dict:
    episode_dir = dataset_root / episode_name
    frames = load_episode(episode_dir)
    preview = []
    for frame in frames[:horizon]:
        x = feature_vector(frame, episode_dir)
        x_norm = (x - x_mean) / x_std
        y_pred = predict(x_norm[None, :], weights)[0] * y_std + y_mean
        y_true = target_vector(frame)
        preview.append(
            {
                "idx": frame["idx"],
                "body_mae": float(np.mean(np.abs(y_true[:35] - y_pred[:35]))),
                "hand_left_mae": float(np.mean(np.abs(y_true[35:42] - y_pred[35:42]))),
                "hand_right_mae": float(np.mean(np.abs(y_true[42:49] - y_pred[42:49]))),
                "neck_mae": float(np.mean(np.abs(y_true[49:51] - y_pred[49:51]))),
            }
        )
    return {
        "episode": episode_name,
        "num_steps": len(preview),
        "steps": preview,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a baseline policy on real TWIST teleop episodes.")
    parser.add_argument(
        "--dataset-root",
        default="real_data/1022_charlie_pick_brick",
        help="Path to extracted TWIST-format task folder.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/real_twist_pick_brick_policy",
        help="Directory for model and reports.",
    )
    parser.add_argument("--reg", type=float, default=1e-3, help="Ridge regularization strength.")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    x, y, episode_ids, frame_counts = build_dataset(dataset_root)
    unique_episodes = sorted(set(episode_ids))
    split_idx = max(1, len(unique_episodes) - 1)
    train_episodes = set(unique_episodes[:split_idx])
    val_episodes = set(unique_episodes[split_idx:])

    train_mask = np.array([episode_id in train_episodes for episode_id in episode_ids], dtype=bool)
    val_mask = np.array([episode_id in val_episodes for episode_id in episode_ids], dtype=bool)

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
        "episodes": frame_counts,
        "num_samples": int(x.shape[0]),
        "feature_dim": int(x.shape[1]),
        "target_dim": int(y.shape[1]),
        "train_episodes": sorted(train_episodes),
        "val_episodes": sorted(val_episodes),
        "train_samples": int(x_train.shape[0]),
        "val_samples": int(x_val.shape[0]),
        "train_metrics": metrics(y_train, train_pred),
        "val_metrics": metrics(y_val, val_pred),
    }

    preview = {
        "first_val_target": y_val[0].round(6).tolist(),
        "first_val_prediction": val_pred[0].round(6).tolist(),
    }
    rollout = rollout_preview(dataset_root, sorted(val_episodes)[0], weights, x_mean, x_std, y_mean, y_std)

    save_json(output_dir / "report.json", report)
    save_json(output_dir / "prediction_preview.json", preview)
    save_json(output_dir / "rollout_preview.json", rollout)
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
