#!/usr/bin/env python3

import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


HAND_DIM = 7
NECK_DIM = 2


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_normalize(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q)
    if norm == 0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / norm


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = quat_normalize(q)
    v_quat = np.array([0.0, v[0], v[1], v[2]], dtype=np.float64)
    return quat_multiply(quat_multiply(quat_conjugate(q), v_quat), q)[1:]


def quat_to_euler(q: np.ndarray) -> tuple[float, float, float]:
    q = quat_normalize(q)
    w, x, y, z = q

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = math.copysign(math.pi / 2, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def yaw_rate(prev_q: np.ndarray, curr_q: np.ndarray, dt: float) -> float:
    _, _, prev_yaw = quat_to_euler(prev_q)
    _, _, curr_yaw = quat_to_euler(curr_q)
    delta = curr_yaw - prev_yaw
    while delta > math.pi:
        delta -= 2 * math.pi
    while delta < -math.pi:
        delta += 2 * math.pi
    return delta / dt


def make_frame_image(local_body_pos: np.ndarray, output_path: Path, width: int = 320, height: int = 180) -> None:
    image = Image.new("RGB", (width, height), (12, 14, 20))
    draw = ImageDraw.Draw(image)

    points = local_body_pos[:, [1, 2]].astype(np.float64)
    points[:, 0] *= -1.0
    x = points[:, 0]
    y = points[:, 1]
    x_min, x_max = -0.6, 0.6
    y_min, y_max = -0.2, 1.0

    def project(px: float, py: float) -> tuple[float, float]:
        nx = (px - x_min) / (x_max - x_min)
        ny = (py - y_min) / (y_max - y_min)
        sx = float(np.clip(nx, 0.0, 1.0) * (width - 1))
        sy = float((1.0 - np.clip(ny, 0.0, 1.0)) * (height - 1))
        return sx, sy

    coords = [project(px, py) for px, py in points]

    for idx, (sx, sy) in enumerate(coords):
        radius = 3 if idx < 6 else 2
        color = (255, 166, 0) if idx < 6 else (112, 197, 255)
        draw.ellipse((sx - radius, sy - radius, sx + radius, sy + radius), fill=color)

    if coords:
        hip = coords[0]
        head = coords[min(1, len(coords) - 1)]
        draw.line((hip, head), fill=(255, 255, 255), width=2)

    image.save(output_path, quality=90)


def compute_state_sequence(root_pos: np.ndarray, root_rot: np.ndarray, dof_pos: np.ndarray, fps: float) -> np.ndarray:
    dt = 1.0 / fps
    num_frames = root_pos.shape[0]
    states = np.zeros((num_frames, 35), dtype=np.float64)

    prev_root_pos = root_pos[0]
    prev_root_rot = root_rot[0]
    for idx in range(num_frames):
        curr_root_pos = root_pos[idx]
        curr_root_rot = root_rot[idx]
        vel_world = (curr_root_pos - prev_root_pos) / dt if idx > 0 else np.zeros(3, dtype=np.float64)
        vel_local = quat_rotate_inverse(curr_root_rot, vel_world)
        roll, pitch, _ = quat_to_euler(curr_root_rot)
        curr_yaw_rate = yaw_rate(prev_root_rot, curr_root_rot, dt) if idx > 0 else 0.0
        states[idx] = np.concatenate(
            [
                vel_local[:2],
                curr_root_pos[2:3],
                np.array([roll, pitch, curr_yaw_rate], dtype=np.float64),
                dof_pos[idx],
            ]
        )
        prev_root_pos = curr_root_pos
        prev_root_rot = curr_root_rot
    return states


def convert_motion_file(input_path: Path, task_dir: Path, episode_idx: int) -> dict:
    with input_path.open("rb") as handle:
        payload = pickle.load(handle)

    fps = float(payload["fps"])
    root_pos = np.asarray(payload["root_pos"], dtype=np.float64)
    root_rot = np.asarray(payload["root_rot"], dtype=np.float64)
    dof_pos = np.asarray(payload["dof_pos"], dtype=np.float64)
    local_body_pos = np.asarray(payload["local_body_pos"], dtype=np.float64)

    episode_dir = task_dir / f"episode_{episode_idx:04d}"
    rgb_dir = episode_dir / "rgb"
    rgb_dir.mkdir(parents=True, exist_ok=True)

    states = compute_state_sequence(root_pos, root_rot, dof_pos, fps)
    zero_hand = [0.0] * HAND_DIM
    zero_neck = [0.0] * NECK_DIM

    frames = []
    for idx in range(states.shape[0]):
        image_name = f"{idx:06d}.jpg"
        make_frame_image(local_body_pos[idx], rgb_dir / image_name)
        action_body = states[min(idx + 1, states.shape[0] - 1)]
        frames.append(
            {
                "idx": idx,
                "rgb": f"rgb/{image_name}",
                "state_body": states[idx].round(6).tolist(),
                "state_hand_left": zero_hand,
                "state_hand_right": zero_hand,
                "state_neck": zero_neck,
                "action_body": action_body.round(6).tolist(),
                "action_hand_left": zero_hand,
                "action_hand_right": zero_hand,
                "action_neck": zero_neck,
                "t_img": int((idx / fps) * 1000),
                "t_state": int((idx / fps) * 1000),
                "t_action": int(((min(idx + 1, states.shape[0] - 1)) / fps) * 1000),
            }
        )

    data = {
        "info": {
            "version": "1.0.0",
            "date": "2026-05-03",
            "author": "OpenAI Codex",
            "image": {
                "width": 320,
                "height": 180,
                "fps": fps,
            },
            "source_motion_file": str(input_path),
        },
        "text": {
            "goal": "Replay a public TWIST2 example motion.",
            "desc": "Converted from TWIST2 example motion files into TWIST Data format for local pipeline development.",
            "steps": "Load example motion, derive 35-d state, generate synthetic RGB skeleton frames, save next-step action targets.",
        },
        "data": frames,
    }

    with (episode_dir / "data.json").open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)

    return {
        "episode_dir": str(episode_dir),
        "frames": len(frames),
        "fps": fps,
        "source": input_path.name,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert TWIST2 public example motions into TWIST Data format.")
    parser.add_argument(
        "--input-dir",
        default="upstream/TWIST2/assets/example_motions",
        help="Directory containing TWIST2 example motion .pkl files.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/twist2_example_dataset",
        help="Output task directory in TWIST Data format.",
    )
    parser.add_argument("--limit", type=int, default=4, help="Number of motion files to convert.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    motion_files = sorted(input_dir.glob("*.pkl"))[: args.limit]
    summary = {"episodes": []}
    for episode_idx, motion_file in enumerate(motion_files):
        summary["episodes"].append(convert_motion_file(motion_file, output_dir, episode_idx))

    summary["num_episodes"] = len(summary["episodes"])
    summary["total_frames"] = int(sum(item["frames"] for item in summary["episodes"]))
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
