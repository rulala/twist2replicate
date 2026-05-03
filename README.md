# TWIST2 Replication Workspace

This repository is a replication scaffold for:

- Paper: `TWIST2: Scalable, Portable, and Holistic Humanoid Data Collection System`
- arXiv: `2511.02832`
- Project page: <https://yanjieze.com/TWIST2/>
- Original code: <https://github.com/amazon-far/TWIST2>

## Current status

This repository includes a baseline imitation-learning run on a real TWIST teleoperation dataset from Hugging Face: `yjze/1022_charlie_pick_brick`.

The task in this dataset is picking a brick up from the ground, not brick laying or brick placing.

Based on the released code and docs, the paper is only partially reproducible today:

- Reproducible now from the released repo:
  - controller training
  - ONNX export
  - sim2sim verification
  - sim2real deployment support
  - teleoperation and data collection pipeline
- Not fully released in the main repo yet:
  - the paper's high-level visuomotor policy stack is described as coming in a separate repo
- Hardware-gated:
  - Unitree G1
  - PICO 4 Ultra + motion trackers
  - TWIST2 neck hardware

There is also a local environment mismatch right now:

- current machine: macOS arm64
- upstream target: Ubuntu 22.04 style setup with NVIDIA GPU, Isaac Gym, Redis, and optional robot hardware

## What this repo contains

- reproduction notes
- environment/setup scripts
- baseline policy-training experiments
- generated outputs and evaluation reports

See `docs/twist2-reproduction.md`.
