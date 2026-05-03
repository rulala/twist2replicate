# TWIST2 Reproduction Workspace

This repository is a clean workspace for reproducing:

- Paper: `TWIST2: Scalable, Portable, and Holistic Humanoid Data Collection System`
- arXiv: `2511.02832`
- Project page: <https://yanjieze.com/TWIST2/>
- Official code: <https://github.com/amazon-far/TWIST2>

## Current status

The official TWIST2 repository has been inspected locally in `upstream/TWIST2` and is intentionally ignored by git in this repo so we can keep our own work clean.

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

## What this repo will contain

This repo is meant to hold:

- reproduction notes
- environment/setup scripts
- patches or fixes we make while reproducing
- our own documentation and experiments

See [docs/twist2-reproduction.md](/Users/rulaawad/Documents/New%20project/docs/twist2-reproduction.md) for the concrete plan.

## GitHub later

Yes, we can push this to your GitHub later. I have not configured any remote and I have not pushed anything.
