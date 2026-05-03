# TWIST2 Reproduction Plan

## Bottom line

We can reproduce a meaningful subset of the paper now, but not the entire paper end to end from the currently released public artifacts alone.

This document separates:

- the paper pipeline
- the released software pipeline
- what we can execute on the current machine
- what needs Linux, GPU, or robot hardware

## What the public release appears to support

From the official `amazon-far/TWIST2` repo:

- low-level TWIST2 controller training via `train.sh`
- model export via `to_onnx.sh`
- offline motion streaming via `run_motion_server.sh`
- simulation verification via `sim2sim.sh`
- teleoperation via `teleop.sh`
- sim2real deployment via `sim2real.sh`
- data recording via `data_record.sh`

Released assets also include:

- example motions under `assets/example_motions`
- controller checkpoints under `assets/ckpts`

## Paper pipeline

The project page presents TWIST2 as a 5-stage pipeline:

1. Build Neck
   The system adds a 2-DoF neck to Unitree G1 so the robot has egocentric active perception.
2. Setup PICO
   A PICO 4 Ultra plus motion trackers stream whole-body human motion and egocentric vision through XRoboToolkit.
3. Train or Deploy Controller
   A low-level whole-body tracking controller is trained with sim2real RL, or a released checkpoint is deployed directly.
4. Teleop and Data Collection
   The operator teleoperates the humanoid and records whole-body loco-manipulation demonstrations.
5. Train or Deploy Autonomy
   A high-level visuomotor policy is trained from TWIST2 data and predicts future whole-body joint targets.

## Released software pipeline

The public repo turns that into a more concrete command pipeline:

1. Prepare the `twist2` environment
   Install Isaac Gym, `rsl_rl`, `legged_gym`, `pose`, Redis, ONNX runtime, and related Python packages.
2. Prepare the `gmr` environment
   Install GMR for online retargeting and teleoperation.
3. Optional hardware setup
   Build the neck, configure Dynamixel IDs, and set up PICO/XRoboToolkit.
4. Low-level controller path
   Use either:
   - training: `bash train.sh <exp_id> <device>`
   - deployment checkpoint: `assets/ckpts/twist2_1017_20k.onnx`
5. High-level motion source
   Use either:
   - offline motion replay: `bash run_motion_server.sh`
   - online PICO teleop: `bash teleop.sh`
6. Low-level execution
   Use either:
   - simulation: `bash sim2sim.sh`
   - real robot: `bash sim2real.sh`
7. Data recording
   Record demonstrations with `bash data_record.sh`
8. Autonomy
   The project page describes this stage, but the main repo README says the high-level policy learning code is still expected in a separate repo.

## What is not fully public yet

The upstream README says the high-level policy learning part is expected in a separate repo and is not fully part of the main TWIST2 release yet.

That means:

- we can reproduce the controller and teleop side more directly
- we cannot honestly claim a full paper reproduction of the autonomy results until the missing repo and any required checkpoints are public

## Reproduction levels

### Level 1: software structure reproduction

Goal:
- inspect the code paths, configs, scripts, and assets
- map each paper claim to released code
- document any missing dependencies or missing public artifacts

Output:
- this workspace
- reproducibility notes
- setup scripts

Status:
- complete enough for planning
- this is what we have achieved in the current workspace

### Level 2: sim2sim reproduction

Goal:
- install the TWIST2 software stack
- run the provided checkpoint
- verify the sim2sim pipeline starts correctly
- verify offline motion streaming with provided example motions

Expected blockers:
- Isaac Gym installation
- Linux and GPU assumptions in upstream docs
- Redis service setup

Concrete released command path:

1. Start Redis.
2. Start offline motion streaming:
   `bash run_motion_server.sh`
3. Start low-level simulation:
   `bash sim2sim.sh`
4. Verify the G1 stands and tracks streamed motion using the provided ONNX checkpoint.

Current status:
- blocked on environment mismatch
- this repo is running on macOS arm64, while upstream expects Linux plus NVIDIA tooling

What would likely be needed:
- Ubuntu 22.04 machine
- NVIDIA GPU and driver stack
- Isaac Gym install
- Conda environments `twist2` and `gmr`

### Level 3: controller retraining reproduction

Goal:
- obtain the motion dataset referenced by upstream
- update `legged_gym/motion_data_configs/twist2_dataset.yaml`
- train the low-level controller
- export to ONNX
- compare behavior against the provided checkpoint

Expected blockers:
- dataset download and storage
- training time
- GPU requirements

Concrete released command path:

1. Download the TWIST2 dataset from the upstream-linked Google Drive.
2. Update `legged_gym/motion_data_configs/twist2_dataset.yaml`.
3. Run:
   `bash train.sh 1021_twist2 cuda:0`
4. Export a trained policy:
   `bash to_onnx.sh <policy_path>`
5. Re-run Level 2 with the exported checkpoint.

### Level 4: teleop reproduction

Goal:
- install GMR and XRoboToolkit dependencies
- connect PICO streaming
- verify teleop in sim first

Expected blockers:
- PICO hardware
- additional SDK builds
- multi-machine or networking assumptions

Concrete released command path:

1. Build and mount the TWIST2 neck.
2. Configure Dynamixel motors and onboard neck control.
3. Install the PICO client and XRoboToolkit PC service.
4. Activate `gmr`.
5. Start online teleop:
   `bash teleop.sh`
6. Start low-level execution:
   `bash sim2sim.sh` first, then `bash sim2real.sh` on robot hardware.
7. Optionally record data with:
   `bash data_record.sh`

### Level 5: full paper reproduction

Goal:
- reproduce teleop/data collection and autonomy results such as WB-Dex and Kick-T

Current blocker:
- the high-level visuomotor policy release appears incomplete from the main public repo alone

Interpretation:
- we can likely reproduce the low-level motion tracking and teleop/data-collection parts from public artifacts
- we cannot yet claim a faithful full reproduction of the final autonomy results from only the currently released TWIST2 repo

## Mapping paper stages to code and assets

| Paper stage | Public artifact | Local status |
|---|---|---|
| Build neck | `doc/TWIST2_NECK.md` | partially documented upstream |
| Setup PICO | README install section, `teleop.sh`, `doc/TELEOP.md` | documented, hardware-gated |
| Train controller | `train.sh`, `legged_gym`, `rsl_rl`, `pose` | code present |
| Deploy controller | `assets/ckpts/*.onnx`, `sim2sim.sh`, `sim2real.sh` | code and ckpts present |
| Offline motion streaming | `run_motion_server.sh` | code present |
| Online teleop | `teleop.sh`, `deploy_real/xrobot_teleop_to_robot_w_hand.py` | code present |
| Data collection | `data_record.sh`, `server_data_record.py` | code present |
| Visuomotor autonomy | project page, GUI hook, README disclaimer | only partially public |

## Current-machine assessment

Current machine:

- OS: macOS
- arch: arm64

Upstream expectation:

- Linux-oriented commands
- NVIDIA GPU stack
- Isaac Gym
- Redis service
- optional Ethernet robot connectivity
- optional PICO and XRoboToolkit service

Conclusion:

- we can do planning, code inspection, and repo preparation on this machine
- we should not expect a faithful local run of TWIST2 sim2sim or training on this specific machine without moving to a supported Linux/GPU setup

## What “reproduce it” should mean for us

I recommend we define reproduction in three checkpoints:

1. Documentation reproduction
   We map the full paper pipeline to the public code and identify any missing pieces.
2. Software reproduction
   We execute the released sim2sim and low-level controller path on a supported Linux GPU machine.
3. System reproduction
   We execute teleop and possibly sim2real on the target hardware stack.

## Recommended next steps

1. Keep this repo as our clean wrapper repo.
2. Treat the official code as upstream reference, not as our committed source tree.
3. Add scripts for environment bootstrap and dependency tracking.
4. Prepare a supported Ubuntu machine for Level 2.
5. Attempt sim2sim reproduction before any robot-hardware work.
6. Only after that, decide whether we want to vendor, fork, or submodule the upstream code before pushing to GitHub.

## Immediate actionable next step

The best next technical step is to create a Linux-targeted bootstrap guide and script set for:

- `twist2` environment creation
- `gmr` environment creation
- Redis startup
- dataset path configuration
- the `run_motion_server.sh` plus `sim2sim.sh` verification path

## GitHub plan

When you want to publish this later, we should choose one of these:

1. Wrapper repo only.
   This repo keeps notes, setup helpers, and patches, while users clone upstream separately.
2. Fork-based workflow.
   Better if you want to contribute fixes directly against the official codebase.
3. Submodule workflow.
   Good if you want this repo to pin exact upstream revisions without copying their code.

For now, wrapper repo only is the safest choice.
