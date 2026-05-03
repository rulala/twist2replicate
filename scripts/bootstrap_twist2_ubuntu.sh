#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM_DIR="${ROOT_DIR}/upstream/TWIST2"

echo "TWIST2 Ubuntu bootstrap"
echo "Workspace: ${ROOT_DIR}"
echo "Upstream repo: ${UPSTREAM_DIR}"

if [[ ! -d "${UPSTREAM_DIR}" ]]; then
  echo "error: upstream/TWIST2 not found"
  echo "clone the official repo into upstream/TWIST2 first"
  exit 1
fi

cat <<'EOF'
This script is a non-destructive bootstrap helper for a supported TWIST2 setup.

It does not:
- install Isaac Gym for you
- install apt packages automatically
- download the private or large datasets automatically
- configure robot or PICO hardware

It does:
- print the expected setup order
- check for key local paths
- print the commands you should run next
EOF

echo
echo "1. Expected host"
echo "   - Ubuntu 22.04"
echo "   - NVIDIA GPU"
echo "   - Conda available"
echo
echo "2. Required upstream components"
for path in \
  "${UPSTREAM_DIR}/train.sh" \
  "${UPSTREAM_DIR}/sim2sim.sh" \
  "${UPSTREAM_DIR}/sim2real.sh" \
  "${UPSTREAM_DIR}/teleop.sh" \
  "${UPSTREAM_DIR}/run_motion_server.sh" \
  "${UPSTREAM_DIR}/assets/ckpts/twist2_1017_20k.onnx" \
  "${UPSTREAM_DIR}/assets/example_motions/0807_yanjie_walk_001.pkl"; do
  if [[ -e "${path}" ]]; then
    echo "   ok: ${path}"
  else
    echo "   missing: ${path}"
  fi
done

echo
echo "3. Conda environments to create"
cat <<'EOF'
conda create -n twist2 python=3.8 -y
conda create -n gmr python=3.10 -y
EOF

echo
echo "4. TWIST2 environment install order"
cat <<'EOF'
conda activate twist2
cd upstream/TWIST2
cd isaacgym/python && pip install -e .
cd ../../rsl_rl && pip install -e . && cd ..
cd legged_gym && pip install -e . && cd ..
cd pose && pip install -e . && cd ..
pip install "numpy==1.23.0" pydelatin wandb tqdm opencv-python ipdb pyfqmr flask dill gdown hydra-core imageio[ffmpeg] mujoco mujoco-python-viewer isaacgym-stubs pytorch-kinematics rich termcolor zmq
pip install redis[hiredis] pyttsx3 onnx onnxruntime-gpu customtkinter
EOF

echo
echo "5. GMR environment install order"
cat <<'EOF'
conda activate gmr
git clone https://github.com/YanjieZe/GMR.git
cd GMR
pip install -e .
conda install -c conda-forge libstdcxx-ng -y
EOF

echo
echo "6. Sim2sim verification path"
cat <<'EOF'
conda activate twist2
redis-server --daemonize yes
cd upstream/TWIST2
bash run_motion_server.sh

# open a second terminal
conda activate twist2
cd upstream/TWIST2
bash sim2sim.sh
EOF

echo
echo "7. Controller retraining path"
cat <<'EOF'
- download the dataset linked from the upstream README
- update legged_gym/motion_data_configs/twist2_dataset.yaml
- run: bash train.sh <experiment_id> cuda:0
- export: bash to_onnx.sh <policy_path>
EOF

echo
echo "8. Teleop and hardware path"
cat <<'EOF'
- build TWIST2 neck
- configure Dynamixel IDs
- install XRoboToolkit PC service
- activate gmr and run bash teleop.sh
- use bash sim2sim.sh first, then bash sim2real.sh on the robot
- optionally record with bash data_record.sh
EOF
