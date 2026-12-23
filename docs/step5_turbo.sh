#!/usr/bin/env bash
# 5번 본 학습: 100스텝 확인 -> (가) Zeroth만 -> 평가 -> (나) Zeroth + AI Hub -> 평가. 실패하면 멈춘다. tmux 안에서 실행한다.
# medical은 녹음이 있어야 하므로 여기서 재지 않는다.
set -e
cd "$(dirname "$0")/.."; source .venv/bin/activate
bash docs/run_logged.sh turbo-100 python train.py turbo 100
bash docs/run_logged.sh turbo-2000 python train.py turbo 2000
for d in zeroth fleurs aihub-medical; do bash docs/run_logged.sh turbo-tuned-$d python evaluate_stt.py ./merged-turbo $d; done
bash docs/run_logged.sh turbo-aihub-2000 python train.py turbo 2000 --extra data/aihub-medical
for d in zeroth fleurs aihub-medical; do bash docs/run_logged.sh turbo-aihub-tuned-$d python evaluate_stt.py ./merged-turbo-aihub-medical $d; done
