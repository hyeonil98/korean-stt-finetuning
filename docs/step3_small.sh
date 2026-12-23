#!/usr/bin/env bash
# 3번 연습 학습: 100스텝 확인 -> 2000스텝 -> 평가. 앞 단계가 실패하면 멈춘다. tmux 안에서 실행한다.
set -e
cd "$(dirname "$0")/.."; source .venv/bin/activate
while pgrep -f '[e]valuate_stt.py' >/dev/null; do sleep 5; done   # 학습 전 점수 측정이 끝나기를 기다린다
bash docs/run_logged.sh small-100 python train.py small 100
bash docs/run_logged.sh small-2000 python train.py small 2000
bash docs/run_logged.sh small-tuned-zeroth python evaluate_stt.py ./merged-small zeroth
