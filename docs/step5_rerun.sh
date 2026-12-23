#!/usr/bin/env bash
# 5번 완료 기준의 "스텝을 줄여 한 번 더". (가)의 저장 모델이 이미 500스텝 것이라 그보다 적은 250스텝으로 돌린다.
# medical, medical-it 평가가 merged-turbo를 쓰므로 모두 끝난 뒤 시작한다. 기존 (가) 모델은 이름을 바꿔 두었다가 되돌린다.
set -eu
cd "$(dirname "$0")/.."; source .venv/bin/activate
while tmux has-session -t =medical 2>/dev/null || tmux has-session -t =medical-it 2>/dev/null; do sleep 10; done
for x in merged-turbo out-turbo; do if [ ! -d $x ] || [ -e $x-keep ] || [ -e $x-250 ]; then echo "폴더 상태 확인 필요: $x"; exit 1; fi; done
mv merged-turbo merged-turbo-keep; mv out-turbo out-turbo-keep
restore(){ for x in merged-turbo out-turbo; do if [ -d $x-keep ]; then [ -e $x ] && mv $x $x-250; mv $x-keep $x; fi; done; }
trap restore EXIT
bash docs/run_logged.sh turbo-250 python train.py turbo 250
restore
for d in zeroth fleurs aihub-medical medical medical-it; do bash docs/run_logged.sh turbo-250-tuned-$d python evaluate_stt.py ./merged-turbo-250 $d; done
