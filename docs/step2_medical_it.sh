#!/usr/bin/env bash
# medical-it 평가. 본 학습(tmux train)과 medical 평가(tmux medical)가 모두 끝나면 시작한다.
# 튜닝 모델은 2000스텝 학습이 정상 종료(코드 0)된 경우에만 잰다. (100스텝 모델이 같은 폴더에 남아 있을 수 있음)
cd "$(dirname "$0")/.."; source .venv/bin/activate
while tmux has-session -t =train 2>/dev/null || tmux has-session -t =medical 2>/dev/null; do sleep 10; done
ok(){ grep -qE "\| $1 \|.*MiB \| 0 \|" docs/실행기록.md; }
run(){ bash docs/run_logged.sh "$1" python evaluate_stt.py "$2" medical-it; }
run baseline-turbo-medical-it openai/whisper-large-v3-turbo
run baseline-cohere-medical-it CohereLabs/cohere-transcribe-2.0
if ok turbo-2000; then run turbo-tuned-medical-it ./merged-turbo; else echo "(가) 학습이 정상 종료되지 않아 건너뜀"; fi
if ok turbo-aihub-2000; then run turbo-aihub-tuned-medical-it ./merged-turbo-aihub-medical; else echo "(나) 학습이 정상 종료되지 않아 건너뜀"; fi
