#!/usr/bin/env bash
# 명령을 실행하고 시각, 걸린 시간, 최대 GPU 메모리, 결과를 docs/실행기록.md에 한 줄로 남긴다.
# 사용법: bash docs/run_logged.sh 이름 명령...      전체 출력은 docs/logs/이름.log (커밋하지 않음)
# GPU 메모리는 서버 전체 값이라, 다른 작업과 동시에 돌리면 합쳐진 값이 적힌다.
# 기록 파일은 커밋되므로, 명령과 마지막 출력에서 키처럼 보이는 값은 지우고 적는다.
set -u
cd "$(dirname "$0")/.."; name=$1; shift
log=docs/logs/$name.log; rec=docs/실행기록.md; peak=$(mktemp); mkdir -p docs/logs
# --apikey 값, TOKEN=값 형태를 ***로 바꾼다. 실수로 인자에 키를 넣어도 저장소에 남지 않게 한다.
# datasetkey, filekey는 AI Hub가 공개한 번호라서 가리지 않는다(표시를 붙였다가 마지막에 떼어 낸다).
mask(){ sed -E 's/-(datasetkey|filekey)/-\1@@/Ig
                s/(-{1,2}[A-Za-z_-]*(key|token|secret|password|passwd)[[:space:]=]+)[^[:space:]]+/\1***/Ig
                s/([A-Za-z_]*(KEY|TOKEN|SECRET|PASSWORD|PASSWD)=)[^[:space:]]+/\1***/g
                s/@@//g'; }
[ -f "$rec" ] || printf '# 실행 기록\n\n`docs/run_logged.sh`가 자동으로 적습니다. 시각은 한국 시간입니다.\n\n| 시작 | 이름 | 명령 | 걸린 시간 | 최대 GPU 메모리 | 종료 코드 | 마지막 출력 |\n|---|---|---|---|---|---|---|\n' > "$rec"
start=$(TZ=Asia/Seoul date '+%F %T'); t=$(date +%s)
( m=0; while :; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "${u:-0}" -gt $m ] && m=$u && echo $m > "$peak"; sleep 3; done ) & mon=$!
"$@" > "$log" 2>&1; rc=$?
kill $mon 2>/dev/null; wait $mon 2>/dev/null
s=$(( $(date +%s)-t )); cmd=$(printf '%s' "$*" | mask)
last=$(tr '\r' '\n' < "$log" | grep -E 'CER [0-9]|train_runtime|Error' | tail -1 | tr '|' '/' | cut -c1-260 | mask)
line="| $start | $name | \`$cmd\` | $((s/60))분 $((s%60))초 | $(cat "$peak") MiB | $rc | $last |"
echo "$line" >> "$rec"; echo "$line"; rm -f "$peak"; exit $rc
