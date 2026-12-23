#!/usr/bin/env bash
# 7번: 튜닝 모델을 vLLM으로 띄운다. 127.0.0.1에만 열어 인터넷에서 접근할 수 없다. 끝나면: sudo docker rm -f whisper-ko
# 가상환경에 새로 설치하는 대신 음성 라이브러리가 들어 있는 기존 이미지(vLLM 0.21.0)를 쓴다.
set -eu
cd "$(dirname "$0")/.."
sudo docker run -d --name whisper-ko --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
  -v "$PWD/merged-turbo-aihub-medical:/model:ro" --entrypoint python3 vllm-openai-audio:v0.21.0 \
  -m vllm.entrypoints.openai.api_server --model /model --served-model-name whisper-ko --host 0.0.0.0 --port 8000 \
  --max-model-len 448 --gpu-memory-utilization 0.5 --max-num-seqs 16
