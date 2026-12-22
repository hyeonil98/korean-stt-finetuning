# 의료 음성 평가

진료실에서 나올 법한 문장을 직접 지어 녹음한 평가용 데이터입니다. 학습에는 쓰지 않습니다.
실제 환자 정보는 넣지 않았고, 녹음 파일은 목소리가 개인정보라 저장소에 올리지 않습니다.

## 준비

1. `audio/` 폴더에 녹음 파일을 넣습니다. 16kHz 모노 WAV를 권장합니다.
   `ffmpeg -i 001.m4a -ar 16000 -ac 1 audio/001.wav`
2. `list.example.csv`를 `list.csv`로 복사하고 파일 경로와 정답 문장을 적습니다.
3. 저장소 맨 위 폴더에서 실행합니다.
   `python evaluate_stt.py openai/whisper-large-v3-turbo medical`

4. 용어 힌트를 쓰려면 `terms.example.txt`를 `terms.txt`로 복사하고 한 줄에 하나씩 적습니다.
   평가 문장을 보고 고르지 말고, 약 이름이나 검사 이름 목록에서 따로 고릅니다. Whisper가 받을 수 있는 길이가 짧아 수십 개 안쪽이 적당합니다.

숫자는 모두 한글로 적습니다. (예: 칠 점 이)

## 자주 틀린 용어

| 정답 | Whisper 원본 | Whisper 파인튜닝 | Transcribe 2.0 |
|---|---|---|---|
| | | | |
