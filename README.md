# korean-stt-finetuning

최신 공개 모델을 그대로 쓰는 것과 Whisper를 분야에 맞게 튜닝하는 것 중 무엇이 나은지 확인하는 프로젝트입니다.
Whisper를 한국어로 파인튜닝하고, 같은 문장으로 Cohere Transcribe 2.0과 비교합니다. 첫 번째 분야는 의료 음성입니다.

## 결론

**이번 조건에서는 Cohere Transcribe 2.0을 그대로 쓰는 편이 낫습니다.**

- 튜닝한 Whisper는 원본보다 좋아졌지만, 좋아진 폭의 상당 부분은 숫자를 정답처럼 한글로 적게 된 효과입니다.
- 숫자와 영문이 없는 문장끼리 비교하면 Zeroth, FLEURS, 직접 녹음에서 Cohere가 더 정확합니다.
- AI Hub 의료 데이터는 같은 출처의 음성에서 CER을 0.0465에서 0.0261로 낮췄지만, 직접 녹음에서는 효과가 보이지 않았습니다.

## 결과

CER(글자 오류율, 띄어쓰기 제외) 기준이고 낮을수록 좋습니다. 2026-12-23에 측정했습니다.

| 모델 | Zeroth-Korean | FLEURS | AI Hub 의료 | 직접 녹음한 의료 |
|---|---|---|---|---|
| Whisper large-v3-turbo 원본 | 0.0447 | 0.0516 | 0.0465 | 0.0805 |
| Whisper 파인튜닝 (Zeroth) | 0.0287 | 0.0673 | 0.0500 | 0.0572 |
| Whisper 파인튜닝 (Zeroth + AI Hub 의료) | 0.0282 | 0.0674 | 0.0261 | 0.0563 |
| 위 모델 + 용어 힌트 | - | - | 0.0275 | 0.0533 |
| Cohere Transcribe 2.0 (학습 안 함) | 0.0475 | 0.0397 | 0.0295 | 0.0475 |

직접 녹음한 의료는 한 사람의 50문장입니다. 대본과 다르게 읽은 문장이 있는지 확인하기 전의 잠정 점수입니다.

### 틀린 예시 (직접 녹음)

| 정답 | 원본 | 파인튜닝 (Zeroth + AI Hub) | Cohere |
|---|---|---|---|
| 타이레놀은 | 타일의 의무는 | 타일의 응원은 | (맞음) |
| 아목시실린은 | 암옥시실리는 | 암옥시실리는 | (맞음) |
| 크레아티닌 | 크라티아닌 | 크라티아닌 | 크라티아닌 |

### 잘 안 된 것과 이유

- **FLEURS가 나빠짐:** 파인튜닝 모델은 "2011년"을 "이천 십 일 년"으로 적는데 FLEURS 정답은 숫자입니다. 스텝을 250으로 줄여 다시 학습해도 같았습니다. 숫자와 영문이 없는 문장에서는 원본 0.0144, 파인튜닝 0.0153으로 비슷합니다.
- **약 이름:** 파인튜닝 후에도 많이 틀립니다. 용어 힌트는 넣은 용어에만 도움이 됐고 전체 점수 차이는 분명하지 않았습니다.
- **반복 출력:** 말 중간에서 잘린 5초 음성 209개 중 9개에서 같은 말을 반복했습니다(원본은 1개). 음성을 잘라 보내는 실시간 용도에는 그대로 쓰기 어렵습니다.

### 응답 시간

파인튜닝 모델(Zeroth + AI Hub 의료)을 L4 한 장에서 vLLM 0.21.0으로 띄우고 서버 안에서 잰 값입니다.

| 음성 길이 | 동시 1개 (중앙값 / 95%) | 동시 4개 | 동시 8개 |
|---|---|---|---|
| 5초 | 0.14 / 0.23초 | 0.24 / 0.64초 | 0.41 / 2.94초 |
| 10초 | 0.19 / 0.22초 | 0.38 / 0.56초 | 0.65 / 0.91초 |
| 30초 | 0.39 / 0.44초 | 0.62 / 0.73초 | 0.89 / 1.19초 |

과정과 분석은 [docs/진행기록.md](docs/진행기록.md), 요약은 [docs/포트폴리오.md](docs/포트폴리오.md)에 있습니다.

## 방법

- 모델: `openai/whisper-large-v3-turbo`를 LoRA로 파인튜닝
- 비교 모델: `CohereLabs/cohere-transcribe-2.0`. 학습하지 않고 평가만 합니다.
- 학습 데이터: Zeroth-Korean 학습셋만 쓴 것과, 여기에 AI Hub 의료 음성을 섞은 것을 비교
- 평가 데이터: Zeroth-Korean 평가셋, FLEURS 한국어, AI Hub 의료 음성의 Validation 일부, 직접 녹음한 분야별 문장
- 평가 데이터는 학습에 쓰지 않습니다. AI Hub 데이터는 평가에 나온 문장과 화자를 학습에서 뺍니다.
- 학습 중 확인은 각 학습 데이터에서 떼어 낸 200문장씩으로 합니다.

## 실행

Python 3.11 이상, ffmpeg, NVIDIA GPU가 필요합니다.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python evaluate_stt.py openai/whisper-large-v3-turbo zeroth   # 학습 전 점수
python train.py turbo 2000                                    # 학습
python evaluate_stt.py ./merged-turbo zeroth                  # 학습 후 점수
python evaluate_stt.py ./merged-turbo medical                 # 직접 녹음한 의료 문장

# AI Hub 의료 음성을 섞은 학습 (데이터 신청과 준비는 TASKS.md 참고)
python prepare_aihub.py ~/aihub
python train.py turbo 2000 --extra data/aihub-medical
python evaluate_stt.py ./merged-turbo-aihub-medical aihub-medical

python evaluate_stt.py ./merged-turbo-aihub-medical medical --hint domains/medical/terms.txt   # 용어 힌트
python evaluate_stt.py CohereLabs/cohere-transcribe-2.0 medical                  # 비교 모델
```

## 폴더

- `train.py`: 학습
- `prepare_aihub.py`: AI Hub 데이터에서 학습용과 평가용을 뽑아 16kHz로 저장
- `evaluate_stt.py`: 평가. 문장별 결과는 `results/`에 저장
- `common.py`: 채점 기준과 폴더 읽기
- `docs/`: 진행 기록과 실행에 쓴 스크립트
- `domains/`: 분야별 평가 문장. 새 분야는 폴더를 추가하면 됩니다.

## 모델과 데이터 출처

- [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) (MIT)
- [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Apache 2.0)
- [Zeroth-Korean](https://huggingface.co/datasets/Bingsu/zeroth-korean) (CC BY 4.0)
- [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0)
- [비대면 진료를 위한 의료진 및 환자 음성](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=208): 과학기술정보통신부와 한국지능정보사회진흥원의 사업 결과로 만들어진 AI Hub 데이터입니다. [이용정책](https://aihub.or.kr/intrcn/guid/usagepolicy.do?currMenu=151&topMenu=105)에 따라 음성, 정답 문장, 문장별 결과는 이 저장소에 올리지 않습니다.
