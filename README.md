# korean-stt-finetuning

최신 공개 모델을 그대로 쓰는 것과 Whisper를 분야에 맞게 튜닝하는 것 중 무엇이 나은지 확인하는 프로젝트입니다.
Whisper를 한국어로 파인튜닝하고, 같은 문장으로 Cohere Transcribe 2.0과 비교합니다. 첫 번째 분야는 의료 음성입니다.

> 진행 중입니다. 결과는 측정하는 대로 채웁니다.

## 결과

CER(글자 오류율, 띄어쓰기 제외) 기준이고 낮을수록 좋습니다.

| 모델 | Zeroth-Korean | FLEURS | AI Hub 의료 | 직접 녹음한 의료 |
|---|---|---|---|---|
| Whisper large-v3-turbo 원본 | | | | |
| Whisper 파인튜닝 (Zeroth) | | | | |
| Whisper 파인튜닝 (Zeroth + AI Hub 의료) | | | | |
| 위 모델 + 용어 힌트 | - | - | - | |
| Cohere Transcribe 2.0 (학습 안 함) | | | | |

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
- `domains/`: 분야별 평가 문장. 새 분야는 폴더를 추가하면 됩니다.

## 모델과 데이터 출처

- [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) (MIT)
- [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Apache 2.0)
- [Zeroth-Korean](https://huggingface.co/datasets/Bingsu/zeroth-korean) (CC BY 4.0)
- [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0)
- [비대면 진료를 위한 의료진 및 환자 음성](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=208): 과학기술정보통신부와 한국지능정보사회진흥원의 사업 결과로 만들어진 AI Hub 데이터입니다. [이용정책](https://aihub.or.kr/intrcn/guid/usagepolicy.do?currMenu=151&topMenu=105)에 따라 음성, 정답 문장, 문장별 결과는 이 저장소에 올리지 않습니다.
