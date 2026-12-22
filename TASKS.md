# TASKS

GCP L4(24GB) 서버에서 위에서부터 차례로 진행합니다. 끝난 항목은 `[x]`로 바꾸고, 숫자와 메모는 맨 아래 기록에 남깁니다.

**답하려는 질문:** 최신 공개 모델(Cohere Transcribe 2.0)을 그대로 쓰는 게 나을까, Whisper를 분야에 맞게 튜닝하는 게 나을까?

**지금 상태:** 코드는 작은 임시 모델로 흐름만 확인했습니다. 실제 모델과 GPU에서는 아직 한 번도 돌리지 않았습니다.

## 꼭 지킬 것

- 평가 문장(`zeroth` test, `fleurs`, `medical`, `aihub-medical`)은 학습에 쓰지 않습니다. 평가 문장을 보고 용어 힌트를 고르지도 않습니다.
- 결과는 스크립트가 출력한 숫자만 적습니다. 나빠졌어도 그대로 적습니다.
- 채점 기준(`common.py`)은 1번을 시작한 뒤에는 바꾸지 않습니다. 바꿨다면 모든 모델을 다시 평가합니다.
- 녹음 파일, `list.csv`, 토큰, API 키, 학습된 모델은 커밋하지 않습니다.
- AI Hub 데이터는 [이용정책](https://aihub.or.kr/intrcn/guid/usagepolicy.do?currMenu=151&topMenu=105)을 지킵니다.
  - 국외 반출은 별도 합의가 필요합니다. **서버가 서울 리전(`asia-northeast3`)일 때만** 내려받습니다.
  - 다른 사람에게 보여 주거나 넘기지 않습니다. README에 틀린 예시를 적을 때도 AI Hub 문장은 옮기지 않고, 직접 지은 문장을 씁니다.
  - 결과를 공개할 때 한국지능정보사회진흥원의 사업 결과임을 밝힙니다.
  - 이 데이터로 학습한 모델을 공개해도 되는지는 정책에 분명히 적혀 있지 않습니다. 공개하려면 AI Hub에 먼저 문의합니다.
- 학습은 `tmux` 안에서 돌립니다. 작업이 끝나면 VM을 중지합니다.

## 0. 서버 준비

- [ ] GitHub에 코드가 올라가 있는지 확인
- [ ] AI Hub 가입, 데이터 신청, API 키 발급을 미리 해 두기 (4번에서 씀. 승인을 기다리는 동안 1~3번 진행)
  - [데이터 페이지](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=208)에서 다운로드 버튼을 눌러 신청
  - [오픈 API 페이지](https://aihub.or.kr/devsport/apishell/list.do?currMenu=403&topMenu=100)에서 키 발급 (이메일로 옴)
- [ ] 서버 영역 확인: AI Hub 데이터를 쓰려면 `asia-northeast3-a` 또는 `asia-northeast3-b`(서울)
- [ ] GPU와 디스크 확인: `nvidia-smi`에 L4가 보이고 여유 공간이 150GB 이상 (AI Hub를 빼면 50GB)
- [ ] 설치

```bash
sudo apt update && sudo apt install -y ffmpeg tmux unzip python3-venv
git clone https://github.com/hyeonil98/korean-stt-finetuning.git
cd korean-stt-finetuning
python3 --version                 # 3.11 이상
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

**완료 기준:** 마지막 줄이 `True True`로 끝난다. `False`면 GPU 드라이버와 torch의 CUDA 버전부터 맞춘다.

## 1. 학습 전 점수

모델과 데이터는 처음 실행할 때 자동으로 내려받습니다.

- [ ] Whisper turbo

```bash
python evaluate_stt.py openai/whisper-large-v3-turbo zeroth
python evaluate_stt.py openai/whisper-large-v3-turbo fleurs
```

- [ ] Whisper small (연습 학습 비교용)

```bash
python evaluate_stt.py openai/whisper-small zeroth
```

- [ ] Transcribe 2.0

```bash
python evaluate_stt.py CohereLabs/cohere-transcribe-2.0 zeroth
python evaluate_stt.py CohereLabs/cohere-transcribe-2.0 fleurs
```

- [ ] `results/`의 CSV를 모델마다 20줄쯤 읽어 보기. 빈 줄, 영어로 나온 문장, 같은 말 반복이 없는지 확인

**완료 기준:** 점수 다섯 개가 기록에 있다. Transcribe 2.0의 FLEURS CER이 모델 카드에 적힌 한국어 수치 2.28%와 크게 다르면 평가 코드부터 의심한다. 문장부호와 띄어쓰기 처리 차이로 조금 다른 것은 괜찮다.

## 2. 의료 문장 평가

- [ ] 문장 50개를 지어 녹음하기. 실제 환자 정보는 쓰지 않음. 준비 방법은 `domains/medical/README.md`
- [ ] 녹음한 PC에서 서버로 옮기기 (GitHub에는 올라가지 않음)

```bash
# PC에서 실행. 서버 이름과 영역은 본인 것으로 바꾼다
gcloud compute scp --recurse domains/medical/audio domains/medical/list.csv 서버이름:~/korean-stt-finetuning/domains/medical/ --zone 영역
```

- [ ] 학습 전 점수 재기

```bash
python evaluate_stt.py openai/whisper-large-v3-turbo medical
python evaluate_stt.py CohereLabs/cohere-transcribe-2.0 medical
```

- [ ] 틀린 용어를 `domains/medical/README.md` 표에 정리

**완료 기준:** 두 모델의 의료 CER과 자주 틀린 용어 목록이 있다. 녹음이 늦어지면 3번을 먼저 해도 된다.

## 3. 연습 학습 (small)

- [ ] 100스텝만 돌려 오류와 속도 확인

```bash
tmux new -s train                 # 빠져나오기 Ctrl+b 다음 d, 돌아오기 tmux attach -t train
source .venv/bin/activate
python train.py small 100
```

- [ ] 걸린 시간과 `nvidia-smi`의 메모리 사용량 기록
- [ ] 2000스텝 학습 후 평가

```bash
python train.py small 2000
python evaluate_stt.py ./merged-small zeroth
```

**완료 기준:** small의 zeroth CER이 1번보다 낮다. 낮아지지 않으면 5번으로 가지 않고 원인을 먼저 찾는다.

## 4. AI Hub 의료 음성 준비

전체는 271.59GB라서 의사 음성 일부만 받습니다. 아래 네 파일은 합쳐서 약 26.5GB이고, 압축을 풀 공간까지 80GB쯤 필요합니다.

| 파일 | 크기 | filekey |
|---|---|---|
| Training 라벨링데이터.zip | 1.18GB | 48745 |
| Training 의료진_의사_1.zip | 17.10GB | 48750 |
| Validation 라벨링데이터.zip | 149.59MB | 48759 |
| Validation 의료진_의사_1.zip | 8.02GB | 48761 |

- [ ] 서버가 서울 리전인지 다시 확인

```bash
curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/zone; echo
```

- [ ] 내려받기 (승인이 끝나야 됨)

```bash
mkdir -p ~/aihub && cd ~/aihub
curl -o aihubshell https://api.aihub.or.kr/api/aihubshell.do && chmod +x aihubshell
./aihubshell -mode l -datasetkey 208          # 파일 이름과 filekey가 위 표와 같은지 확인
read -rs AIHUB_KEY                            # 키를 붙여 넣고 Enter (화면과 명령 기록에 남지 않음)
./aihubshell -mode d -datasetkey 208 -filekey 48745,48750,48759,48761 -aihubapikey "$AIHUB_KEY"
find . -name "*.zip"                          # 남아 있으면 아직 안 풀린 것. 아래 줄로 푼다
find . -name "*.zip" -execdir unzip -q -n {} \;
```

- [ ] 학습용 2만 문장, 평가용 500문장 뽑기

```bash
cd ~/korean-stt-finetuning
python prepare_aihub.py ~/aihub
```

- [ ] 출력된 정답 문장 10개를 읽어 보기. 숫자나 영어 표기가 Zeroth와 다르면 메모에 적기
- [ ] 음성 몇 개를 직접 듣고 정답 문장과 맞는지 확인
- [ ] 학습 전 점수

```bash
python evaluate_stt.py openai/whisper-large-v3-turbo aihub-medical
python evaluate_stt.py CohereLabs/cohere-transcribe-2.0 aihub-medical
```

**완료 기준:** 학습용과 평가용 문장 수, 시간, 화자 수가 기록에 있다. `라벨을 읽지 못함`이 많이 나오면 JSON 파일 하나를 열어 `전사정보 > LabelText`가 있는지 확인한다. 스크립트는 AI Hub 페이지의 예시 형식을 보고 만들었고 실제 파일로는 아직 돌려 보지 않았다.

16kHz로 저장한 뒤에는 `~/aihub`의 원본을 지워도 됩니다. 문장을 다시 뽑으려면 원본이 필요합니다.

## 5. 본 학습 (turbo)

두 번 학습해서 의료 데이터를 넣은 효과를 따로 봅니다. AI Hub 승인이 늦어지면 (가)만 먼저 합니다.

- [ ] 100스텝으로 메모리와 속도 확인하고 2000스텝에 걸릴 시간 계산

```bash
python train.py turbo 100
```

- [ ] (가) Zeroth만 학습

```bash
python train.py turbo 2000 2>&1 | tee train-turbo.log
```

- [ ] (나) Zeroth + AI Hub 의료 학습

```bash
python train.py turbo 2000 --extra data/aihub-medical 2>&1 | tee train-turbo-aihub.log
```

- [ ] 평가

```bash
for m in ./merged-turbo ./merged-turbo-aihub-medical; do
  for d in zeroth fleurs medical aihub-medical; do python evaluate_stt.py $m $d; done
done
```

**완료 기준:** 학습 전, (가), (나) 점수가 나란히 있다. (나)가 의료 점수에서 (가)보다 나은지, zeroth와 fleurs는 얼마나 달라졌는지 말할 수 있다. zeroth만 좋아지고 fleurs가 나빠졌다면 한 데이터에만 맞춰진 것이니 스텝을 줄여 한 번 더 돌린다.

같은 설정으로 `train.py`를 다시 실행하면 `out-*`와 `merged-*`를 덮어씁니다. 남겨 둘 모델은 폴더 이름을 먼저 바꿉니다.

## 6. 용어 힌트

아래부터는 5번에서 의료 점수가 가장 좋았던 모델을 씁니다. 예시는 (나) 기준입니다.

- [ ] `domains/medical/terms.txt` 만들기 (`terms.example.txt` 참고)
- [ ] 힌트를 넣고 평가

```bash
python evaluate_stt.py ./merged-turbo-aihub-medical medical --hint domains/medical/terms.txt
```

**완료 기준:** 힌트 전후의 의료 CER이 있고, 힌트에 있던 용어와 없던 용어가 각각 어떻게 달라졌는지 설명할 수 있다.

## 7. vLLM 서빙

- [ ] 가상환경을 따로 만들어 실행

```bash
python3 -m venv ~/serve && source ~/serve/bin/activate
pip install "vllm[audio]"
vllm serve ./merged-turbo-aihub-medical --served-model-name whisper-ko --host 127.0.0.1 --port 8000
```

- [ ] 다른 창에서 호출

```bash
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@domains/medical/audio/001.wav -F model=whisper-ko -F language=ko
```

- [ ] 5초, 10초, 30초 음성의 응답 시간 재기
- [ ] 동시에 1개, 4개, 8개를 보냈을 때 응답 시간 재기

**완료 기준:** 응답 시간 표가 있다. 8000번 포트는 인터넷에 열지 않는다.

## 8. 정리

- [ ] `README.md` 결과표 채우고 "진행 중" 문구 지우기
- [ ] README에 결론, 틀린 예시, 잘 안 된 것과 이유 적기
- [ ] 커밋 전 `git status`로 녹음 파일이나 모델, AI Hub 데이터가 들어가지 않았는지 확인
- [ ] push한 뒤 VM 중지

## 막혔을 때

| 증상 | 해볼 것 |
|---|---|
| 모델 다운로드가 401, 403 | 모델 페이지에서 이용 동의 후 `hf auth login` |
| AI Hub 다운로드가 거절됨 | 데이터 페이지에서 승인 여부 확인. 키에 특수문자가 있으면 따옴표로 감싸기 |
| 음성 파일을 읽다가 오류 | `ffmpeg -version` 확인. torchcodec과 torch 버전이 맞는지 확인 |
| 학습 중 메모리 부족 | `train.py`의 배치 16을 8로 줄이고 `gradient_accumulation_steps=2` 추가 |
| 평가 중 메모리 부족 | `evaluate_stt.py`의 `BATCH`를 4로 |
| loss가 튀거나 떨어지지 않음 | 학습률을 1e-4에서 5e-5로 |
| GPU 사용률이 낮음 | `train.py`의 `dataloader_num_workers`를 CPU 코어 수에 맞춤 |

## 기록

CER은 낮을수록 좋습니다.

| 모델 | zeroth | fleurs | aihub-medical | medical | 날짜 |
|---|---|---|---|---|---|
| whisper-small 원본 | | - | - | - | |
| whisper-small 튜닝 | | - | - | - | |
| whisper-large-v3-turbo 원본 | | | | | |
| turbo 튜닝 (가) Zeroth | | | | | |
| turbo 튜닝 (나) Zeroth + AI Hub | | | | | |
| 고른 모델 + 힌트 | - | - | - | | |
| cohere-transcribe-2.0 | | | | | |

| 학습 | 스텝 | 걸린 시간 | GPU 메모리 | 메모 |
|---|---|---|---|---|
| small | | | | |
| turbo (가) | | | | |
| turbo (나) | | | | |

| AI Hub 데이터 | 문장 수 | 시간 | 화자 수 |
|---|---|---|---|
| 학습용 | | | |
| 평가용 | | | |

### 메모

- 
