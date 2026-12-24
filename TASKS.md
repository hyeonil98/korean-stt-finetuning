# 작업 순서

GCP L4(24GB) 서버에서 위에서부터 차례로 진행합니다. 끝난 항목은 `[x]`로 바꾸고, 나온 숫자와
메모는 맨 아래 기록에 남깁니다. 과정과 판단은 [docs/진행기록.md](docs/진행기록.md)에 적습니다.

**답하려는 질문:** 최신 공개 모델(Cohere Transcribe 2.0)을 그대로 쓰는 게 나을까,
Whisper를 분야에 맞게 튜닝하는 게 나을까?

**지금 상태:** 0~8번과 문서 정리까지 끝났습니다. 남은 것은 두 가지입니다 —
녹음 19문장과 AI Hub 음성을 귀로 확인하는 일, 그리고 push 후 VM 중지.

## 꼭 지킬 것

측정의 신뢰도와 데이터 취급은 나중에 고칠 수 없으니 시작 전에 정하고 끝까지 지킵니다.

### 측정

- 평가 문장(`zeroth` test, `fleurs`, `medical`, `aihub-medical`)은 학습에 쓰지 않습니다.
  평가 문장을 보고 용어 힌트를 고르지도 않습니다.
- 결과는 스크립트가 출력한 숫자만 적습니다. 나빠졌어도 그대로 적습니다.
- 채점 기준(`common.py`)은 1번을 시작한 뒤에는 바꾸지 않습니다. 바꿨다면 모든 모델을
  다시 평가합니다.

### 비밀값

- 토큰, API 키, `.env`는 커밋하지 않습니다. `.gitignore`로 막혀 있지만 커밋 전에 한 번 더 봅니다.
- 키를 셸에 입력할 때는 `read -rs`로 받아 화면과 셸 기록에 남기지 않습니다.
- **키를 명령 인자로 넘기면 같은 서버의 다른 프로세스가 `ps`로 볼 수 있습니다.**
  `aihubshell`이 인자로만 키를 받으므로, 혼자 쓰는 VM에서만 실행하고 끝나면 바로
  `unset AIHUB_KEY`로 지웁니다.
- `docs/run_logged.sh`가 남기는 기록은 커밋됩니다. 스크립트가 키처럼 보이는 인자를 `***`로
  바꿔 적긴 하지만, 애초에 키를 인자로 넣지 않는 게 먼저입니다.

### 개인정보와 데이터 정책

- 녹음 파일, `list.csv`, 학습된 모델은 커밋하지 않습니다. 목소리는 그 자체가 개인정보입니다.
- 평가 대본에 실제 환자 정보를 넣지 않습니다.
- AI Hub 데이터는 [이용정책](https://aihub.or.kr/intrcn/guid/usagepolicy.do?currMenu=151&topMenu=105)을 지킵니다.
  - 국외 반출은 별도 합의가 필요합니다. **서버가 서울 리전(`asia-northeast3`)일 때만** 내려받습니다.
  - 다른 사람에게 보여 주거나 넘기지 않습니다. 문서에 틀린 예시를 적을 때도 AI Hub 문장은
    옮기지 않고 직접 지은 문장을 씁니다.
  - 결과를 공개할 때 한국지능정보사회진흥원의 사업 결과임을 밝힙니다.
  - 이 데이터로 학습한 모델을 공개해도 되는지는 정책에 분명히 적혀 있지 않습니다.
    공개하려면 AI Hub에 먼저 문의합니다.

### 운영

- 학습은 `tmux` 안에서 돌립니다. 작업이 끝나면 VM을 중지합니다.
- 추론 서버 포트는 인터넷에 열지 않습니다.

## 0. 서버 준비

- [x] GitHub에 코드가 올라가 있는지 확인
- [x] AI Hub 가입, 데이터 신청, API 키 발급을 미리 해 두기
      (4번에서 씀. 승인을 기다리는 동안 1~3번 진행)
  - [데이터 페이지](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=208)에서
    다운로드 버튼을 눌러 신청
  - [오픈 API 페이지](https://aihub.or.kr/devsport/apishell/list.do?currMenu=403&topMenu=100)에서
    키 발급 (이메일로 옴)
- [x] 서버 영역 확인: AI Hub 데이터를 쓰려면 `asia-northeast3-a` 또는 `asia-northeast3-b`(서울)
- [x] GPU와 디스크 확인: `nvidia-smi`에 L4가 보이고 여유 공간이 150GB 이상
      (AI Hub를 빼면 50GB)
- [x] 설치

```bash
sudo apt update && sudo apt install -y ffmpeg tmux unzip python3-venv
git clone https://github.com/hyeonil98/korean-stt-finetuning.git
cd korean-stt-finetuning
python3 --version                 # 3.11 이상
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

**완료 기준:** 마지막 줄이 `True True`로 끝난다. `False`면 GPU 드라이버와 torch의 CUDA
버전부터 맞춘다.

## 1. 학습 전 점수

모델과 데이터는 처음 실행할 때 자동으로 내려받습니다.

- [x] Whisper turbo

```bash
python evaluate_stt.py openai/whisper-large-v3-turbo zeroth
python evaluate_stt.py openai/whisper-large-v3-turbo fleurs
```

- [x] Whisper small (연습 학습 비교용)

```bash
python evaluate_stt.py openai/whisper-small zeroth
```

- [x] Transcribe 2.0

```bash
python evaluate_stt.py CohereLabs/cohere-transcribe-2.0 zeroth
python evaluate_stt.py CohereLabs/cohere-transcribe-2.0 fleurs
```

- [x] `results/`의 CSV를 모델마다 20줄쯤 읽어 보기.
      빈 줄, 영어로 나온 문장, 같은 말 반복이 없는지 확인

**완료 기준:** 점수 다섯 개가 기록에 있다. Transcribe 2.0의 FLEURS CER이 모델 카드에 적힌
한국어 수치 2.28%와 크게 다르면 평가 코드부터 의심한다. 문장부호와 띄어쓰기 처리 차이로
조금 다른 것은 괜찮다.

> 실제로 3.97%가 나와 원인을 확인했고, 정답에 붙은 영문 병기 때문이었습니다.
> 기준은 바꾸지 않고 한계로 기록했습니다. → [진행기록 1번](docs/진행기록.md)

## 2. 의료 문장 평가

- [x] 문장 50개를 지어 녹음하기. 실제 환자 정보는 쓰지 않음.
      준비 방법은 `domains/medical/README.md`
- [x] 녹음한 PC에서 서버로 옮기기 (GitHub에는 올라가지 않음)

```bash
# PC에서 실행. 서버 이름과 영역은 본인 것으로 바꾼다
gcloud compute scp --recurse domains/medical/audio domains/medical/list.csv 서버이름:~/korean-stt-finetuning/domains/medical/ --zone 영역
```

- [x] 학습 전 점수 재기

```bash
python evaluate_stt.py openai/whisper-large-v3-turbo medical
python evaluate_stt.py CohereLabs/cohere-transcribe-2.0 medical
```

- [x] 틀린 용어를 `domains/medical/README.md` 표에 정리
- [ ] 대본과 다르게 읽은 것으로 의심되는 19문장을 직접 듣고 정답 확인
      (목록은 [진행기록 2번](docs/진행기록.md))

**완료 기준:** 두 모델의 의료 CER과 자주 틀린 용어 목록이 있다. 녹음이 늦어지면 3번을
먼저 해도 된다.

## 3. 연습 학습 (small)

- [x] 100스텝만 돌려 오류와 속도 확인

```bash
tmux new -s train                 # 빠져나오기 Ctrl+b 다음 d, 돌아오기 tmux attach -t train
source .venv/bin/activate
python train.py small 100
```

- [x] 걸린 시간과 `nvidia-smi`의 메모리 사용량 기록
- [x] 2000스텝 학습 후 평가

```bash
python train.py small 2000
python evaluate_stt.py ./merged-small zeroth
```

**완료 기준:** small의 zeroth CER이 1번보다 낮다. 낮아지지 않으면 5번으로 가지 않고 원인을
먼저 찾는다.

## 4. AI Hub 의료 음성 준비

전체는 271.59GB라서 의사 음성 일부만 받습니다. 아래 네 파일은 합쳐서 약 26.5GB이고,
압축을 풀 공간까지 80GB쯤 필요합니다.

| 파일 | 크기 | filekey |
|---|---|---|
| Training 라벨링데이터.zip | 1.18GB | 48745 |
| Training 의료진_의사_1.zip | 17.10GB | 48750 |
| Validation 라벨링데이터.zip | 149.59MB | 48759 |
| Validation 의료진_의사_1.zip | 8.02GB | 48761 |

- [x] 서버가 서울 리전인지 다시 확인

```bash
curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/zone; echo
```

- [x] 내려받기 (승인이 끝나야 됨)

```bash
mkdir -p ~/aihub && cd ~/aihub
curl -o aihubshell https://api.aihub.or.kr/api/aihubshell.do && chmod +x aihubshell
./aihubshell -mode l -datasetkey 208          # 파일 이름과 filekey가 위 표와 같은지 확인
read -rs AIHUB_KEY                            # 키를 붙여 넣고 Enter (화면과 셸 기록에 남지 않음)
./aihubshell -mode d -datasetkey 208 -filekey 48745,48750,48759,48761 -aihubapikey "$AIHUB_KEY"
unset AIHUB_KEY                               # 끝나면 바로 지운다
find . -name "*.zip"                          # 남아 있으면 아직 안 풀린 것. 아래 줄로 푼다
find . -name "*.zip" -execdir unzip -q -n {} \;
```

> `aihubshell`은 키를 인자로만 받습니다. 인자는 `ps`에 그대로 보이니 혼자 쓰는 VM에서만
> 실행하고, 끝나면 `unset`하고 셸을 닫습니다.
>
> 서버에서 직접 받다가 라벨 1개만 성공하고 나머지가 "해외에서의 데이터 다운로드 제한"으로
> 거절되면, 로컬에서 받아 tar로 묶어 올리는 쪽이 빠릅니다. 이번에 그렇게 했습니다.

- [x] 학습용 2만 문장, 평가용 500문장 뽑기

```bash
cd ~/korean-stt-finetuning
python prepare_aihub.py ~/aihub
```

- [x] 출력된 정답 문장 10개를 읽어 보기. 숫자나 영어 표기가 Zeroth와 다르면 메모에 적기
- [ ] 음성 몇 개를 직접 듣고 정답 문장과 맞는지 확인
- [x] 학습 전 점수

```bash
python evaluate_stt.py openai/whisper-large-v3-turbo aihub-medical
python evaluate_stt.py CohereLabs/cohere-transcribe-2.0 aihub-medical
```

**완료 기준:** 학습용과 평가용 문장 수, 시간, 화자 수가 기록에 있다. `라벨을 읽지 못함`이
많이 나오면 JSON 파일 하나를 열어 `전사정보 > LabelText`가 있는지 확인한다.

> 실제 파일에는 `SpeakerName`이 없어서 파일 이름 앞의 화자 번호를 쓰도록 고쳤고,
> 배포 예시에 남아 있던 JSON 마지막 쉼표도 지우고 읽도록 했습니다.

16kHz로 저장한 뒤에는 `~/aihub`의 원본을 지워도 됩니다. 문장을 다시 뽑으려면 원본이 필요합니다.

## 5. 본 학습 (turbo)

두 번 학습해서 의료 데이터를 넣은 효과를 따로 봅니다. AI Hub 승인이 늦어지면 (가)만 먼저 합니다.

- [x] 100스텝으로 메모리와 속도 확인하고 2000스텝에 걸릴 시간 계산

```bash
python train.py turbo 100
```

- [x] (가) Zeroth만 학습

```bash
python train.py turbo 2000 2>&1 | tee train-turbo.log
```

- [x] (나) Zeroth + AI Hub 의료 학습

```bash
python train.py turbo 2000 --extra data/aihub-medical 2>&1 | tee train-turbo-aihub.log
```

- [x] 평가

```bash
for m in ./merged-turbo ./merged-turbo-aihub-medical; do
  for d in zeroth fleurs medical aihub-medical; do python evaluate_stt.py $m $d; done
done
```

**완료 기준:** 학습 전, (가), (나) 점수가 나란히 있다. (나)가 의료 점수에서 (가)보다 나은지,
zeroth와 fleurs는 얼마나 달라졌는지 말할 수 있다. zeroth만 좋아지고 fleurs가 나빠졌다면
한 데이터에만 맞춰진 것이니 스텝을 줄여 한 번 더 돌린다.

- [x] 규칙에 걸려 250스텝으로 재학습 (`docs/step5_rerun.sh`).
      결과는 같았고, 원인이 과적합이 아니라 표기라는 것을 확인함

같은 설정으로 `train.py`를 다시 실행하면 `out-*`와 `merged-*`를 덮어씁니다. 남겨 둘 모델은
폴더 이름을 먼저 바꿉니다.

## 6. 용어 힌트

아래부터는 5번에서 의료 점수가 가장 좋았던 모델을 씁니다. 예시는 (나) 기준입니다.

- [x] `domains/medical/terms.txt` 만들기 (`terms.example.txt` 참고).
      **평가 문장을 보지 말고** 공개된 처방 순위·검진 항목에서 고름
- [x] 힌트를 넣고 평가

```bash
python evaluate_stt.py ./merged-turbo-aihub-medical medical --hint domains/medical/terms.txt
```

**완료 기준:** 힌트 전후의 의료 CER이 있고, 힌트에 있던 용어와 없던 용어가 각각 어떻게
달라졌는지 설명할 수 있다.

## 7. vLLM 서빙

- [x] 가상환경을 따로 만들어 실행 (기존 vLLM 이미지로 대신함)

```bash
python3 -m venv ~/serve && source ~/serve/bin/activate
pip install "vllm[audio]"
vllm serve ./merged-turbo-aihub-medical --served-model-name whisper-ko --host 127.0.0.1 --port 8000
```

- [x] 다른 창에서 호출

```bash
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@domains/medical/audio/001.wav -F model=whisper-ko -F language=ko
```

- [x] 5초, 10초, 30초 음성의 응답 시간 재기
- [x] 동시에 1개, 4개, 8개를 보냈을 때 응답 시간 재기

**완료 기준:** 응답 시간 표가 있다. **8000번 포트는 인터넷에 열지 않는다.**

> 여기서 반복 출력 문제를 처음 발견했습니다. 배치 평가만 했으면 못 봤을 문제라,
> 서빙까지 올려 본 값이 있었습니다. → [진행기록 7번](docs/진행기록.md)

## 8. 정리

- [x] `README.md` 결과표 채우고 "진행 중" 문구 지우기
- [x] README에 결론, 틀린 예시, 잘 안 된 것과 이유 적기
- [x] 커밋 전 `git status`로 녹음 파일이나 모델, AI Hub 데이터가 들어가지 않았는지 확인
- [ ] push한 뒤 VM 중지

## 막혔을 때

| 증상 | 해볼 것 |
|---|---|
| 모델 다운로드가 401, 403 | 모델 페이지에서 이용 동의 후 `hf auth login` |
| AI Hub 다운로드가 거절됨 | 데이터 페이지에서 승인 여부 확인. 키에 특수문자가 있으면 따옴표로 감싸기. 그래도 거절되면 로컬에서 받아 올리기 |
| 음성 파일을 읽다가 오류 | `ffmpeg -version` 확인. torchcodec과 torch 버전이 맞는지 확인 |
| 학습이 0스텝에서 `ConnectionResetError` | Python 3.14의 멀티프로세싱 기본값 문제. `train.py`가 `fork`로 지정함 |
| 학습 중 메모리 부족 | 배치 16을 8로 줄이고 `gradient_accumulation_steps=2` 추가 (turbo는 이미 적용됨) |
| 평가 중 메모리 부족 | `evaluate_stt.py`의 `BATCH`를 4로 |
| loss가 튀거나 떨어지지 않음 | 학습률을 1e-4에서 5e-5로 |
| GPU 사용률이 낮음 | `train.py`의 `dataloader_num_workers`를 CPU 코어 수에 맞춤 |

## 기록

CER은 낮을수록 좋습니다.

| 모델 | zeroth | fleurs | aihub-medical | medical | medical-it | 날짜 |
|---|---|---|---|---|---|---|
| whisper-small 원본 | 0.1033 | - | - | - | - | 2026-12-23 |
| whisper-small 튜닝 | 0.0658 | - | - | - | - | 2026-12-23 |
| whisper-large-v3-turbo 원본 | 0.0447 | 0.0516 | 0.0465 | 0.0805 | 0.0897 | 2026-12-23 |
| turbo 튜닝 (가) Zeroth | 0.0287 | 0.0673 | 0.0500 | 0.0572 | 0.0509 | 2026-12-23 |
| turbo 튜닝 (가) 250스텝 재학습 | 0.0286 | 0.0670 | 0.0506 | 0.0514 | 0.0543 | 2026-12-23 |
| turbo 튜닝 (나) Zeroth + AI Hub | 0.0282 | 0.0674 | 0.0261 | 0.0563 | 0.0543 | 2026-12-23 |
| (나) + 힌트 | - | - | 0.0275 | 0.0533 | 0.0526 | 2026-12-23 |
| 원본 + 힌트 | - | - | - | 0.0718 | 0.0810 | 2026-12-23 |
| cohere-transcribe-2.0 | 0.0475 | 0.0397 | 0.0295 | 0.0475 | 0.0647 | 2026-12-23 |

| 학습 | 스텝 | 걸린 시간 | GPU 메모리 | 메모 |
|---|---|---|---|---|
| small | 2000 | 31분 42초 | 13,066MiB | 확인용 점수가 가장 좋았던 1000스텝 모델을 저장함 |
| turbo (가) | 2000 | 120분 37초 | 22,598MiB | 확인용 점수가 가장 좋았던 500스텝 모델을 저장함 |
| turbo (가) 재학습 | 250 | 16분 15초 | 22,018MiB | fleurs가 나빠져 스텝을 줄임. 결과는 2000스텝과 같음 |
| turbo (나) | 2000 | 125분 49초 | 21,412MiB | 확인용 점수가 가장 좋았던 2000스텝 모델을 저장함 |

| AI Hub 데이터 | 문장 수 | 시간 | 화자 수 |
|---|---|---|---|
| 학습용 | 20,000 | 15.2시간 | 104 |
| 평가용 | 500 | 0.3시간 | 73 |

### 메모

- medical과 medical-it에 대본과 다르게 읽은 것으로 의심되는 문장이 19개 있음.
  직접 듣고 정답을 확인하기 전까지는 두 평가 모두 잠정 점수임
- Zeroth 학습 데이터에 평가 문장이 섞여 있어 `train.py`에서 뺐음 (22,263개 중 3,030개)
- fleurs는 정답에 읽지 않는 영문 병기가 있어 절대 수치가 실제보다 나쁘게 나옴
- 의료 힌트는 넣은 용어에만 들었고 전체 점수 차이는 분명하지 않음
- 파인튜닝 모델은 말 중간에서 잘린 음성에서 같은 말을 반복하는 일이 원본보다 많음
  (209개 중 (나) 9개, (가) 3개, (가) 250스텝 0개, 원본 1개)
- AI Hub 학습 음성 20,000개의 서로 다른 문장은 1,812개뿐임
- 문제와 결정 이유는 [docs/진행기록.md](docs/진행기록.md),
  명령별 시간과 메모리는 [docs/실행기록.md](docs/실행기록.md)

### 응답 시간 (vLLM, (나) 모델)

| 음성 길이 | 동시 1개 (중앙값 / 95%) | 동시 4개 | 동시 8개 |
|---|---|---|---|
| 5초 | 0.14 / 0.23초 | 0.24 / 0.64초 | 0.41 / 2.94초 |
| 10초 | 0.19 / 0.22초 | 0.38 / 0.56초 | 0.65 / 0.91초 |
| 30초 | 0.39 / 0.44초 | 0.62 / 0.73초 | 0.89 / 1.19초 |
