# AI Hub "비대면 진료를 위한 의료진 및 환자 음성"에서 학습용과 평가용 문장을 뽑아 16kHz로 저장한다.
# 사용법: python prepare_aihub.py ~/aihub              (압축을 푼 폴더)
#         python prepare_aihub.py ~/aihub --train 5000
import argparse
import csv
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import soundfile as sf
from torchcodec.decoders import AudioDecoder

from common import normalize

PER_SPEAKER = 50  # 평가 문장을 한 사람 목소리로 채우지 않기 위한 상한
TRAIN_DIR = Path("data/aihub-medical")
TEST_DIR = Path("domains/aihub-medical")


def find_files(root):
    """Training과 Validation을 나눠 (wav, json) 짝을 찾는다."""
    wavs, labels = defaultdict(dict), defaultdict(dict)
    for folder, _, names in os.walk(root):
        part = next((p for p in ("Training", "Validation") if p in folder), None)
        if part is None:
            continue
        for n in names:
            stem, ext = os.path.splitext(n)
            if ext.lower() == ".wav":
                wavs[part][stem] = os.path.join(folder, n)
            elif ext.lower() == ".json":
                labels[part][stem] = os.path.join(folder, n)
    pairs = {}
    for part in ("Training", "Validation"):
        pairs[part] = [(wavs[part][s], labels[part][s]) for s in sorted(wavs[part]) if s in labels[part]]
        print(f"{part}: 음성 {len(wavs[part])}개, 라벨과 짝이 맞는 것 {len(pairs[part])}개")
    return pairs


def read_row(wav, label, skipped):
    """쓸 수 있는 문장이면 dict, 아니면 None. 뺀 이유는 skipped에 센다."""
    try:
        # 배포된 예시에 마지막 쉼표가 남아 있어 지우고 읽는다
        info = json.loads(re.sub(r",(\s*})", r"\1", Path(label).read_text(encoding="utf-8-sig")))
        text = info["전사정보"]["LabelText"].strip()
        # 실제 라벨에는 SpeakerName이 없다. 파일 이름 앞부분(HB_0216-1166-...)이 화자 번호다
        speaker = Path(wav).stem.split("-")[0]
    except (ValueError, KeyError):
        skipped["라벨을 읽지 못함"] += 1
        return None
    if not normalize(text):
        skipped["빈 문장"] += 1
        return None
    if re.search(r"[()\[\]{}/*+]", text):
        skipped["특수 표기가 있음"] += 1
        return None
    try:
        seconds = sf.info(wav).duration
    except sf.LibsndfileError:
        skipped["음성을 읽지 못함"] += 1
        return None
    if not 0.5 <= seconds <= 30:
        skipped["길이가 0.5~30초 밖"] += 1
        return None
    return {"wav": wav, "text": text, "speaker": speaker, "seconds": seconds}


def pick_test(pairs, count, skipped):
    """문장은 겹치지 않게, 한 사람당 PER_SPEAKER개까지 고른다."""
    rows, texts, per = [], set(), Counter()
    for wav, label in pairs:
        if len(rows) == count:
            break
        r = read_row(wav, label, skipped)
        if r and normalize(r["text"]) not in texts and per[r["speaker"]] < PER_SPEAKER:
            rows.append(r)
            texts.add(normalize(r["text"]))
            per[r["speaker"]] += 1
    return rows


def pick_train(pairs, count, test, skipped):
    """평가에 나온 문장과 화자는 뺀다. 같은 대본을 여러 사람이 읽은 데이터라서 필요하다."""
    texts = {normalize(r["text"]) for r in test}
    speakers = {r["speaker"] for r in test}
    rows = []
    for wav, label in pairs:
        if len(rows) == count:
            break
        r = read_row(wav, label, skipped)
        if r is None:
            continue
        if normalize(r["text"]) in texts:
            skipped["평가 문장과 같음"] += 1
        elif r["speaker"] in speakers:
            skipped["평가 화자와 같음"] += 1
        else:
            rows.append(r)
    return rows


def save(rows, folder):
    (folder / "audio").mkdir(parents=True, exist_ok=True)
    for old in (folder / "audio").glob("*.wav"):
        old.unlink()
    with open(folder / "list.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["audio", "text"])
        for i, r in enumerate(rows):
            name = f"audio/{i:06d}.wav"
            data = AudioDecoder(r["wav"], sample_rate=16000, num_channels=1).get_all_samples().data
            sf.write(folder / name, data[0].numpy(), 16000)
            w.writerow([name, r["text"]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", help="AI Hub에서 받아 압축을 푼 폴더")
    p.add_argument("--train", type=int, default=20000)
    p.add_argument("--test", type=int, default=500)
    a = p.parse_args()

    pairs = find_files(os.path.expanduser(a.root))
    random.seed(42)
    for v in pairs.values():
        random.shuffle(v)

    skipped = {"평가": Counter(), "학습": Counter()}
    test = pick_test(pairs["Validation"], a.test, skipped["평가"])
    train = pick_train(pairs["Training"], a.train, test, skipped["학습"])
    for name, rows, want in (("평가", test, a.test), ("학습", train, a.train)):
        hours = sum(r["seconds"] for r in rows) / 3600
        print(f"{name}: {len(rows)}/{want}문장, {hours:.1f}시간, "
              f"화자 {len({r['speaker'] for r in rows})}명, 뺀 것 {dict(skipped[name])}")
    if not test or not train:
        p.error("뽑힌 문장이 없습니다. 폴더 경로, 압축 해제 여부, 위의 뺀 이유를 확인하세요.")

    save(test, TEST_DIR)
    save(train, TRAIN_DIR)
    print(f"저장: {TEST_DIR}, {TRAIN_DIR}")
    print("정답 문장 예시 (숫자와 외래어 표기를 눈으로 확인):")
    for r in train[:10]:
        print("  ", r["text"])


if __name__ == "__main__":
    main()
