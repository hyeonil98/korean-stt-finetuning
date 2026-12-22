"""학습과 평가가 함께 쓰는 함수."""
import csv
import re
from pathlib import Path

import jiwer
from datasets import Audio, Dataset


def normalize(text):
    """소문자로 바꾸고 문장부호를 뺀다."""
    return re.sub(r"[^가-힣a-z0-9 ]", "", text.lower()).strip()


def score(refs, hyps):
    """CER은 띄어쓰기를 빼고, WER은 띄어쓰기 그대로 계산한다."""
    refs = [normalize(t) for t in refs]
    hyps = [normalize(t) for t in hyps]
    cer = jiwer.cer([t.replace(" ", "") for t in refs], [t.replace(" ", "") for t in hyps])
    return {"cer": cer, "wer": jiwer.wer(refs, hyps)}


def load_folder(folder):
    """list.csv(audio,text 두 열)가 있는 폴더를 읽는다. audio는 그 폴더 기준 경로."""
    folder = Path(folder)
    with open(folder / "list.csv", encoding="utf-8-sig") as f:
        rows = [{"audio": str(folder / r["audio"]), "text": r["text"]} for r in csv.DictReader(f)]
    if not rows:
        raise SystemExit(f"{folder}/list.csv에 문장이 없습니다.")
    return Dataset.from_list(rows).cast_column("audio", Audio(sampling_rate=16000))
