# 사용법: python evaluate_stt.py openai/whisper-large-v3-turbo zeroth
#         python evaluate_stt.py ./merged-turbo medical   (domains/medical/list.csv)
#         python evaluate_stt.py ./merged-turbo medical --hint domains/medical/terms.txt
#         python evaluate_stt.py CohereLabs/cohere-transcribe-2.0 medical
import argparse
import csv
from pathlib import Path

import torch
from datasets import Audio, load_dataset

from common import load_folder, score

BATCH = 8
MAX_NEW_TOKENS = 200


def load_data(name):
    if name == "zeroth":
        ds, col = load_dataset("Bingsu/zeroth-korean", split="test"), "text"
    elif name == "fleurs":
        ds, col = load_dataset("google/fleurs", "ko_kr", split="test"), "transcription"
    else:
        return load_folder(Path("domains") / name), "text"
    return ds.cast_column("audio", Audio(sampling_rate=16000)), col


def load_whisper(path, device, hint):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(path)
    model = WhisperForConditionalGeneration.from_pretrained(path, dtype=torch.float32).to(device).eval()
    extra = {}
    if hint:
        extra["prompt_ids"] = processor.get_prompt_ids(hint, return_tensors="pt").to(device)

    def transcribe(audio):
        x = processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt")
        out = model.generate(x["input_features"].to(device), language="ko", task="transcribe",
                             max_new_tokens=MAX_NEW_TOKENS, **extra)
        return [processor.tokenizer.decode(o, skip_special_tokens=True) for o in out]

    return transcribe


def load_cohere(path, device):
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(path)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(path, dtype=torch.bfloat16).to(device).eval()

    def transcribe(audio):
        x = processor.apply_transcription_request(audio, language="ko").to(device, dtype=model.dtype)
        # 35초가 넘는 음성은 나뉘어 들어가므로, 합칠 때 쓸 순서 정보는 따로 빼 둔다
        index = x.pop("audio_chunk_index")
        out = model.generate(**x, max_new_tokens=MAX_NEW_TOKENS)
        return processor.decode(out, skip_special_tokens=True, audio_chunk_index=index)

    return transcribe


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("data", help="zeroth, fleurs 또는 domains 안의 폴더 이름")
    p.add_argument("--hint", help="용어를 적은 텍스트 파일 (Whisper만 가능)")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if "cohere" in a.model.lower():
        if a.hint:
            p.error("Transcribe 2.0은 용어 힌트를 지원하지 않습니다.")
        transcribe = load_cohere(a.model, device)
    else:
        hint = ", ".join(Path(a.hint).read_text(encoding="utf-8-sig").split("\n")).strip(", ") if a.hint else None
        transcribe = load_whisper(a.model, device, hint)

    ds, col = load_data(a.data)
    refs, hyps = [], []
    for i in range(0, len(ds), BATCH):
        rows = [ds[j] for j in range(i, min(i + BATCH, len(ds)))]
        with torch.no_grad():
            hyps += transcribe([r["audio"]["array"] for r in rows])
        refs += [r[col] for r in rows]

    result = score(refs, hyps)
    name = a.model.strip("./").replace("/", "_") + ("_hint" if a.hint else "")
    print(name, a.data, f"문장 {len(refs)}개", f"CER {result['cer']:.4f}", f"WER {result['wer']:.4f}")

    Path("results").mkdir(exist_ok=True)
    with open(Path("results") / f"{name}_{a.data}.csv", "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows([("정답", "인식 결과")] + list(zip(refs, hyps)))


if __name__ == "__main__":
    main()
