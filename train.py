# 사용법: python train.py small
#         python train.py turbo 2000
#         python train.py turbo 2000 --extra data/aihub-medical   (Zeroth에 의료 음성을 섞어 학습)
import argparse
import csv
import multiprocessing
import random
from pathlib import Path

import torch
from datasets import Audio, concatenate_datasets, load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments,
                          WhisperForConditionalGeneration, WhisperProcessor)

from common import load_folder, normalize, score

# Python 3.14부터 기본값이 forkserver라서 데이터 로더가 이 파일을 다시 실행하다 실패한다
multiprocessing.set_start_method("fork")

p = argparse.ArgumentParser()
p.add_argument("size", choices=["small", "turbo"])
p.add_argument("steps", type=int, nargs="?", default=2000)
p.add_argument("--extra", help="함께 학습할 폴더 (list.csv와 음성이 있는 곳)")
a = p.parse_args()

NAME = {"small": "openai/whisper-small", "turbo": "openai/whisper-large-v3-turbo"}[a.size]
MAX_STEPS = a.steps
# 섞은 데이터 이름을 붙여 저장해서 Zeroth만 학습한 모델을 덮어쓰지 않는다
RUN = a.size + (f"-{Path(a.extra).name}" if a.extra else "")

processor = WhisperProcessor.from_pretrained(NAME, language="ko", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(NAME, dtype=torch.float32)
model.generation_config.language = "ko"
model.generation_config.task = "transcribe"
model.config.use_cache = False
start_id = model.config.decoder_start_token_id
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                         target_modules=["q_proj", "v_proj"]))
model.print_trainable_parameters()

def key(text):
    return normalize(text).replace(" ", "")

def split_by_sentence(ds, banned, n=200):
    """평가 문장(banned)을 빼고, 학습 중 확인용 n문장은 학습 쪽에 같은 문장이 없게 떼어 낸다."""
    rows = {}
    for i, t in enumerate(ds["text"]):
        rows.setdefault(key(t), []).append(i)
    dropped = sum(len(rows.pop(k)) for k in banned & rows.keys())
    held = random.Random(42).sample(sorted(rows), n)
    train = sorted(i for k in rows.keys() - set(held) for i in rows[k])
    print(f"전체 {len(ds)}, 평가 문장과 같아서 뺀 것 {dropped}, 학습 {len(train)}, 확인용 {n}")
    return {"train": ds.select(train), "test": ds.select([rows[k][0] for k in held])}

ds = load_dataset("Bingsu/zeroth-korean").cast_column("audio", Audio(sampling_rate=16000))
# Zeroth는 같은 문장을 여러 사람이 읽어서 train에도 test 문장이 들어 있다. 문장 기준으로 뺀다
banned = {key(t) for t in ds["test"]["text"]}
for path in Path("domains").glob("*/list.csv"):
    with open(path, encoding="utf-8-sig") as f:
        banned |= {key(r["text"]) for r in csv.DictReader(f)}
split = split_by_sentence(ds["train"], banned)
train_ds, eval_ds = split["train"], split["test"]
if a.extra:
    more = split_by_sentence(load_folder(a.extra), banned)
    train_ds = concatenate_datasets([train_ds, more["train"]])
    eval_ds = concatenate_datasets([eval_ds, more["test"]])
print(f"학습 {len(train_ds)}문장, 학습 중 확인 {len(eval_ds)}문장")

def collate(rows):
    # 특징을 미리 저장하면 디스크를 수십 GB 쓰므로 배치마다 계산한다
    audio = [r["audio"]["array"] for r in rows]
    x = processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt")
    y = processor.tokenizer([r["text"] for r in rows], padding=True, return_tensors="pt")
    labels = y["input_ids"].masked_fill(y["attention_mask"].eq(0), -100)
    if (labels[:, 0] == start_id).all():
        labels = labels[:, 1:]
    return {"input_features": x["input_features"], "labels": labels}

def metrics(p):
    pad = processor.tokenizer.pad_token_id
    pred, ref = p.predictions.copy(), p.label_ids.copy()
    pred[pred < 0] = pad
    ref[ref < 0] = pad
    hyps = processor.tokenizer.batch_decode(pred, skip_special_tokens=True)
    refs = processor.tokenizer.batch_decode(ref, skip_special_tokens=True)
    return score(refs, hyps)

args = Seq2SeqTrainingArguments(
    output_dir=f"out-{RUN}", max_steps=MAX_STEPS,
    # turbo는 배치 16이면 L4(24GB)에서 메모리가 모자라 8개씩 두 번 모은다. 스텝당 문장 수는 16으로 같다
    per_device_train_batch_size=16 if a.size == "small" else 8,
    gradient_accumulation_steps=1 if a.size == "small" else 2, per_device_eval_batch_size=8,
    learning_rate=1e-4, warmup_steps=min(100, MAX_STEPS // 10), bf16=torch.cuda.is_available(),
    eval_strategy="steps", eval_steps=min(500, MAX_STEPS), save_steps=min(500, MAX_STEPS),
    save_total_limit=2, logging_steps=25, predict_with_generate=True, generation_max_length=200,
    load_best_model_at_end=True, metric_for_best_model="cer", greater_is_better=False,
    remove_unused_columns=False, label_names=["labels"], dataloader_num_workers=4, report_to="none")

trainer = Seq2SeqTrainer(model=model, args=args, data_collator=collate, compute_metrics=metrics,
                         train_dataset=train_ds, eval_dataset=eval_ds)
trainer.train()

merged = trainer.model.merge_and_unload()
merged.config.use_cache = True
merged.save_pretrained(f"merged-{RUN}")
processor.save_pretrained(f"merged-{RUN}")
