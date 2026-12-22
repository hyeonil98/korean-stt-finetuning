# 사용법: python train.py small
#         python train.py turbo 2000
#         python train.py turbo 2000 --extra data/aihub-medical   (Zeroth에 의료 음성을 섞어 학습)
import argparse
from pathlib import Path

import torch
from datasets import Audio, concatenate_datasets, load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments,
                          WhisperForConditionalGeneration, WhisperProcessor)

from common import load_folder, score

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

ds = load_dataset("Bingsu/zeroth-korean").cast_column("audio", Audio(sampling_rate=16000))
# test는 마지막에 한 번만 쓰고, 학습 중 확인은 train에서 떼어 낸 200문장으로 한다
split = ds["train"].train_test_split(test_size=200, seed=42)
train_ds, eval_ds = split["train"], split["test"]
if a.extra:
    more = load_folder(a.extra).train_test_split(test_size=200, seed=42)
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
    per_device_train_batch_size=16, per_device_eval_batch_size=8,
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
