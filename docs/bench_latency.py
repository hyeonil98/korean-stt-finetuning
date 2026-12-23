"""vLLM 응답 시간 측정. 녹음한 의료 문장을 이어 붙여 5, 10, 30초 음성을 만든다. 사용법: python docs/bench_latency.py"""
import io, json, time, urllib.request, wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

URL = "http://127.0.0.1:8000/v1/audio/transcriptions"
SR = 16000


def read(p):
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


def to_wav(x):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(x.tobytes())
    return b.getvalue()


def ask(data):
    b = "----bench"
    body = b"".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                    for k, v in (("model", "whisper-ko"), ("language", "ko"), ("temperature", "0")))
    body += f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode()
    body += data + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(URL, body, {"Content-Type": f"multipart/form-data; boundary={b}"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        text = json.load(r)["text"]
    return time.perf_counter() - t, text


if __name__ == "__main__":
    full = np.concatenate([read(p) for p in sorted(Path("domains/medical/audio").glob("*.wav"))])
    n_max = len(full) // SR
    clips = {}
    for s in (5, 10, 30):  # 길이마다 서로 다른 구간을 돌아가며 써서 같은 음성만 재지 않게 한다
        starts = range(0, n_max - s, max(1, (n_max - s) // 40))
        clips[s] = [to_wav(full[i * SR:(i + s) * SR]) for i in starts][:40]
        for c in clips[s][:3]:
            ask(c)  # 준비 운동
    print("| 음성 길이 | 동시 요청 | 요청 수 | 중앙값(초) | 95%(초) | 초당 처리한 음성(초) |\n|---|---|---|---|---|---|")
    for s in (5, 10, 30):
        for c in (1, 4, 8):
            jobs = clips[s] * (1 if c == 1 else 2)
            t = time.perf_counter()
            with ThreadPoolExecutor(c) as ex:
                lat = [x[0] for x in ex.map(ask, jobs)]
            wall = time.perf_counter() - t
            print(f"| {s}초 | {c} | {len(jobs)} | {np.median(lat):.2f} | {np.percentile(lat, 95):.2f} | {len(jobs) * s / wall:.0f} |", flush=True)
