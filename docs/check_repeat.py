"""5초로 자른(말 중간에서 끊긴) 음성에서 반복 출력이 나오는지 센다. 사용법: python docs/check_repeat.py ./merged-turbo"""
import sys;sys.path[:0]=['docs','.']
import numpy as np,torch,io,wave,re
from pathlib import Path
from bench_latency import read,SR
from evaluate_stt import load_whisper
m=sys.argv[1]
full=np.concatenate([read(p) for d in('medical','medical-it') for p in sorted(Path(f"domains/{d}/audio").glob("*.wav"))]);n=len(full)//SR
c=[full[i*SR:(i+5)*SR]/32768. for i in range(0,n-5,2)]
t=load_whisper(m,'cuda',None);h=[]
for i in range(0,len(c),8):
    with torch.no_grad(): h+=t([x.astype(np.float32) for x in c[i:i+8]])
bad=[i for i,x in enumerate(h) if re.search(r'(.{2,15}?)\1{4,}',x)]
print(m,'음성',len(c),'반복',len(bad),bad,[h[i][:50] for i in bad[:2]])
