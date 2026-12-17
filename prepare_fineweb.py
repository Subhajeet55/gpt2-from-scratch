import os
import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

out_dir = 'data/fineweb_edu'
shard_size = 100_000_000 
total_tokens = 2_600_000_000
subset = 'sample-10BT'
os.makedirs(out_dir, exist_ok=True)

enc = tiktoken.get_encoding('gpt2')
eot = enc.eot_token
ds = load_dataset('HuggingFaceFW/fineweb-edu', subset, split='train', streaming=True)

buf = np.empty(shard_size, dtype=np.uint16)
pos, shard, seen = 0, 0, 0
for doc in tqdm(ds, desc='documents'):
    tokens = [eot] + enc.encode_ordinary(doc['text'])
    i = 0
    while i < len(tokens):
        take = min(shard_size - pos, len(tokens) - i)
        buf[pos:pos+take] = tokens[i:i+take]
        pos += take
        i += take
        if pos == shard_size:
            split = 'val' if shard == 0 else 'train'
            buf.tofile(os.path.join(out_dir, f'{split}_{shard:04d}.bin'))
            shard += 1
            pos = 0
    seen += len(tokens)
    if seen >= total_tokens:
        break
if pos > 0:
    buf[:pos].tofile(os.path.join(out_dir, f'train_{shard:04d}.bin'))