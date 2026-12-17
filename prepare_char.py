import os
import pickle
import requests
import numpy as np

out_dir = 'data/shakespeare_char'
os.makedirs(out_dir, exist_ok=True)
path = os.path.join(out_dir, 'input.txt')

if not os.path.exists(path):
    url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
    with open(path, 'w') as f:
        f.write(requests.get(url).text)

with open(path, 'r') as f:
    text = f.read()
print("characters in dataset:", len(text))

chars = sorted(set(text))
vocab_size = len(chars)
print("vocab:", repr(''.join(chars)))
print("unique characters in dataset:", vocab_size)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
def encode(s):
    return [stoi[c] for c in s]
def decode(ids):
    return ''.join([itos[i] for i in ids])

print(encode("hii there"))
print(decode(encode("hii there")))

n = int(0.9*len(text))
np.array(encode(text[:n]), dtype=np.uint16).tofile(os.path.join(out_dir, 'train.bin'))
np.array(encode(text[n:]), dtype=np.uint16).tofile(os.path.join(out_dir, 'val.bin'))

with open(os.path.join(out_dir, 'meta.pkl'), 'wb') as f:
    pickle.dump({'vocab_size': vocab_size,
                 'stoi': stoi,
                 'itos': itos}, f)

    