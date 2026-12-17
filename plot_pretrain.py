import numpy as np
import matplotlib.pyplot as plt

d = np.loadtxt('gpt2_log.txt')
plt.figure(figsize=(8, 5))
plt.plot(d[:, 0], d[:, 1], label='train')
plt.plot(d[:, 0], d[:, 2], label='validation')
plt.xlabel('step'); plt.ylabel('loss')
plt.title('GPT-2 124M pretraining on FineWeb-Edu')
plt.legend(); plt.grid(alpha=0.3)
plt.savefig('pretrain_loss.png', dpi=200, bbox_inches='tight')
plt.show()