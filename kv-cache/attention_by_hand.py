# Attention for our 8-token sentence, with tiny made-up vectors. Needs only numpy.
import numpy as np

rng = np.random.default_rng(0)
tokens = ["The", " K", "V", " cache", " stores", " the", " keys", " and"]
n, d = len(tokens), 4

x = rng.normal(size=(n, d))
Wq, Wk, Wv = (rng.normal(size=(d, d)) for _ in range(3))


def attend(x, mask=True):
    Q, K, V = x @ Wq, x @ Wk, x @ Wv
    scores = Q @ K.T / np.sqrt(d)
    if mask:
        m = len(x)
        scores[np.triu(np.ones((m, m), dtype=bool), k=1)] = -np.inf   # no looking ahead
    w = np.exp(scores - scores.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    return w @ V, K, V


out, K, V = attend(x)

q = x[-1] @ Wq
w = np.exp(q @ K.T / np.sqrt(d))
w /= w.sum()
print("how much 'and' looks at each token:")
for t, share in zip(tokens, w):
    print(f"  {t!r:10} {share:.2f}")

x9 = np.vstack([x, rng.normal(size=(1, d))])
print("first 8 outputs unchanged after a 9th token:",
      np.allclose(attend(x9)[0][:n], out))
print("same check without the mask:",
      np.allclose(attend(x9, mask=False)[0][:n], attend(x, mask=False)[0]))

print("same result for 'and' using only cached keys and values:", np.allclose(w @ V, out[-1]))
