"""
Xᵀ·X ו-Xᵀy של מודל סדר 2 ב-⟨R,U⟩ על כל 73,483,200 המצבים, נשמרים ב-spectrum/cache/
(ru_gram2.npy, ru_gram2_rhs.npz), כדי שניתוח הזוגות (spectrum/pairs.py) יעבוד על תת-מטריצות
בלי מעבר נוסף על המצבים. y = המרחק, והביקורת = אותה ביקורת כמו ב-run_3 (seed 1).
כ-15 דקות (874 שניות במדידה), שיא כ-3GB.  הרצה:  uv run python -m spectrum.ru_gram
"""
import os
import time

import numpy as np

from spectrum import large
from spectrum.indicator import IndicatorMatrix
from spectrum.run_3 import CACHE, NULL_SEED, state_space

K = 2
GRAM = os.path.join(CACHE, "ru_gram2.npy")
RHS = os.path.join(CACHE, "ru_gram2_rhs.npz")


def main():
    t0 = time.time()
    dist, _, V, n_points = state_space()
    N = dist.size
    d = dist.astype(np.float64)
    null = d[np.random.default_rng(NULL_SEED).permutation(N)]
    G, b, bn = None, None, None
    for a in range(0, N, large.CHUNK):
        sl = slice(a, a + large.CHUNK)
        Xi = IndicatorMatrix(np.asarray(V[sl]), n_points, K)
        g = Xi.gram()
        G = g if G is None else G + g
        b = Xi.rmatvec(d[sl]) if b is None else b + Xi.rmatvec(d[sl])
        bn = Xi.rmatvec(null[sl]) if bn is None else bn + Xi.rmatvec(null[sl])
        if (a // large.CHUNK) % 10 == 0:
            print(f"[{time.time() - t0:6.0f}s] {min(a + large.CHUNK, N):,} / {N:,}", flush=True)
    assert G.max() < 2 ** 32
    np.save(GRAM + ".tmp.npy", G.astype(np.uint32))
    os.replace(GRAM + ".tmp.npy", GRAM)
    np.savez(RHS, b=b, b_null=bn, n=N, sum_y=d.sum(), sum_y2=(d * d).sum(),
             sum_null=null.sum(), sum_null2=(null * null).sum(), n_points=n_points)
    print(f"[{time.time() - t0:6.0f}s] נשמר {GRAM}", flush=True)


if __name__ == "__main__":
    main()
