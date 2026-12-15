"""
התאמות על מרחבי מצבים גדולים (שלב 3, ⟨R,U⟩: 73,483,200 מצבים), בחתיכות של מצבים.

- exact_fit: פתרון מדויק דרך Xᵀ·X שנצבר בחתיכות (IndicatorMatrix.gram). לסדרים 1-2 על כל
  המצבים, או על תת-קבוצה. כמה וקטורי מטרה (מרחק וביקורת) באותו מעבר, כי Xᵀ·X משותף.
  ridge של 1e-9 על עמודות מנורמלות ועידון איטרטיבי, כמו ב-models._solve, ואחר כך מעבר
  אמיתי על המצבים שמחשב את התחזיות ואת ‖Xᵀr‖ (לא מתוך Xᵀ·X).
- sample_fit: lsmr על מדגם (models._IndicatorDesign), לסדר 3.
- predict: תחזית בחתיכות, בלי להחזיק את כל מטריצת האינדיקטורים.
- evaluate: אותם מדדים כמו models.evaluate (מהלך אופטימלי לפי עומק, פתרון חמדני), בחתיכות.
"""
import time
import warnings

import numpy as np
import scipy.linalg

from spectrum.indicator import IndicatorMatrix
from spectrum.models import RELAXED_STOP, _IndicatorDesign, r2

CHUNK = 1 << 20


def _chunks(idx, size=CHUNK):
    for a in range(0, idx.size, size):
        yield idx[a:a + size]


def exact_fit(V, n_points, k, idx, ys, log=print):
    """
    ריבועים פחותים מדויקים של כל y ב-ys (מערכים בגודל idx) על אינדיקטורים מסדר k של V[idx].
    מחזיר רשימה, לכל y: {"pred": תחזית על idx, "beta", "mu", "info"}.
    """
    t0 = time.time()
    G, bs, means = None, [None] * len(ys), [float(y.mean()) for y in ys]
    pos = 0
    for part in _chunks(idx):
        Xi = IndicatorMatrix(V[part], n_points, k)
        if G is None:
            G = Xi.gram()
        else:
            G += Xi.gram()
        for i, (y, mu) in enumerate(zip(ys, means)):
            b = Xi.rmatvec(y[pos:pos + part.size] - mu)
            bs[i] = b if bs[i] is None else bs[i] + b
        pos += part.size
    t_gram = time.time() - t0
    count = np.diag(G).copy()
    keep = np.flatnonzero(count)
    scale = 1 / np.sqrt(count[keep])
    A = G[np.ix_(keep, keep)]
    del G
    A *= scale[:, None]
    A *= scale[None, :]
    R = A.copy()
    R[np.diag_indices_from(R)] += 1e-9
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", scipy.linalg.LinAlgWarning)
        factor = scipy.linalg.cho_factor(R, overwrite_a=True)
    betas = []
    for b in bs:
        sb = scale * b[keep]
        x = np.zeros(keep.size)
        for _ in range(4):  # עידון איטרטיבי: S·Xᵀ(y - X·S·x) = S·b - A·x
            x += scipy.linalg.cho_solve(factor, sb - A @ x)
        beta = np.zeros(b.size)
        beta[keep] = x * scale
        betas.append(beta)
    del A, R, factor

    # מעבר אמיתי: תחזיות ו-‖S·Xᵀr‖ / ‖S·Xᵀy‖
    preds = [np.empty(idx.size) for _ in ys]
    xtr = [np.zeros(b.size) for b in bs]
    pos = 0
    for part in _chunks(idx):
        Xi = IndicatorMatrix(V[part], n_points, k)
        for i, (y, mu, beta) in enumerate(zip(ys, means, betas)):
            p = Xi.matvec(beta)
            preds[i][pos:pos + part.size] = p + mu
            xtr[i] += Xi.rmatvec(y[pos:pos + part.size] - mu - p)
        pos += part.size
    out = []
    for y, pred, b, g, beta, mu in zip(ys, preds, bs, xtr, betas, means):
        orth = float(np.linalg.norm(scale * g[keep]) / np.linalg.norm(scale * b[keep]))
        out.append({"pred": pred, "beta": beta, "mu": mu,
                    "info": {"params": int(b.size), "solver": "exact (chunked gram)", "R2": r2(y, pred),
                             "orthogonality": orth}})
    log(f"   סדר {k} מדויק על {idx.size} מצבים: Gram {t_gram:.0f} שניות, הכול {time.time() - t0:.0f} שניות")
    return out


def sample_fit(V, n_points, k, idx, y, relaxed=RELAXED_STOP):
    """lsmr על המדגם idx (עם כלל העצירה relaxed). מחזיר (beta, ממוצע, מידע)."""
    Xi = IndicatorMatrix(V[idx], n_points, k)
    D = _IndicatorDesign(Xi)
    mu = y.mean()
    beta, solver, orth = D.solve(y - mu, relaxed=relaxed)
    info = {"params": int(Xi.shape[1]), "solver": solver, "orthogonality": orth,
            "R2_train": r2(y, D.predict(beta) + mu), "codes_GB": Xi.nbytes / 2 ** 30}
    return beta, mu, info


def predict(V, n_points, k, idx, beta, mu):
    """X·beta + mu על V[idx], בחתיכות."""
    out = np.empty(idx.size)
    pos = 0
    for part in _chunks(idx):
        out[pos:pos + part.size] = IndicatorMatrix(V[part], n_points, k).matvec(beta) + mu
        pos += part.size
    return out


def evaluate(pred, dist, nbr, n_rollouts=20000, max_steps=None):
    """
    כמו models.evaluate, בחתיכות (pred[nbr] על כל המצבים לא נכנס לזיכרון): שיעור מהלך
    אופטימלי (חמדני לפי התחזית) לפי עומק, שיעור בבחירה אקראית, ופתרון חמדני מלא ממדגם.
    """
    depth_max = int(dist.max())
    max_steps = max_steps or 3 * depth_max
    picked = np.zeros(depth_max + 1)
    share = np.zeros(depth_max + 1)
    count = np.bincount(dist, minlength=depth_max + 1).astype(float)
    exact = 0
    all_idx = np.arange(dist.size)
    for part in _chunks(all_idx):
        nb = np.asarray(nbr[part])
        dp = dist[part]
        optimal = dist[nb] == (dp[:, None] - 1)
        choice = pred[nb].argmin(1)
        picked += np.bincount(dp, weights=optimal[np.arange(part.size), choice], minlength=depth_max + 1)
        share += np.bincount(dp, weights=optimal.mean(1), minlength=depth_max + 1)
        exact += int((np.rint(pred[part]) == dp).sum())
    nonzero = dist > 0
    rng = np.random.default_rng(0)
    start = rng.choice(np.flatnonzero(nonzero), min(n_rollouts, int(nonzero.sum())), replace=False)
    cur = start.copy()
    steps = np.zeros(cur.size, np.int32)
    done = dist[cur] == 0
    for _ in range(max_steps):
        nb = np.asarray(nbr[cur])
        nxt = nb[np.arange(cur.size), pred[nb].argmin(1)]
        cur = np.where(done, cur, nxt)
        steps += ~done
        done |= dist[cur] == 0
    depths = range(1, depth_max + 1)
    return {
        "R2_all_states": r2(dist.astype(np.float64), pred),
        "exact_after_rounding": exact / dist.size,
        "optimal_move_rate": float(picked[1:].sum() / count[1:].sum()),
        "optimal_move_rate_by_depth": {d: float(picked[d] / count[d]) for d in depths},
        "random_move_rate": float(share[1:].sum() / count[1:].sum()),
        "random_move_rate_by_depth": {d: float(share[d] / count[d]) for d in depths},
        "greedy_solve_rate": float(done.mean()),
        "greedy_optimal_solutions": float((done & (steps == dist[start])).mean()),
        "greedy_max_steps": max_steps,
    }
