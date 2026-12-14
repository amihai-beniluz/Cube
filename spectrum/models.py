"""
מודלים מסדר k: ריבועים פחותים של המרחק על אינדיקטורים של (משבצת, אוריינטציה)
לכל k-יה של חלקים. הסדרים מקוננים (כל אינדיקטור מסדר k הוא סכום של אינדיקטורים מסדר k+1).

לקחים טכניים (RESEARCH.md): lsqr עם float32 לא יציב, כי העמודות תלויות זו בזו.
עד 20,000 עמודות: פתרון מדויק דרך משוואות נורמליות עם ridge של 1e-9.
מעבר לזה: lsmr ב-float64, שמאומת מול הפתרון המדויק בסדר 2. העמודות מנורמלות לפני lsmr
(עמודה ריקה מושמטת): זו אותה הטלה, אבל בלי נרמול ההערכה הפנימית של lsmr ל-|A'r| לא
יורדת, ועם נרמול הוא מתכנס ל-‖X'r‖ של כ-1e-11 תוך עשרות איטרציות. את ההתכנסות בודקים
ישירות: orthogonality = ‖X'r‖ / ‖X'y‖ (אפס בהטלה מדויקת), ונשמר בתוצאות.
"""
import itertools
import time
import warnings

import numpy as np
import scipy.linalg
import scipy.sparse as sp
from scipy.sparse.linalg import lsmr

EXACT_MAX_COLUMNS = 20000
LSMR_ITERS = 300


def r2(y, pred):
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def design_matrix(V, n_points, k):
    """אינדיקטור לכל k-יה של חלקים ולכל צירוף של הנקודות שלהם (מטריצה דלילה, שורה למצב)."""
    N, n = V.shape
    combos = list(itertools.combinations(range(n), k))
    cols = np.empty((N, len(combos)), np.int64)
    offset = 0
    for c, combo in enumerate(combos):
        code = np.zeros(N, np.int64)
        for j in combo:
            code = code * n_points[j] + V[:, j]
        cols[:, c] = offset + code
        offset += int(np.prod([n_points[j] for j in combo]))
    X = sp.csr_matrix((np.ones(cols.size), cols.ravel(),
                       np.arange(0, cols.size + 1, len(combos), dtype=np.int64)), shape=(N, offset))
    return X


def _solve(X, y, force_lsmr=False):
    if X.shape[1] <= EXACT_MAX_COLUMNS and not force_lsmr:
        A = (X.T @ X).toarray()
        A[np.diag_indices_from(A)] += 1e-9
        with warnings.catch_warnings():  # העמודות תלויות: האזהרה צפויה, וה-ridge מטפל בזה
            warnings.simplefilter("ignore", scipy.linalg.LinAlgWarning)
            return scipy.linalg.solve(A, X.T @ y, assume_a="pos"), "exact"
    count = np.asarray(X.sum(0)).ravel()
    keep = np.flatnonzero(count)
    scale = 1 / np.sqrt(count[keep])
    r = lsmr(X[:, keep] @ sp.diags(scale), y, atol=1e-12, btol=1e-12, conlim=1e14, maxiter=LSMR_ITERS)
    w = np.zeros(X.shape[1])
    w[keep] = r[0] * scale
    return w, f"lsmr istop={r[1]} iters={r[2]}"


def orthogonality(X, y, w):
    """‖X'r‖ / ‖X'y‖ בעמודות מנורמלות: אפס כשהפתרון הוא ההטלה המדויקת."""
    count = np.asarray(X.sum(0)).ravel()
    count[count == 0] = 1
    return float(np.linalg.norm((X.T @ (y - X @ w)) / np.sqrt(count)) / np.linalg.norm((X.T @ y) / np.sqrt(count)))


def fit_order(V, n_points, d, k, log=print):
    """
    מתאים מודל מסדר k. מחזיר (תחזית, מידע): R², R² בביקורת מעורבבת, מספר עמודות, פותר.
    הביקורת: אותם ערכי מרחק, מעורבבים בין המצבים (seed 1, כמו ברפרנס).
    """
    t = time.time()
    X = design_matrix(V, n_points, k)
    yc = d - d.mean()
    w, solver = _solve(X, yc)
    pred = X @ w + d.mean()
    info = {"params": X.shape[1], "solver": solver, "R2": r2(d, pred), "orthogonality": orthogonality(X, yc, w)}
    if k == 2 and X.shape[1] <= EXACT_MAX_COLUMNS:  # אימות של lsmr מול הפתרון המדויק
        wl, _ = _solve(X, yc, force_lsmr=True)
        info["lsmr_check_R2"] = r2(d, X @ wl + d.mean())
    ys = np.random.default_rng(1).permutation(yc)
    wn, null_solver = _solve(X, ys)
    info["null_R2"] = float(1 - ((ys - X @ wn) ** 2).sum() / (ys ** 2).sum())
    info["null_solver"] = null_solver
    info["null_orthogonality"] = orthogonality(X, ys, wn)
    info["seconds"] = time.time() - t
    log(f"סדר {k}: {info['params']} עמודות, R² {info['R2']:.4%}, ביקורת {info['null_R2']:.4%} "
        f"({solver}, ‖X'r‖ יחסי {info['orthogonality']:.0e}, {info['seconds']:.0f} שניות)")
    return pred, info


def evaluate(pred, dist, nbr, n_rollouts=20000, max_steps=40):
    """
    בחירת מהלך חמדנית לפי התחזית (השכן עם המרחק החזוי הנמוך ביותר), בלי חיפוש:
    שיעור בחירת מהלך אופטימלי, בסך הכול ולפי עומק, ופתרון חמדני מלא ממדגם מצבים.
    """
    N = dist.size
    optimal = dist[nbr] == (dist[:, None] - 1)
    nonzero = dist > 0
    choice = pred[nbr].argmin(1)
    picked = optimal[np.arange(N), choice]
    depths = range(1, int(dist.max()) + 1)

    rng = np.random.default_rng(0)
    start = rng.choice(np.flatnonzero(nonzero), min(n_rollouts, int(nonzero.sum())), replace=False)
    cur = start.copy()
    steps = np.zeros(cur.size, np.int32)
    done = dist[cur] == 0
    for _ in range(max_steps):
        nxt = nbr[cur, pred[nbr[cur]].argmin(1)]
        cur = np.where(done, cur, nxt)
        steps += ~done
        done |= dist[cur] == 0
    return {
        "R2": r2(dist.astype(np.float64), pred),
        "exact_after_rounding": float((np.rint(pred) == dist).mean()),
        "optimal_move_rate": float(picked[nonzero].mean()),
        "optimal_move_rate_by_depth": {k: float(picked[dist == k].mean()) for k in depths},
        "greedy_solve_rate": float(done.mean()),
        "greedy_optimal_solutions": float((done & (steps == dist[start])).mean()),
    }


def random_baseline(dist, nbr):
    """שיעור מהלך אופטימלי בבחירה אקראית: הממוצע של (מהלכים אופטימליים / כל המהלכים)."""
    share = (dist[nbr] == (dist[:, None] - 1)).mean(1)
    nonzero = dist > 0
    return {"overall": float(share[nonzero].mean()),
            "by_depth": {k: float(share[dist == k].mean()) for k in range(1, int(dist.max()) + 1)}}
