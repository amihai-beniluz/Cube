"""
מודלים מסדר k: ריבועים פחותים של המרחק על אינדיקטורים של (משבצת, אוריינטציה)
לכל k-יה של חלקים. הסדרים מקוננים (כל אינדיקטור מסדר k הוא סכום של אינדיקטורים מסדר k+1).

לקחים טכניים (RESEARCH.md): lsqr עם float32 לא יציב, כי העמודות תלויות זו בזו.
עד 20,000 עמודות: פתרון מדויק דרך משוואות נורמליות עם ridge של 1e-9 (על עמודות מנורמלות).
מעבר לזה: lsmr ב-float64, שמאומת מול הפתרון המדויק בסדר 2. העמודות מנורמלות לפני lsmr
(עמודה ריקה מושמטת): זו אותה הטלה, אבל בלי נרמול ההערכה הפנימית של lsmr ל-|A'r| לא
יורדת, ועם נרמול הוא מתכנס ל-‖X'r‖ של כ-1e-11 תוך עשרות איטרציות. את ההתכנסות בודקים
ישירות: orthogonality = ‖X'r‖ / ‖X'y‖ (אפס בהטלה מדויקת), ונשמר בתוצאות.

משקל לפי עומק (שלב 2ב, אבחון בלבד; המדד הראשי הוא R² הלא-ממושקל מול ביקורת): ריבועים
פחותים ממושקלים, שבהם לכל עומק משקל כולל שווה. פותרים את הבעיה הלא-ממושקלת על √w·X
ו-√w·y. R²_w = 1 - Σw(y-ŷ)² / Σw(y-ȳ_w)². על כל הנתונים המדד הזה חסר ערך (הביקורת
מגיעה ל-90%, כי עומקים קטנים מקבלים משקל עצום), ולכן fit_weighted_holdout מודד אותו
על מצבים שמורים, בלי עומקים קטנים.
"""
import itertools
import time
import warnings

import numpy as np
import scipy.linalg
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, aslinearoperator, lsmr

from spectrum.indicator import IndicatorMatrix

EXACT_MAX_COLUMNS = 20000
LSMR_ITERS = 300
# יעד ההתכנסות: ‖X'r‖ / ‖X'y‖ בעמודות מנורמלות. מתחת אליו ההתאמה נחשבת הטלה מדויקת.
CONVERGENCE = 1e-10
LSMR_CONTINUE_ITERS = 1000
LSMR_MAX_ROUNDS = 6
# סף מקל (שלב 2ב, רק ל-relative_both סדר 3): עוצרים כשה-R² לא זז ביותר מ-r2_tol לאורך
# window איטרציות רצופות, וגם ‖X'r‖ יחסי ≤ orth_tol
RELAXED_STOP = {"window": 100, "r2_tol": 1e-5, "orth_tol": 1e-6, "max_iters": 6000}


def r2(y, pred, w=None):
    """R² (או R²_w, כשנותנים משקלים)."""
    if w is None:
        w = np.ones_like(y)
    mean = (w * y).sum() / w.sum()
    return float(1 - (w * (y - pred) ** 2).sum() / (w * (y - mean) ** 2).sum())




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
    """
    ריבועים פחותים על העמודות המנורמלות (עמודה ריקה מושמטת). ה-ridge של 1e-9 יחסי לאלכסון
    של 1, ולכן לא תלוי בגודל המשקלים (במשקל לפי עומק למצב הפתור יש משקל של עשרות אלפים).
    """
    count = np.asarray(X.multiply(X).sum(0)).ravel()  # ‖עמודה‖² (במטריצה ממושקלת זה לא מספר המצבים)
    keep = np.flatnonzero(count)
    scale = 1 / np.sqrt(count[keep])
    Xn = X[:, keep] @ sp.diags(scale)
    w = np.zeros(X.shape[1])
    if X.shape[1] <= EXACT_MAX_COLUMNS and not force_lsmr:
        A = (Xn.T @ Xn).toarray()
        A[np.diag_indices_from(A)] += 1e-9
        with warnings.catch_warnings():  # העמודות תלויות: האזהרה צפויה, וה-ridge מטפל בזה
            warnings.simplefilter("ignore", scipy.linalg.LinAlgWarning)
            factor = scipy.linalg.cho_factor(A)
        # עידון איטרטיבי: כל צעד מקטין את ההטיה של ה-ridge, עד ‖X'r‖ יחסי של כ-1e-12
        x = np.zeros(keep.size)
        for _ in range(4):
            x += scipy.linalg.cho_solve(factor, Xn.T @ (y - Xn @ x))
        w[keep] = x * scale
        return w, "exact"
    x, solver, _ = _lsmr_converged(Xn, y)
    w[keep] = x * scale
    return w, solver


def _with_progress(A, first=50, every=250):
    """עוטף LinearOperator: מדפיס זמן לאיטרציה (איטרציה = matvec + rmatvec) אחרי first ואז כל every."""
    state = {"n": 0, "t0": time.time()}

    def rmatvec(u):
        out = A.rmatvec(u)
        state["n"] += 1
        n = state["n"]
        if n == first or (n > first and n % every == 0):
            per = (time.time() - state["t0"]) / n
            print(f"         lsmr: {n} איטרציות, {per:.2f} שניות לאיטרציה", flush=True)
        return out

    return LinearOperator(A.shape, matvec=A.matvec, rmatvec=rmatvec, dtype=np.float64)


def _lsmr_relaxed(A, y, rule):
    """
    lsmr בחתיכות של rule["window"] איטרציות, כל אחת ממשיכה מהפתרון הקודם (x0).
    ב-LSMR ‖r‖ לא עולה לאורך הריצה, וגם המשך מ-x0 מתחיל מאותו ‖r‖, ולכן ה-R² מונוטוני:
    השינוי בין שתי בדיקות הוא השינוי המקסימלי בתוך החלון, והבדיקה בגבולות החלון מדויקת.
    """
    A = _with_progress(aslinearoperator(A))
    yy = y @ y
    norm = np.linalg.norm(A.rmatvec(y))
    x, iters, prev = np.zeros(A.shape[1]), 0, None
    while iters < rule["max_iters"]:
        r = lsmr(A, y, atol=1e-14, btol=1e-14, conlim=1e16, maxiter=rule["window"], x0=x)
        x, iters = r[0], iters + r[2]
        res = y - A.matvec(x)
        r2_now = 1 - res @ res / yy
        orth = float(np.linalg.norm(A.rmatvec(res)) / norm)
        print(f"         סף מקל: {iters} איטרציות, R² {r2_now:.6%}, ‖X'r‖ יחסי {orth:.1e}", flush=True)
        if prev is not None and abs(r2_now - prev) <= rule["r2_tol"] and orth <= rule["orth_tol"]:
            break
        prev = r2_now
    return x, f"lsmr relaxed stop iters={iters}", orth


def _lsmr_converged(A, y):
    """
    lsmr על A (מטריצה או LinearOperator, עמודות מנורמלות) עד ‖A'r‖ / ‖A'y‖ ≤ CONVERGENCE.
    בקידוד היחסי של הפירמינקס lsmr נעצר ב-300 איטרציות לפני היעד: ממשיכים מהפתרון האחרון.
    מחזיר (פתרון, תיאור הפותר, אורתוגונליות).
    """
    A = _with_progress(aslinearoperator(A))
    r = lsmr(A, y, atol=1e-12, btol=1e-12, conlim=1e14, maxiter=LSMR_ITERS)
    x, iters = r[0], r[2]
    norm = np.linalg.norm(A.rmatvec(y))
    orth = np.linalg.norm(A.rmatvec(y - A.matvec(x))) / norm
    for _ in range(LSMR_MAX_ROUNDS):
        if orth <= CONVERGENCE:
            break
        r = lsmr(A, y, atol=1e-14, btol=1e-14, conlim=1e16, maxiter=LSMR_CONTINUE_ITERS, x0=x)
        x, iters = r[0], iters + r[2]
        orth = np.linalg.norm(A.rmatvec(y - A.matvec(x))) / norm
    return x, f"lsmr istop={r[1]} iters={iters}", float(orth)


class _SparseDesign:
    """מטריצת התכנון כ-CSR (עד EXACT_MAX_COLUMNS עמודות: פתרון מדויק)."""

    def __init__(self, X):
        self.X, self.shape = X, X.shape

    def predict(self, beta):
        return self.X @ beta

    def solve(self, y, row_scale=None, force_lsmr=False):
        """ריבועים פחותים של y (כבר מוכפל ב-row_scale) על diag(row_scale)·X."""
        Xs = self.X if row_scale is None else sp.diags(row_scale) @ self.X
        beta, solver = _solve(Xs, y, force_lsmr)
        return beta, solver, orthogonality(Xs, y, beta)


class _IndicatorDesign:
    """מטריצת התכנון כאינדקסים בלבד (spectrum/indicator.py), עם lsmr: לסדרים גבוהים."""

    def __init__(self, Xi):
        self.Xi, self.shape = Xi, Xi.shape

    def predict(self, beta):
        return self.Xi.matvec(beta)

    def solve(self, y, row_scale=None, force_lsmr=True, relaxed=None):
        sq = self.Xi.column_sq_norms(row_scale)
        scale = np.zeros(sq.size)
        scale[sq > 0] = 1 / np.sqrt(sq[sq > 0])  # עמודה ריקה: סקאלה 0, כלומר מושמטת
        A = self.Xi.operator(row_scale, scale)
        x, solver, orth = _lsmr_relaxed(A, y, relaxed) if relaxed else _lsmr_converged(A, y)
        return x * scale, solver, orth


def n_columns(n_points, k):
    return sum(int(np.prod([n_points[j] for j in c])) for c in itertools.combinations(range(len(n_points)), k))


def design(V, n_points, k):
    """מטריצת התכנון של סדר k: CSR לפתרון מדויק, או אינדיקטורים בלי data מעבר ל-EXACT_MAX_COLUMNS."""
    if n_columns(n_points, k) <= EXACT_MAX_COLUMNS:
        return _SparseDesign(design_matrix(V, n_points, k))
    return _IndicatorDesign(IndicatorMatrix(V, n_points, k))


def orthogonality(X, y, w):
    """‖X'r‖ / ‖X'y‖ בעמודות מנורמלות: אפס כשהפתרון הוא ההטלה המדויקת."""
    count = np.asarray(X.multiply(X).sum(0)).ravel()
    count[count == 0] = 1
    return float(np.linalg.norm((X.T @ (y - X @ w)) / np.sqrt(count)) / np.linalg.norm((X.T @ y) / np.sqrt(count)))


def fit_order(V, n_points, d, k, log=print, relaxed=None):
    """
    מתאים מודל מסדר k. מחזיר (תחזית, מידע): R², R² בביקורת מעורבבת, מספר עמודות, פותר.
    הביקורת: אותם ערכי מרחק, מעורבבים בין המצבים (seed 1, כמו ברפרנס).
    relaxed: כלל עצירה מקל (RELAXED_STOP) להתאמה ולביקורת, רק במסלול האינדיקטורים.
    """
    t = time.time()
    D = design(V, n_points, k)
    if relaxed and not isinstance(D, _IndicatorDesign):
        raise ValueError("סף מקל רק בהתאמה גדולה (מסלול האינדיקטורים)")
    kw = {"relaxed": relaxed} if relaxed else {}
    yc = d - d.mean()
    w, solver, orth = D.solve(yc, **kw)
    pred = D.predict(w) + d.mean()
    info = {"params": D.shape[1], "solver": solver, "R2": r2(d, pred), "orthogonality": orth}
    if relaxed:
        info["stop_rule"] = dict(relaxed)
    if k == 2 and isinstance(D, _SparseDesign):  # אימות של lsmr מול הפתרון המדויק
        wl, _, _ = D.solve(yc, force_lsmr=True)
        info["lsmr_check_R2"] = r2(d, D.predict(wl) + d.mean())
    ys = np.random.default_rng(1).permutation(yc)
    wn, null_solver, null_orth = D.solve(ys, **kw)
    info["null_R2"] = float(1 - ((ys - D.predict(wn)) ** 2).sum() / (ys ** 2).sum())
    info["null_solver"] = null_solver
    info["null_orthogonality"] = null_orth
    info["seconds"] = time.time() - t
    log(f"סדר {k}: {info['params']} עמודות, R² {info['R2']:.4%}, ביקורת {info['null_R2']:.4%} "
        f"({solver}, ‖X'r‖ יחסי {info['orthogonality']:.0e}, {info['seconds']:.0f} שניות)")
    return pred, info


def fit_weighted_holdout(V, n_points, dist, k, log=print, min_states=1000, test_share=0.2, seed=2):
    """
    אבחון ממושקל (שלב 2ב): לכל עומק עם min_states מצבים לפחות משקל כולל שווה, ועומקים
    קטנים יותר מקבלים משקל 0 (לא בהתאמה ולא במדד). המצבים מחולקים אקראית ל-80% אימון
    ו-20% בדיקה; מתאימים על האימון ומדווחים R²_w על הבדיקה. בביקורת מערבבים את המרחקים
    בין כל המצבים, המשקל עובר עם הערך, והחלוקה לאימון ובדיקה נשארת אותה חלוקה.
    מחזיר (תחזית לכל המצבים, מידע).
    """
    t = time.time()
    D = design(V, n_points, k)
    d = dist.astype(np.float64)
    counts = np.bincount(dist)
    big = counts[dist] >= min_states
    w = np.where(big, 1 / counts[dist], 0.0)
    w /= w[big].mean()
    test = np.zeros(d.size, bool)
    test[np.random.default_rng(seed).permutation(d.size)[:int(round(test_share * d.size))]] = True

    def fit(y, wy):
        # שורה שלא באימון מקבלת משקל 0: אותה הטלה כמו חיתוך השורות, בלי עותק של המטריצה
        train = ~test & (wy > 0)
        mean = (wy[train] * y[train]).sum() / wy[train].sum()
        s = np.where(train, np.sqrt(wy), 0.0)
        beta, solver, orth = D.solve(s * (y - mean), row_scale=s)
        pred = D.predict(beta) + mean
        held = test & (wy > 0)
        return pred, {"R2_w_test": r2(y[held], pred[held], wy[held]),
                      "R2_w_train": r2(y[train], pred[train], wy[train]),
                      "solver": solver, "orthogonality": orth}

    pred, real = fit(d, w)
    perm = np.random.default_rng(1).permutation(d.size)
    _, null = fit(d[perm], w[perm])
    info = {"params": D.shape[1], "min_states": min_states, "test_share": test_share,
            "depths_weighted": [int(x) for x in np.flatnonzero(counts >= min_states)],
            **real, "null": null, "seconds": time.time() - t}
    log(f"סדר {k} (ממושקל, בדיקה): R²_w {real['R2_w_test']:.4%} (אימון {real['R2_w_train']:.4%}), "
        f"ביקורת {null['R2_w_test']:.4%} ({real['solver']}, ‖X'r‖ יחסי {real['orthogonality']:.0e}, "
        f"{info['seconds']:.0f} שניות)")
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
