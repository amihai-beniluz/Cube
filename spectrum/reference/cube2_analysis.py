# קוד הרפרנס המקורי של המחקר (2×2×2, לפני מנוע spectrum/), נשמר כמו שהוא.
# שלב 1 שחזר ממנו את התפלגות המרחקים ואת ה-R² (0.4410% / 2.2659% / 11.3936%); ראו RESEARCH.md ו-FINDINGS.md.
# עצמאי (numpy/scipy בלבד, כדקה ושלושה רבעים). שימו לב: נתיב הפלט בסוף הקובץ
# (/home/claude/cube2/results.json) הוא מהסביבה המקורית, ויש לשנות אותו לפני הרצה.
# הרצה:  uv run python spectrum/reference/cube2_analysis.py
"""
2x2x2 cube: full optimal-distance table (half-turn metric) and a test of how
much of the distance function is explained by interactions of k pieces.

State = (corner permutation, corner orientation) with the DBL corner fixed,
so moves are U, R, F (quarter, half, inverse) = 9 moves.
5040 permutations x 729 orientations = 3,674,160 states.

Analysis:
  1. BFS distance table, checked against the known distribution.
  2. Coarse features: distance of the permutation alone, of the orientation alone.
  3. "Interaction order" models: least-squares fit of the distance using
     indicators of (piece -> position+orientation) for single pieces (order 1),
     pairs (order 2) and triples (order 3). For the permutation part this is the
     projection onto low "frequencies" of the group Fourier transform.
  4. For each model: R^2, exact accuracy after rounding, and how often the move
     it picks (greedy, no search) is optimal.
"""
import itertools, json, time, sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr, lsmr
import scipy.linalg

T0 = time.time()
def log(*a):
    print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)

# ---- cubie-level moves (Kociemba corner numbering) ----
# 0 URF, 1 UFL, 2 ULB, 3 UBR, 4 DFR, 5 DLF, 6 DBL, 7 DRB ; DBL (6) never moves.
BASE = {
    "U": ([3, 0, 1, 2, 4, 5, 6, 7], [0, 0, 0, 0, 0, 0, 0, 0]),
    "R": ([4, 1, 2, 0, 7, 5, 6, 3], [2, 0, 0, 1, 1, 0, 0, 2]),
    "F": ([1, 5, 2, 3, 0, 4, 6, 7], [1, 2, 0, 0, 2, 1, 0, 0]),
}
def mul(a, b):  # apply b after a
    acp, aco = a; bcp, bco = b
    return ([acp[bcp[i]] for i in range(8)],
            [(aco[bcp[i]] + bco[i]) % 3 for i in range(8)])
ID = (list(range(8)), [0] * 8)
MOVES, NAMES = [], []
for f in "URF":
    m = ID
    for k, suf in enumerate(["", "2", "'"]):
        m = mul(m, BASE[f]); MOVES.append(m); NAMES.append(f + suf)

POS = [0, 1, 2, 3, 4, 5, 7]                     # movable positions / pieces
perms = list(itertools.permutations(POS))       # cp restricted to POS
prank = {p: i for i, p in enumerate(perms)}
def perm_full(p):
    cp = [0] * 8; cp[6] = 6
    for i, pos in enumerate(POS): cp[pos] = p[i]
    return cp
def ori_full(o):  # o in 0..728 -> co over 8 positions (co[6]=0, co[7] by parity)
    co = [0] * 8; s = 0
    for i, pos in enumerate(POS[:-1]):
        co[pos] = o // 3 ** i % 3; s += co[pos]
    co[7] = (-s) % 3
    return co
def ori_rank(co):
    return sum(co[pos] * 3 ** i for i, pos in enumerate(POS[:-1]))

NP, NO = len(perms), 729
N = NP * NO
# permutation and orientation evolve independently under these moves
Pmove = np.zeros((NP, 9), np.int32)
Omove = np.zeros((NO, 9), np.int32)
for i, p in enumerate(perms):
    cp = perm_full(p)
    for m, (mcp, _) in enumerate(MOVES):
        ncp = [cp[mcp[j]] for j in range(8)]
        Pmove[i, m] = prank[tuple(ncp[pos] for pos in POS)]
for o in range(NO):
    co = ori_full(o)
    for m, (mcp, mco) in enumerate(MOVES):
        Omove[o, m] = ori_rank([(co[mcp[j]] + mco[j]) % 3 for j in range(8)])
p0 = prank[tuple(POS)]; o0 = 0
log("move tables built")

# ---- 1. BFS over the full state space ----
def bfs(nbr_fn, n, start):
    d = np.full(n, -1, np.int8); d[start] = 0
    frontier = np.array([start], np.int64); k = 0
    while frontier.size:
        nb = nbr_fn(frontier).ravel()
        nb = np.unique(nb[d[nb] < 0])
        k += 1; d[nb] = k; frontier = nb
    return d

def nbr_full(idx):
    p, o = idx // NO, idx % NO
    return Pmove[p] .astype(np.int64) * NO + Omove[o]

dist = bfs(nbr_full, N, p0 * NO + o0)
counts = np.bincount(dist).tolist()
KNOWN = [1, 9, 54, 321, 1847, 9992, 50136, 227536, 870072, 1887748, 623800, 2644]
assert counts == KNOWN, counts
log("BFS done, distribution matches known HTM figures:", counts)

idx_all = np.arange(N, dtype=np.int64)
NBR = (Pmove[idx_all // NO].astype(np.int64) * NO + Omove[idx_all % NO])  # N x 9
d = dist.astype(np.float64)
dnb = dist[NBR]                                   # N x 9 neighbour distances
optimal_mask = dnb == (dist[:, None] - 1)        # which moves are optimal
n_opt = optimal_mask.sum(1)
nonzero = dist > 0
log("neighbour table built")

def entropy(x):
    c = np.bincount(x); c = c[c > 0] / c.sum()
    return float(-(c * np.log2(c)).sum())
def cond_entropy(y, key):   # H(y | key)
    k = np.unique(key, return_inverse=True)[1]
    joint = k.astype(np.int64) * 32 + y
    return entropy(joint) - entropy(k)

results = {"n_states": N, "distribution": counts,
           "H_dist_bits": entropy(dist),
           "mean_optimal_moves": float(n_opt[nonzero].mean()),
           "share_unique_optimal_move": float((n_opt[nonzero] == 1).mean())}

# ---- 2. coarse features ----
pd_ = bfs(lambda i: Pmove[i], NP, p0)            # permutation-only distance
od_ = bfs(lambda i: Omove[i], NO, o0)            # orientation-only distance
P_IDX, O_IDX = idx_all // NO, idx_all % NO
fp, fo = pd_[P_IDX], od_[O_IDX]
lb = np.maximum(fp, fo)
def r2(pred): return float(1 - ((d - pred) ** 2).sum() / ((d - d.mean()) ** 2).sum())
def cond_mean(key):
    k, inv = np.unique(key, return_inverse=True)
    s = np.bincount(inv, weights=d); c = np.bincount(inv)
    return (s / c)[inv]
coarse = {}
for name, key in [("perm_dist", fp), ("ori_dist", fo),
                  ("max(perm,ori)", lb),
                  ("(perm_dist, ori_dist)", fp.astype(np.int32) * 16 + fo)]:
    cm = cond_mean(key)
    coarse[name] = {"R2_best_possible": r2(cm),
                    "H_dist_given_bits": cond_entropy(dist, key)}
coarse["lower_bound_exact_share"] = float((lb == dist).mean())
results["coarse_features"] = coarse
log("coarse features:", json.dumps(coarse, indent=None))

# ---- 3. interaction-order models ----
# piece j (POS[j]) -> slot value = position_index*3 + orientation  (21 values)
cp_tab = np.array([perm_full(p) for p in perms], np.int8)       # cp[i] = piece at pos i
inv_tab = np.zeros((NP, 8), np.int8)
for i in range(NP):
    for pos in range(8): inv_tab[i, cp_tab[i, pos]] = pos
co_tab = np.array([ori_full(o) for o in range(NO)], np.int8)
posmap = np.full(8, -1, np.int8)
for k, pos in enumerate(POS): posmap[pos] = k
V = np.empty((N, 7), np.int16)
for j, piece in enumerate(POS):
    where = inv_tab[P_IDX, piece]                               # position of piece
    V[:, j] = posmap[where].astype(np.int16) * 3 + co_tab[O_IDX, where]
log("slot values built")

yc = d - d.mean()
models = {}
NULL = {}
def fit_order(k, iters):
    combos = list(itertools.combinations(range(7), k))
    width = 21 ** k
    cols = np.empty((N, len(combos)), np.int32)
    for c, combo in enumerate(combos):
        code = np.zeros(N, np.int32)
        for j in combo: code = code * 21 + V[:, j]
        cols[:, c] = c * width + code
    ncol = len(combos) * width
    X = sp.csr_matrix((np.ones(cols.size, np.float64), cols.ravel(),
                       np.arange(0, cols.size + 1, len(combos), dtype=np.int64)),
                      shape=(N, ncol))
    del cols
    t = time.time()
    def solve(y):
        if ncol <= 20000:      # exact projection via normal equations (+tiny ridge)
            A = (X.T @ X).toarray(); A[np.diag_indices_from(A)] += 1e-9
            w = scipy.linalg.solve(A, X.T @ y, assume_a="pos")
            info = "exact"
        else:
            r = lsmr(X, y, atol=1e-12, btol=1e-12, conlim=1e14, maxiter=iters)
            w = r[0]; info = f"lsmr istop={r[1]} iters={r[2]} |A'r|={r[5]:.1e}"
        return w, info
    w, info = solve(yc)
    pred = X @ w + d.mean()
    log(f"order {k}: {ncol} columns, {info}, {time.time()-t:.0f}s")
    if k == 2 and ncol <= 20000:   # validate the iterative solver against the exact one
        r = lsmr(X, yc, atol=1e-12, btol=1e-12, conlim=1e14, maxiter=iters)
        log(f"order 2 solver check: exact R2 {r2(pred):.5f}, lsmr R2 {r2(X @ r[0] + d.mean()):.5f}")
    ys = np.random.default_rng(1).permutation(yc)   # null control
    wn, info = solve(ys)
    rn = 1 - ((ys - X @ wn) ** 2).sum() / (ys ** 2).sum()
    NULL[k] = float(rn)
    log(f"order {k}: null-control R2 {rn:.4f} ({info})")
    return pred, ncol

def evaluate(name, pred, ncol):
    pr = np.rint(pred).astype(np.int16)
    # greedy move choice: neighbour with smallest predicted distance
    choice = pred[NBR].argmin(1)
    picked_opt = optimal_mask[np.arange(N), choice]
    by_depth = {int(k): float(picked_opt[dist == k].mean()) for k in range(1, 12)}
    # greedy rollouts from a random sample, at most 40 moves
    rng = np.random.default_rng(0)
    start = rng.choice(np.where(nonzero)[0], 20000, replace=False)
    cur = start.copy(); steps = np.zeros(cur.size, np.int32); done = dist[cur] == 0
    for s in range(40):
        nxt = NBR[cur, pred[NBR[cur]].argmin(1)]
        cur = np.where(done, cur, nxt); steps += ~done; done |= dist[cur] == 0
    ok = done
    models[name] = {
        "params": ncol, "R2": r2(pred),
        "exact_after_rounding": float((pr == dist).mean()),
        "optimal_move_rate": float(picked_opt[nonzero].mean()),
        "optimal_move_rate_by_depth": by_depth,
        "greedy_solve_rate": float(ok.mean()),
        "greedy_excess_moves_when_solved": float((steps[ok] - dist[start][ok]).mean()) if ok.any() else None,
        "greedy_optimal_solutions": float((steps[ok] == dist[start][ok]).mean() * ok.mean()),
    }
    log(name, {k: v for k, v in models[name].items() if k != "optimal_move_rate_by_depth"})

evaluate("max(perm,ori) lower bound", lb.astype(np.float64) + 1e-3 * fo, 0)
max_order = int(sys.argv[1]) if len(sys.argv) > 1 else 3
for k, iters in [(1, 300), (2, 300), (3, 300)][:max_order]:
    pred, ncol = fit_order(k, iters)
    evaluate(f"order {k}", pred, ncol)
    del pred
results["models"] = models
results["null_control_R2"] = NULL
results["seconds"] = time.time() - T0
json.dump(results, open("/home/claude/cube2/results.json", "w"), indent=1)
log("saved results.json")
