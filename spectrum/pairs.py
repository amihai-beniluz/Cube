"""
אילו זוגות חלקים נושאים את המבנה מסדר 2: ⟨R,U⟩, פירמינקס (קידוד רגיל) ו-2×2×2, על כל המצבים.

הכול על Xᵀ·X של מודל סדר 2 (בלוק אחד לכל זוג חלקים) ועל Xᵀy, בלי מעבר נוסף על המצבים:
- ⟨R,U⟩: מ-spectrum/cache/ru_gram2.npy (spectrum/ru_gram.py). פירמינקס ו-2×2×2: BFS ו-Gram כאן.
- סדר 1 (כל החלקים לבד) בנוי מתוך בלוקי הזוגות: אינדיקטור של חלק j בנקודה a = סכום עמודות
  של זוג שמכיל את j, בשורות שבהן j בנקודה a. לכן Gram המורחב [סדר 1 | זוגות] זמין מ-Xᵀ·X.
- R² של קבוצת עמודות = bᵀ G⁺ b / SST, עם y ממורכז (החותך נמצא בכל בלוק).

מדדים לכל זוג:
- alone: R² של הזוג לבדו (ממוצעים לכל צירוף של שני החלקים).
- over_order1: תוספת ה-R² של הזוג מעל מודל סדר 1 המלא (הצעד הראשון של הבחירה קדימה).
- forward_gain, forward_rank: התוספת והמקום בבחירה קדימה.
בחירה קדימה: מתחילים מסדר 1, ובכל צעד מוסיפים את הזוג עם התוספת הגדולה ביותר. מתחזקים את
Xᵀ·X השיורי (אחרי הטלה על מה שכבר נבחר), כך שכל צעד הוא עדכון מדרגה |בלוק|. הבלוק השיורי
סינגולרי (החלקים שלו כבר בסדר 1), ולכן פסאודו-הפכי עם סף 1e-9 על עמודות מנורמלות.
בדיקה: R² אחרי כל הזוגות חייב להתאים להתאמה המדויקת של סדר 2 (results*.json).
אותה בחירה קדימה גם לביקורת (מרחקים מעורבבים, בחירה משלה), כדי לראות כמה בחירה מנפחת.

שכנות, שתי הגדרות:
- share_face: לשני החלקים יש פאה משותפת במצב הפתור (קוביה: אות פאה משותפת; פירמינקס: פאה
  של הטטרהדרון שמכילה את שניהם).
- n_shared_faces: מספר הפאות המשותפות (קוביה: פינה-מקצוע עם 2 = נוגעים; פינה-פינה עם 2 = על
  אותה צלע).
- share_layer: יוצר אחד מזיז את שניהם (⟨R,U⟩: R או U; 2×2×2: U, R, F; פירמינקס: U, R, L, B).

הרצה:  uv run python -m spectrum.pairs   (כ-4.5 דקות, שיא 4GB; אם ה-cache של ⟨R,U⟩ חסר, הוא נבנה קודם:
       BFS כ-9 דקות ו-Gram כ-15 דקות, דרך spectrum.ru_gram)
פלט:   spectrum/results_pairs.json, spectrum/pairs_curve.png
"""
import itertools
import json
import os
import time

import numpy as np

from spectrum.indicator import IndicatorMatrix
from spectrum.puzzles import cube2, cube_ru, pyraminx_no_tips

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
OUT = os.path.join(HERE, "results_pairs.json")
PLOT = os.path.join(HERE, "pairs_curve.png")
EIG_TOL = 1e-9
THRESHOLDS = (0.5, 0.8, 0.9)
NULL_SEED = 1
T0 = time.time()


def log(*args):
    print(f"[{time.time() - T0:6.1f}s]", *args, flush=True)


# ---------------------------------------------------------------- חלקים ושכנות
def cube_pieces(space, generators):
    """שם (אותיות פאות), סוג (C/E) ושכבות יוצרים לכל חלק של הקוביה."""
    from cube_engine import CubeEngine
    eng = CubeEngine(mode="standard")
    # הציר והסימן של U, R, F לפי החלקים שהמהלך מזיז (גם ב-2×2×2 F זמין במנוע)
    letters = {}
    for face, opposite in (("U", "D"), ("R", "L"), ("F", "B")):
        moved = _moved_cubies(eng, face)
        coords = np.array([eng.center_normal(i) for i in moved])
        axis = int(np.flatnonzero((coords == coords[0]).all(0) & (coords[0] != 0))[0])
        sign = int(coords[0, axis])
        letters[(axis, sign)], letters[(axis, -sign)] = face, opposite
    out = []
    for j, p in enumerate(space.pieces):
        c = eng.center_normal(p)
        faces = "".join(letters[(a, int(c[a]))] for a in range(3) if c[a] != 0)
        out.append({"name": faces, "kind": "C" if len(faces) == 3 else "E", "faces": set(faces)})
    _add_layers(space, out, generators)
    return out


def _moved_cubies(eng, name):
    """הקוביות שהמהלך מעביר למשבצת אחרת (במצב standard בלוק = קוביה, כמו ב-puzzles.py)."""
    from structural import monomial_blocks
    src, _ = monomial_blocks(eng.moves[name], eng.block_slices, eng.dim_to_cubie)
    return [t for t, s in enumerate(src) if s != t]


def pyraminx_pieces(space, generators):
    """מקצוע: שני הקודקודים שלו; מרכז צירי: הקודקוד של השכבה שלו. פאה = שלושה קודקודים."""
    from pyraminx_engine import AXIAL_CENTERS, LAYERS, PIECES
    out = []
    for p in space.pieces:
        if p in AXIAL_CENTERS:
            vertex = next(v for v, layer in LAYERS.items() if p in layer)
            verts, kind, name = {vertex}, "A", f"ctr{vertex}"
        else:
            verts, kind, name = set(PIECES[p]), "E", PIECES[p]
        # הפאה שמול קודקוד v מכילה את החלק אם v לא בין הקודקודים שלו
        out.append({"name": name, "kind": kind, "faces": set("URLB") - verts})
    _add_layers(space, out, generators)
    return out


def _add_layers(space, pieces, generators):
    """השכבות: יוצר g מזיז את חלק j אם הנקודה הפתורה שלו משתנה."""
    for j, piece in enumerate(pieces):
        piece["layers"] = {g for g in generators
                           if space.move_tables[space.move_names.index(g)][j][0] != 0}


# ---------------------------------------------------------------- Gram
def full_gram(V, n_points, d, null):
    X = IndicatorMatrix(V, n_points, 2)
    return X.gram(), X.rmatvec(d), X.rmatvec(null)


def augmented(G, b_list, n_points):
    """
    Gram ו-Xᵀy של [סדר 1 | זוגות], מנורמלים לאלכסון 1, בלי עמודות ריקות.
    מחזיר (A, [c לכל y], blocks): blocks[0] = סדר 1, blocks[1 + p] = הזוג p (אינדקסים ב-A).
    """
    n = len(n_points)
    pairs = list(itertools.combinations(range(n), 2))
    widths = [n_points[i] * n_points[j] for i, j in pairs]
    offsets = np.concatenate([[0], np.cumsum(widths)])
    P = int(offsets[-1])
    # M: עמודות סדר 1 כצירוף של עמודות זוג (הזוג הראשון שמכיל את j)
    n1 = int(np.sum(n_points))
    M = np.zeros((P, n1))
    off1 = np.concatenate([[0], np.cumsum(n_points)])
    for j in range(n):
        p = next(q for q, (a, b) in enumerate(pairs) if j in (a, b))
        a, b = pairs[p]
        for code in range(widths[p]):
            pa, pb = divmod(code, n_points[b])
            M[offsets[p] + code, off1[j] + (pa if j == a else pb)] = 1
    GM = G @ M
    A = np.block([[M.T @ GM, GM.T], [GM, G]])
    bs = [np.concatenate([M.T @ b, b]) for b in b_list]
    blocks = [np.arange(n1)] + [n1 + np.arange(offsets[p], offsets[p + 1]) for p in range(len(pairs))]
    count = np.diag(A).copy()
    keep = np.flatnonzero(count > 0)
    new = -np.ones(A.shape[0], np.int64)
    new[keep] = np.arange(keep.size)
    s = 1 / np.sqrt(count[keep])
    A = A[np.ix_(keep, keep)] * s[:, None] * s[None, :]
    bs = [b[keep] * s for b in bs]
    blocks = [new[blk][new[blk] >= 0] for blk in blocks]
    return A, bs, blocks, pairs


def _gain(R, c):
    """cᵀ R⁺ c, וה-W כך ש-R⁺ = W Wᵀ על הטווח (ערכים עצמיים מעל הסף)."""
    w, U = np.linalg.eigh(R)
    ok = w > EIG_TOL
    W = U[:, ok] / np.sqrt(w[ok])
    t = W.T @ c
    return float(t @ t), W, t


def forward(A, c, blocks, sst):
    """
    בחירה קדימה: סדר 1, ואחר כך זוג אחרי זוג. מחזיר (R² של סדר 1, סדר הבחירה, R² מצטבר,
    over_order1 לכל זוג). A ו-c לא משתנים (עובדים על עותק).
    """
    G = A.copy()
    c = c.copy()

    def add(blk):
        gain, W, t = _gain(G[np.ix_(blk, blk)], c[blk])
        T = G[:, blk] @ W
        G[...] -= T @ T.T  # Gram שיורי אחרי הטלה על הבלוק
        c[...] -= T @ t
        return gain

    r2_1 = add(blocks[0]) / sst
    remaining = list(range(len(blocks) - 1))
    first = None
    order, curve = [], [r2_1]
    while remaining:
        gains = [_gain(G[np.ix_(blocks[1 + p], blocks[1 + p])], c[blocks[1 + p]])[0] for p in remaining]
        if first is None:
            first = dict(zip(remaining, np.array(gains) / sst))
        best = remaining[int(np.argmax(gains))]
        curve.append(curve[-1] + add(blocks[1 + best]) / sst)
        order.append(best)
        remaining.remove(best)
    return r2_1, order, curve, first


def analyse(name, G, b, b_null, sums, n_points, pieces, exact):
    N, sy, sy2, sn, sn2 = sums
    sst = sy2 - sy * sy / N
    sst_null = sn2 - sn * sn / N
    counts = np.diag(G).copy()
    # y ממורכז: Xᵀ(y - ȳ) = b - ȳ·n
    bc, bnc = b - sy / N * counts, b_null - sn / N * counts
    A, (c, cn), blocks, pairs = augmented(G, [bc, bnc], n_points)
    log(f"{name}: {len(pairs)} זוגות, {A.shape[0]} עמודות (סדר 1 + זוגות)")

    r2_1, order, curve, over1 = forward(A, c, blocks, sst)
    r2_1n, order_n, curve_n, _ = forward(A, cn, blocks, sst_null)
    full = curve[-1]
    log(f"{name}: סדר 1 {r2_1:.4%}, סדר 2 {full:.4%} (מדויק {exact[1]:.4%} / {exact[2]:.4%}); "
        f"ביקורת {curve_n[-1]:.4%}")
    assert abs(full - exact[2]) < 1e-5 and abs(r2_1 - exact[1]) < 1e-5, (full, exact)

    # alone: ממוצע לכל צירוף בזוג (עמודות לא ריקות של הבלוק)
    off = np.concatenate([[0], np.cumsum([n_points[i] * n_points[j] for i, j in pairs])])
    rank = {p: r + 1 for r, p in enumerate(order)}
    gain = dict(zip(order, np.diff(curve)))
    rows = []
    for p, (i, j) in enumerate(pairs):
        sl = slice(off[p], off[p + 1])
        nz = counts[sl] > 0
        a, bb = pieces[i], pieces[j]
        rows.append({
            "pair": f"{a['name']}-{bb['name']}",
            "type": "".join(sorted(a["kind"] + bb["kind"])),
            "share_face": bool(a["faces"] & bb["faces"]),
            "n_shared_faces": len(a["faces"] & bb["faces"]),
            "share_layer": bool(a["layers"] & bb["layers"]),
            "alone": float((bc[sl][nz] ** 2 / counts[sl][nz]).sum() / sst),
            "over_order1": float(over1[p]),
            "forward_rank": rank[p],
            "forward_gain": float(gain[p]),
        })

    def needed(cur, base, top, f):
        return next(m for m, v in enumerate(cur) if v >= base + f * (top - base) - 1e-12)

    thresholds = {f"{f:.0%}": {"of_total": needed(curve, 0, full, f),
                                "of_interaction": needed(curve, r2_1, full, f)} for f in THRESHOLDS}
    groups = {}
    for key in ("type", "share_face", "share_layer", "type+n_shared_faces"):
        if key == "type+n_shared_faces":
            for r in rows:
                r[key] = f"{r['type']}:{r['n_shared_faces']}"
        for val in sorted({r[key] for r in rows}, key=str):
            sel = [r for r in rows if r[key] == val]
            m80 = thresholds["80%"]["of_total"]
            groups[f"{key}={val}"] = {
                "n": len(sel),
                "over_order1_mean": float(np.mean([r["over_order1"] for r in sel])),
                "forward_gain_sum": float(sum(r["forward_gain"] for r in sel)),
                "share_of_interaction": float(sum(r["forward_gain"] for r in sel) / (full - r2_1)),
                "in_first_80pct": sum(r["forward_rank"] <= m80 for r in sel),
            }
    for r in rows:
        r.pop("type+n_shared_faces")
    return {
        "n_pieces": len(pieces),
        "pieces": [p["name"] for p in pieces],
        "n_pairs": len(pairs),
        "R2_order1": r2_1, "R2_order2": full,
        "curve": curve, "null_curve": curve_n,
        "thresholds": thresholds,
        "pairs": sorted(rows, key=lambda r: r["forward_rank"]),
        "groups": groups,
    }


# ---------------------------------------------------------------- פאזלים
def small_puzzle(make, kind, generators):
    space = make()
    codes, dist, nbr = space.bfs()
    V = space.decode(codes)
    d = dist.astype(np.float64)
    null = d[np.random.default_rng(NULL_SEED).permutation(d.size)]
    G, b, bn = full_gram(V, space.n_points, d, null)
    sums = (d.size, d.sum(), (d * d).sum(), null.sum(), (null * null).sum())
    pieces = (cube_pieces if kind == "cube" else pyraminx_pieces)(space, generators)
    return G, b, bn, sums, space.n_points, pieces


def ru_puzzle():
    from spectrum import ru_gram
    from spectrum.ru_gram import GRAM, RHS
    if not (os.path.exists(GRAM) and os.path.exists(RHS)):
        log("אין Gram של ⟨R,U⟩ ב-cache: בונה (BFS כ-9 דקות אם חסר, ואז Gram כ-15 דקות)")
        ru_gram.main()
    G = np.load(GRAM).astype(np.float64)
    z = np.load(RHS)
    sums = (int(z["n"]), float(z["sum_y"]), float(z["sum_y2"]), float(z["sum_null"]), float(z["sum_null2"]))
    space = cube_ru()
    assert (space.n_points == z["n_points"]).all()
    return G, z["b"], z["b_null"], sums, space.n_points, cube_pieces(space, ["R", "U"])


def exact_r2():
    res = json.load(open(os.path.join(HERE, "results.json")))
    r3 = json.load(open(os.path.join(HERE, "results_3.json")))
    out = {k: {o: res[k]["models"][str(o)]["R2"] for o in (1, 2)} for k in ("cube2", "pyraminx_no_tips")}
    out["cube_ru"] = {o: r3["full"][str(o)]["R2"] for o in (1, 2)}
    return out


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"cube2": ("2×2×2", "#257de0"), "pyraminx_no_tips": ("Pyraminx", "#f47230"),
             "cube_ru": ("⟨R,U⟩", "#00b894")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    for name, res in results.items():
        label, color = style[name]
        x = np.arange(len(res["curve"]))
        y = 100 * np.array(res["curve"])
        yn = 100 * np.array(res["null_curve"])
        axes[0].plot(x, y, "-", color=color, lw=2)
        axes[0].plot(x, yn, "--", color=color, lw=1.2)
        axes[0].annotate(f"{label}  {y[-1]:.1f}%", (x[-1], y[-1]), xytext=(6, 0),
                         textcoords="offset points", va="center", fontsize=9, color="#191919")
        frac = y / y[-1] * 100
        xp = 100 * x / x[-1]
        m = int(np.argmax(frac >= 80 - 1e-9))
        axes[1].plot(xp, frac, "-", color=color, lw=2, label=f"{label} ({x[-1]} pairs; 80% at {m})")
        axes[1].plot([xp[m]], [frac[m]], "o", color=color, ms=8, mec="white", mew=2)
    axes[0].set_ylabel("R² of distance (%)")
    axes[0].set_title("Cumulative R², forward selection of pairs\n(dashed: shuffled control, own selection)",
                      fontsize=10)
    axes[1].set_ylabel("% of full order-2 R²")
    axes[1].set_title("Normalised: % of full order-2 R² vs % of pairs\n(dot: first point ≥ 80%)", fontsize=10)
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    for f in THRESHOLDS:
        axes[1].axhline(100 * f, color="#cccccc", lw=0.8, zorder=0)
    axes[0].set_xlabel("Number of pairs (after all single-piece terms)")
    axes[0].set_xlim(0, 92)
    axes[1].set_xlabel("% of the puzzle's pairs (after all single-piece terms)")
    axes[1].set_xlim(0, 100)
    for ax in axes:
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    log(f"נשמר {path}")


def main():
    if os.environ.get("PAIRS_PLOT_ONLY"):  # רק הגרף, מתוך results_pairs.json
        return plot(json.load(open(OUT)), PLOT)
    exact = exact_r2()
    results = {}
    loaders = {
        "cube2": lambda: small_puzzle(cube2, "cube", ["U", "R", "F"]),
        "pyraminx_no_tips": lambda: small_puzzle(pyraminx_no_tips, "pyraminx", ["U", "R", "L", "B"]),
        "cube_ru": ru_puzzle,
    }
    for name, load in loaders.items():
        G, b, bn, sums, n_points, pieces = load()
        results[name] = analyse(name, G, b, bn, sums, n_points, pieces, exact[name])
        del G
        t = results[name]["thresholds"]
        log(f"{name}: זוגות ל-50/80/90% מהסך: "
            + " / ".join(str(t[k]["of_total"]) for k in t)
            + f"; מתוך {results[name]['n_pairs']}")
    with open(OUT, "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    log(f"נשמר {OUT}")
    plot(results, PLOT)


if __name__ == "__main__":
    main()
