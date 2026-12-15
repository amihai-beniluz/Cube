"""
שלב 3: ⟨R,U⟩ של 3×3×3 (73,483,200 מצבים), קידוד רגיל בלבד (המרכזים לא זזים ממקומם).

- סדרים 1-2 על כל המצבים: פתרון מדויק דרך Xᵀ·X שנצבר בחתיכות (spectrum/large.py).
- סדר 3 על מדגם של 5 מיליון מצבים, ובדיקת רגישות על 2 מיליון (חלק מאותו מדגם): lsmr עם
  הסף המקל (RELAXED_STOP). המדד הראשי: R² על 2 מיליון מצבים שמורים (זרים למדגם) מול ביקורת
  על אותם מצבים. גם סדרים 1-2 מותאמים על מדגם ה-5 מיליון, כבדיקה לשיטת הדגימה.
- ביקורת: המרחקים מעורבבים בין כל המצבים (seed 1). בהתאמה על מדגם היא מאומנת על המדגם
  ונמדדת על המצבים השמורים, עם הערכים המעורבבים שלהם.
- לכל תוצאה גם "נטו" = R² פחות ביקורת.
- מהלך אופטימלי לפי עומק ופתרון חמדני: על כל המצבים, מתחזית בחתיכות.

כל התאמה נשמרת מיד ל-spectrum/results_3.json; ה-BFS, טבלת המצבים והמקדמים נשמרים
ב-spectrum/cache/ (מחוץ ל-git), וריצה חוזרת ממשיכה מהנקודה האחרונה.

הרצה:  uv run python -m spectrum.run_3
"""
import json
import os
import resource
import time

import numpy as np

from spectrum import large
from spectrum.models import RELAXED_STOP, r2
from spectrum.puzzles import CUBE_RU_STATES, cube_ru

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_3.json")
CACHE = os.path.join(HERE, "cache")
HOLDOUT = 2_000_000
SAMPLES = {"sample_5M": 5_000_000, "sample_2M": 2_000_000}
SPLIT_SEED, NULL_SEED = 3, 1
T0 = time.time()


def log(*args):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
    print(f"[{time.time() - T0:7.1f}s | שיא {rss:.1f}GB]", *args, flush=True)


def save(results):
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    os.replace(tmp, OUT)


def cached(name, compute, mmap=False):
    """מערך numpy מ-spectrum/cache, או מחושב ונשמר."""
    path = os.path.join(CACHE, name + ".npy")
    if os.path.exists(path):
        return np.load(path, mmap_mode="r" if mmap else None)
    arr = compute()
    os.makedirs(CACHE, exist_ok=True)
    np.save(path + ".tmp.npy", arr)
    os.replace(path + ".tmp.npy", path)
    return np.load(path, mmap_mode="r") if mmap else arr


def state_space():
    """codes, dist, nbr (nbr ממופה מהדיסק), V (uint8: נקודה לכל חלק), n_points."""
    space = cube_ru()
    if not os.path.exists(os.path.join(CACHE, "ru_nbr.npy")):
        t = time.time()
        codes, dist, nbr = space.bfs()
        assert codes.size == CUBE_RU_STATES, codes.size
        cached("ru_codes", lambda: codes)
        cached("ru_dist", lambda: dist)
        cached("ru_nbr", lambda: nbr)
        log(f"BFS: {codes.size} מצבים, {time.time() - t:.0f} שניות")
        del codes, nbr
    codes = cached("ru_codes", None)
    dist = cached("ru_dist", None)
    nbr = cached("ru_nbr", None, mmap=True)
    assert codes.size == CUBE_RU_STATES

    def decode():
        V = np.empty((codes.size, len(space.pieces)), np.uint8)
        for a in range(0, codes.size, large.CHUNK):
            V[a:a + large.CHUNK] = space.decode(codes[a:a + large.CHUNK])
        return V
    V = cached("ru_V", decode)
    del codes
    return dist, nbr, V, space.n_points


def main():
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if results:
        log(f"ממשיך מ-{OUT}")
    results.update({"complete": False, "relaxed_stop_order_3": RELAXED_STOP,
                    "holdout": HOLDOUT, "samples": SAMPLES})

    dist, nbr, V, n_points = state_space()
    N = dist.size
    results["distribution"] = np.bincount(dist).tolist()
    results["pieces_points"] = n_points.tolist()
    d = dist.astype(np.float64)
    null = d[np.random.default_rng(NULL_SEED).permutation(N)]
    perm = np.random.default_rng(SPLIT_SEED).permutation(N)
    holdout = np.sort(perm[:HOLDOUT])
    samples = {name: np.sort(perm[HOLDOUT:HOLDOUT + n]) for name, n in SAMPLES.items()}  # 2M ⊂ 5M
    del perm
    log(f"{N} מצבים, {len(n_points)} חלקים, נקודות {n_points.tolist()}")

    # --- סדרים 1-2 על כל המצבים ---
    full = results.setdefault("full", {})
    for k in (1, 2):
        if str(k) in full:
            log(f"כל המצבים, סדר {k}: כבר שמור")
            continue
        real, ctrl = large.exact_fit(V, n_points, k, np.arange(N), [d, null], log=log)
        info = dict(real["info"], null_R2=ctrl["info"]["R2"], null_orthogonality=ctrl["info"]["orthogonality"])
        info["net"] = info["R2"] - info["null_R2"]
        del ctrl
        info.update(large.evaluate(real["pred"], dist, nbr))
        full[str(k)] = info
        save(results)
        log(f"כל המצבים, סדר {k}: R² {info['R2']:.4%}, ביקורת {info['null_R2']:.4%}, "
            f"‖X'r‖ {info['orthogonality']:.0e}, מהלך אופטימלי {info['optimal_move_rate']:.1%}")
        del real

    # --- מדגמים ---
    for name, idx in samples.items():
        out = results.setdefault(name, {})
        orders = (1, 2, 3) if name == "sample_5M" else (3,)
        for k in orders:
            if str(k) in out:
                log(f"{name}, סדר {k}: כבר שמור")
                continue
            t = time.time()
            if k < 3:
                real, ctrl = large.exact_fit(V, n_points, k, idx, [d[idx], null[idx]], log=log)
                fits = {"real": (real["beta"], real["mu"], real["info"]),
                        "null": (ctrl["beta"], ctrl["mu"], ctrl["info"])}
                for f in fits.values():
                    f[2]["R2_train"] = f[2].pop("R2")
            else:
                fits = {}
                for which, y in (("real", d), ("null", null)):
                    path = os.path.join(CACHE, f"beta_{name}_{k}_{which}.npy")
                    if os.path.exists(path):
                        beta = np.load(path)
                        fit_info = json.load(open(path[:-4] + ".json"))
                        mu = fit_info.pop("mu")
                        log(f"{name}, סדר {k}, {which}: מקדמים שמורים")
                    else:
                        log(f"{name}, סדר {k}, {which}: lsmr על {idx.size} מצבים")
                        beta, mu, fit_info = large.sample_fit(V, n_points, k, idx, y[idx])
                        np.save(path, beta)
                        json.dump(dict(fit_info, mu=mu), open(path[:-4] + ".json", "w"))
                    fits[which] = (beta, mu, fit_info)
            info = dict(fits["real"][2])
            info["null_R2_train"] = fits["null"][2]["R2_train"]
            info["null_orthogonality"] = fits["null"][2]["orthogonality"]
            info["null_solver"] = fits["null"][2]["solver"]
            info["R2_holdout"] = r2(d[holdout], large.predict(V, n_points, k, holdout, *fits["real"][:2]))
            info["null_R2_holdout"] = r2(null[holdout], large.predict(V, n_points, k, holdout, *fits["null"][:2]))
            info["net_holdout"] = info["R2_holdout"] - info["null_R2_holdout"]
            info["net_train"] = info["R2_train"] - info["null_R2_train"]
            pred_all = large.predict(V, n_points, k, np.arange(N), *fits["real"][:2])
            info.update(large.evaluate(pred_all, dist, nbr))
            info["seconds"] = time.time() - t
            out[str(k)] = info
            save(results)
            log(f"{name}, סדר {k}: R² שמורים {info['R2_holdout']:.4%} (ביקורת {info['null_R2_holdout']:.4%}, "
                f"נטו {info['net_holdout']:.4%}); אימון {info['R2_train']:.4%}; ‖X'r‖ {info['orthogonality']:.0e}; "
                f"מהלך אופטימלי {info['optimal_move_rate']:.1%}")
            del pred_all, fits

    results["complete"] = True
    save(results)
    log(f"הושלם, נשמר {OUT}")


if __name__ == "__main__":
    main()
