"""
שלב 2ב: שתי בדיקות לפני שלב 3.

1. מערכת ייחוס (פירמינקס): הקידוד הרגיל מול מקצועות שנמדדים ביחס למרכזים השכנים
   (spectrum/frames.py). relative_second לא מורץ: הסיבוב (U B)(R L) של הפירמינקס הופך את
   הסדר U, R, L, B, ולכן מעביר את first ל-second (אותם R² בדיוק, ראו RESEARCH.md).
2. משקל לפי עומק, כאבחון בלבד: לכל עומק עם 1000 מצבים לפחות משקל כולל שווה, התאמה על
   80% מהמצבים ו-R²_w על 20% השמורים, גם לביקורת. עומקים קטנים מדווחים בנפרד.
המדד הראשי נשאר R² הלא-ממושקל מול ביקורת. כל התאמה חייבת להגיע ל-‖X'r‖ יחסי ≤ 1e-10.

הרצה:  uv run python -m spectrum.run_2b   (כשעה)
פלט:   spectrum/results_2b.json

כל התאמה נשמרת לקובץ מיד כשהיא מסתיימת (כתיבה לקובץ זמני והחלפה, כך שעצירה באמצע
כתיבה לא משחיתה אותו). ריצה חוזרת מדלגת על כל התאמה שכבר שמורה וממשיכה מהבאה.
התוצאות זהות להרצה רציפה: כל הערבובים והחלוקות נקבעים ב-seed קבוע. "complete" בקובץ
אומר אם כל ההתאמות הסתיימו. להתחלה מאפס: למחוק את הקובץ.
"""
import json
import os
import time

import numpy as np

from spectrum.frames import pyraminx_relative
from spectrum.models import CONVERGENCE, RELAXED_STOP, evaluate, fit_order, fit_weighted_holdout
from spectrum.puzzles import CUBE2_KNOWN_DISTRIBUTION, PYRAMINX_NO_TIPS_STATES, cube2, pyraminx_no_tips

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_2b.json")
ORDERS = (1, 2, 3)
MIN_STATES = 1000
T0 = time.time()


def log(*args):
    print(f"[{time.time() - T0:6.1f}s]", *args, flush=True)


# relative_both סדר 3: ההתאמה הרגילה בסף מקל (כאיטרציה של כ-7 שניות, הסף המלא היה לוקח
# כ-14 שעות), והממושקלת לא מורצת. ההחלטה ב-RESEARCH.md, שלב 2ב.
RELAXED_FITS = {("relative_both", 3)}
NOT_RUN_WEIGHTED = {("relative_both", 3)}


def check_converged(info, where, limit=CONVERGENCE):
    for key in ("orthogonality", "null_orthogonality"):
        if key in info and info[key] > limit:
            raise AssertionError(f"{where}: {key} = {info[key]:.1e} > {limit:.0e}")


def save(results):
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    os.replace(tmp, OUT)


def load():
    if not os.path.exists(OUT):
        return {}
    with open(OUT) as f:
        results = json.load(f)
    log(f"ממשיך מ-{OUT}")
    return results


def run_encoding(V, n_points, dist, nbr, results, out, name=""):
    """out: המילון של הקידוד בתוך results. כל התאמה נשמרת מיד, ומה שכבר שמור מדולג."""
    d = dist.astype(np.float64)
    counts = np.bincount(dist)
    out.setdefault("unweighted", {})
    out.setdefault("weighted_holdout", {})
    for k in ORDERS:
        key = str(k)  # מפתחות JSON הם מחרוזות: אותו מפתח גם בריצה הראשונה וגם בהמשך
        relaxed = (name, k) in RELAXED_FITS
        if (name, k) in NOT_RUN_WEIGHTED:
            out["weighted_holdout"][key] = "not run"
        if key in out["unweighted"] and key in out["weighted_holdout"]:
            log(f"סדר {k}: כבר שמור, מדלג")
            continue
        if key in out["unweighted"]:
            log(f"סדר {k}: כבר שמור, מדלג")
        else:
            pred, info = fit_order(V, n_points, d, k, log=log, relaxed=RELAXED_STOP if relaxed else None)
            check_converged(info, f"סדר {k}", RELAXED_STOP["orth_tol"] if relaxed else CONVERGENCE)
            info.update(evaluate(pred, dist, nbr))
            out["unweighted"][key] = info
            save(results)
            log(f"   מהלך אופטימלי {info['optimal_move_rate']:.1%}, פתרון חמדני {info['greedy_solve_rate']:.2%}")
            del pred
        if out["weighted_holdout"].get(key) == "not run":
            continue

        pred, info = fit_weighted_holdout(V, n_points, dist, k, log=log, min_states=MIN_STATES)
        check_converged(info, f"סדר {k} ממושקל")
        check_converged(info["null"], f"סדר {k} ממושקל, ביקורת")
        ev = evaluate(pred, dist, nbr)
        info.update(ev)
        info["small_depths"] = {int(x): {"states": int(counts[x]),
                                         "optimal_move_rate": ev["optimal_move_rate_by_depth"][int(x)]}
                                for x in range(1, counts.size) if counts[x] < MIN_STATES}
        out["weighted_holdout"][key] = info
        save(results)
        log(f"   מהלך אופטימלי {info['optimal_move_rate']:.1%}, פתרון חמדני {info['greedy_solve_rate']:.2%}")
        del pred


def main():
    results = load()
    if results.get("min_states", MIN_STATES) != MIN_STATES or results.get("convergence", CONVERGENCE) != CONVERGENCE:
        raise ValueError(f"{OUT} נוצר עם הגדרות אחרות: למחוק אותו ולהתחיל מאפס")
    results.update({"min_states": MIN_STATES, "convergence": CONVERGENCE, "complete": False})

    log("🧩 cube2")
    space = cube2()
    codes, dist, nbr = space.bfs()
    assert np.bincount(dist).tolist() == CUBE2_KNOWN_DISTRIBUTION
    cube = results.setdefault("cube2", {})
    cube["distribution"] = np.bincount(dist).tolist()
    run_encoding(space.decode(codes), space.n_points, dist, nbr, results, cube.setdefault("standard", {}))

    log("🧩 pyraminx_no_tips")
    space = pyraminx_no_tips()
    codes, dist, nbr = space.bfs()
    assert codes.size == PYRAMINX_NO_TIPS_STATES
    V = space.decode(codes)
    pyra = results.setdefault("pyraminx_no_tips", {})
    pyra["distribution"] = np.bincount(dist).tolist()
    log("קידוד: standard")
    run_encoding(V, space.n_points, dist, nbr, results, pyra.setdefault("standard", {}))
    for variant in ("first", "both"):
        log(f"קידוד: relative_{variant}")
        W, n_points, names = pyraminx_relative(space, V, variant)
        enc = pyra.setdefault(f"relative_{variant}", {})
        enc["variables"] = names
        run_encoding(W, n_points, dist, nbr, results, enc, name=f"relative_{variant}")

    results["complete"] = True
    save(results)
    log(f"הושלם, נשמר {OUT}")


if __name__ == "__main__":
    main()
