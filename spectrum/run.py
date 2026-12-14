"""
שלבים 1-2 של המחקר: 2×2×2 ופירמינקס בלי קצוות.

לכל פאזל: BFS מלא, בדיקת התפלגות המרחקים, מודלים מסדר 1-3 עם ביקורת מעורבבת,
ושיעור בחירת מהלך אופטימלי לפי עומק. ב-2×2×2 ה-R² חייב לצאת בטווח של ±0.1 נקודות אחוז
מהערכים ב-RESEARCH.md, אחרת הריצה נעצרת לפני שנכתבות תוצאות.

הרצה:  uv run python -m spectrum.run   (כשתי דקות)
פלט:   spectrum/results.json, spectrum/r2_by_order.png
"""
import json
import os
import time

import numpy as np

from spectrum.models import evaluate, fit_order, random_baseline
from spectrum.puzzles import CUBE2_KNOWN_DISTRIBUTION, PUZZLES, PYRAMINX_NO_TIPS_STATES

HERE = os.path.dirname(os.path.abspath(__file__))
# R² של 2×2×2 מהרפרנס (RESEARCH.md, "רקע"), והסטייה המותרת: 0.1 נקודות אחוז
REFERENCE_R2 = {1: 0.0044, 2: 0.0227, 3: 0.1139}
TOLERANCE = 0.001
ORDERS = (1, 2, 3)

T0 = time.time()


def log(*args):
    print(f"[{time.time() - T0:6.1f}s]", *args, flush=True)


def check_distribution(name, counts):
    if name == "cube2" and counts != CUBE2_KNOWN_DISTRIBUTION:
        raise AssertionError(f"התפלגות המרחקים של 2×2×2 שגויה: {counts}")
    if name == "pyraminx_no_tips" and sum(counts) != PYRAMINX_NO_TIPS_STATES:
        raise AssertionError(f"מספר המצבים בפירמינקס הוא {sum(counts)}, לא {PYRAMINX_NO_TIPS_STATES}")


def analyse(name):
    log(f"🧩 {name}")
    space = PUZZLES[name]()
    codes, dist, nbr = space.bfs()
    counts = np.bincount(dist).tolist()
    check_distribution(name, counts)
    log(f"BFS: {len(codes)} מצבים, התפלגות {counts}")

    V = space.decode(codes)
    d = dist.astype(np.float64)
    result = {
        "n_states": int(len(codes)),
        "pieces": space.pieces,
        "points_per_piece": space.n_points.tolist(),
        "moves": space.move_names,
        "distribution": counts,
        "random_move": random_baseline(dist, nbr),
        "models": {},
    }
    for k in ORDERS:
        pred, info = fit_order(V, space.n_points, d, k, log=log)
        info.update(evaluate(pred, dist, nbr))
        result["models"][k] = info
        log(f"סדר {k}: מהלך אופטימלי {info['optimal_move_rate']:.1%}, "
            f"פתרון חמדני מלא {info['greedy_solve_rate']:.2%}")
        if name == "cube2" and abs(info["R2"] - REFERENCE_R2[k]) > TOLERANCE:
            raise AssertionError(f"R² בסדר {k} הוא {info['R2']:.4%}, והרפרנס {REFERENCE_R2[k]:.2%}: פער מעבר ל-0.1")
        del pred
    return result


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"cube2": "2×2×2", "pyraminx_no_tips": "Pyraminx (no tips)"}
    colors = {"cube2": "#257de0", "pyraminx_no_tips": "#f47230"}
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    for name, res in results.items():
        r2 = [100 * res["models"][k]["R2"] for k in ORDERS]
        null = [100 * res["models"][k]["null_R2"] for k in ORDERS]
        ax.plot(ORDERS, r2, "-o", color=colors[name], lw=2, ms=7, label=f"{labels[name]}: real")
        ax.plot(ORDERS, null, "--o", color=colors[name], lw=2, ms=7, mfc="white",
                label=f"{labels[name]}: shuffled control")
        ax.annotate(f"{r2[-1]:.1f}%", (ORDERS[-1], r2[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color="#333")
    ax.set_xticks(ORDERS)
    ax.set_xlim(0.8, 3.35)
    ax.set_xlabel("Interaction order k (pieces per feature)")
    ax.set_ylabel("R² of distance to solved (%)")
    ax.set_title("How much of the distance is explained by k-piece interactions", fontsize=11)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    log(f"נשמר {path}")


def main():
    results = {name: analyse(name) for name in PUZZLES}
    out = os.path.join(HERE, "results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    log(f"נשמר {out}")
    plot(results, os.path.join(HERE, "r2_by_order.png"))


if __name__ == "__main__":
    main()
