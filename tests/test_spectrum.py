"""מרחב המצבים של spectrum/: טבלאות המהלכים, BFS, והמודלים."""
import numpy as np
import pytest
import scipy.sparse as sp

from pyraminx_engine import AXIAL_CENTERS, EDGES, TIPS, PyraminxEngine
from spectrum.frames import VARIANTS, pyraminx_relative
from spectrum.indicator import IndicatorMatrix
from spectrum.models import _solve, design_matrix, r2
from spectrum.puzzles import CUBE2_KNOWN_DISTRIBUTION, PYRAMINX_NO_TIPS_STATES, cube2, pyraminx_no_tips
from spectrum.space import StateSpace


@pytest.fixture(scope="module")
def pyra_bfs():
    space = pyraminx_no_tips()
    return space, *space.bfs()


def test_tables_follow_engine_matrices():
    """הטבלה של המטריצה של "R U" = קודם הטבלה של R ואחר כך של U (לכל חלק)."""
    eng = PyraminxEngine()
    eng.moves["RU"] = eng.get_sequence_matrix("R U")
    space = StateSpace(eng, ["R", "U", "RU"], EDGES + AXIAL_CENTERS)
    tables = dict(zip(space.move_names, space.move_tables))
    pieces = list(zip(tables["R"], tables["U"], tables["RU"]))
    assert all((u[r] == ru).all() for r, u, ru in pieces)
    assert not all((r[u] == ru).all() for r, u, ru in pieces)  # הסדר משנה: U R ≠ R U


def test_half_turn_metric_powers():
    space = cube2()
    assert space.move_names == ["U", "U^2", "U^3", "R", "R^2", "R^3", "F", "F^2", "F^3"]
    assert len(space.pieces) == 7  # DBL לא זזה ומושמטת
    assert space.n_points.tolist() == [21] * 7  # 7 משבצות × 3 אוריינטציות


def test_open_piece_set_is_rejected():
    """חלק שנכנס למשבצת מחוץ לרשימה: המצב לא מוגדר היטב."""
    with pytest.raises(ValueError):
        StateSpace(PyraminxEngine(), ["U", "R"], EDGES[:3])


def test_pyraminx_state_count(pyra_bfs):
    space, codes, dist, nbr = pyra_bfs
    assert codes.size == PYRAMINX_NO_TIPS_STATES  # = גודל החבורה מ-Schreier-Sims
    assert dist.max() == 11
    assert not set(space.pieces) & set(TIPS)


def test_neighbours_differ_by_at_most_one(pyra_bfs):
    _, _, dist, nbr = pyra_bfs
    diff = dist[nbr].astype(int) - dist[:, None]
    assert np.abs(diff).max() == 1
    assert ((diff == -1).any(1) == (dist > 0)).all()  # לכל מצב לא פתור יש מהלך אופטימלי


def test_lsmr_matches_exact_projection(pyra_bfs):
    space, codes, dist, _ = pyra_bfs
    V, d = space.decode(codes), dist.astype(float)
    X = design_matrix(V, space.n_points, 2)
    exact, _ = _solve(X, d - d.mean())
    iterative, _ = _solve(X, d - d.mean(), force_lsmr=True)
    assert abs(r2(d, X @ exact + d.mean()) - r2(d, X @ iterative + d.mean())) < 1e-6


@pytest.mark.parametrize("variant", VARIANTS)
def test_relative_encoding_is_one_to_one(pyra_bfs, variant):
    """הקידוד היחסי מתאר את אותם מצבים: כל מצב מקבל וקטור אחר, והמצב הפתור הוא אפסים."""
    space, codes, dist, _ = pyra_bfs
    W, n_points, _ = pyraminx_relative(space, space.decode(codes), variant)
    assert W.shape[1] == (16 if variant == "both" else 10)
    code = np.zeros(codes.size, np.int64)
    for j in range(W.shape[1]):
        code = code * n_points[j] + W[:, j]
    assert np.unique(code).size == codes.size
    assert (W[dist == 0] == 0).all()


def test_relative_edge_returns_home_after_one_turn(pyra_bfs):
    """אחרי U בודד: ביחס למרכז של U, כל מקצוע ששכן לו בבית חזר הביתה (אפס)."""
    space, codes, dist, nbr = pyra_bfs
    after_u = nbr[np.flatnonzero(dist == 0)[0], space.move_names.index("U")]
    W, _, names = pyraminx_relative(space, space.decode(codes[[after_u]]), "both")
    assert all(W[0, j] == 0 for j, name in enumerate(names) if name.endswith("center U"))


def test_weighted_lsmr_matches_exact(pyra_bfs):
    space, codes, dist, _ = pyra_bfs
    d = dist.astype(float)
    w = 1 / np.bincount(dist)[dist]
    X = design_matrix(space.decode(codes), space.n_points, 2)
    s = np.sqrt(w)
    mean = (w * d).sum() / w.sum()
    exact, _ = _solve(sp.diags(s) @ X, s * (d - mean))
    iterative, _ = _solve(sp.diags(s) @ X, s * (d - mean), force_lsmr=True)
    assert abs(r2(d, X @ exact + mean, w) - r2(d, X @ iterative + mean, w)) < 1e-6


@pytest.mark.parametrize("k", [1, 2, 3])
def test_indicator_matches_sparse(k):
    """מטריצת האינדיקטורים בלי data נותנת את אותן מכפלות כמו ה-CSR, גם עם משקל לשורות."""
    rng = np.random.default_rng(0)
    n_points = np.array([5, 3, 4, 2, 6])
    V = np.stack([rng.integers(0, p, 2000) for p in n_points], 1)
    X, Xi = design_matrix(V, n_points, k), IndicatorMatrix(V, n_points, k)
    assert Xi.shape == X.shape
    v, u, r = rng.normal(size=X.shape[1]), rng.normal(size=X.shape[0]), rng.random(X.shape[0])
    assert np.allclose(Xi.matvec(v), X @ v)
    assert np.allclose(Xi.rmatvec(u), X.T @ u)
    assert np.allclose(Xi.matvec(v, r), r * (X @ v))
    assert np.allclose(Xi.rmatvec(u, r), X.T @ (r * u))
    assert np.allclose(Xi.column_sq_norms(r), (sp.diags(r) @ X).multiply(sp.diags(r) @ X).sum(0))


@pytest.mark.slow
def test_cube2_distribution():
    _, dist, _ = cube2().bfs()
    assert np.bincount(dist).tolist() == CUBE2_KNOWN_DISTRIBUTION


def test_indicator_gram_matches_sparse():
    rng = np.random.default_rng(1)
    n_points = np.array([5, 3, 4, 2])
    V = np.stack([rng.integers(0, p, 3000) for p in n_points], 1)
    for k in (1, 2, 3):
        X = design_matrix(V, n_points, k)
        assert np.allclose(IndicatorMatrix(V, n_points, k).gram(), (X.T @ X).toarray())


def test_large_exact_fit_and_evaluate_match_small_path(pyra_bfs, monkeypatch):
    """ההתאמה בחתיכות (Gram מצטבר) וההערכה בחתיכות נותנות את מה שנותן המסלול הרגיל."""
    from spectrum import large
    from spectrum.models import evaluate, fit_order
    monkeypatch.setattr(large, "CHUNK", 100_000)  # כמה חתיכות גם בפירמינקס
    space, codes, dist, nbr = pyra_bfs
    V, d = space.decode(codes).astype(np.uint8), dist.astype(float)
    null = d[np.random.default_rng(1).permutation(d.size)]
    real, ctrl = large.exact_fit(V, space.n_points, 2, np.arange(d.size), [d, null], log=lambda *a: None)
    pred, info = fit_order(V, space.n_points, d, 2, log=lambda *a: None)
    assert abs(real["info"]["R2"] - info["R2"]) < 1e-8
    assert abs(ctrl["info"]["R2"] - info["null_R2"]) < 1e-8
    assert real["info"]["orthogonality"] < 1e-10
    big, small = large.evaluate(real["pred"], dist, nbr, max_steps=40), evaluate(pred, dist, nbr)
    assert abs(big["optimal_move_rate"] - small["optimal_move_rate"]) < 1e-9
    # הבדל של 1e-12 בין שני הפתרונות המדויקים יכול להפוך שוויון בבחירת מהלך ברולאאוט בודד
    assert abs(big["greedy_solve_rate"] - small["greedy_solve_rate"]) <= 2 / 20000
    assert np.allclose(large.predict(V, space.n_points, 2, np.arange(d.size), real["beta"], real["mu"]), real["pred"])


def test_pair_forward_selection_matches_exact_fit(pyra_bfs):
    """spectrum.pairs: סדר 1 מתוך בלוקי הזוגות, ובחירה קדימה של כל הזוגות = ההתאמה המדויקת."""
    from spectrum import pairs
    space, codes, dist, nbr = pyra_bfs
    V = space.decode(codes)
    d = dist.astype(np.float64)
    null = d[np.random.default_rng(1).permutation(d.size)]
    G, b, bn = pairs.full_gram(V, space.n_points, d, null)
    exact = {}
    for k in (1, 2):
        X = design_matrix(V, space.n_points, k)
        w, _ = _solve(X, d - d.mean())
        exact[k] = r2(d, X @ w + d.mean())
    sums = (d.size, d.sum(), (d * d).sum(), null.sum(), (null * null).sum())
    pieces = pairs.pyraminx_pieces(space, ["U", "R", "L", "B"])
    res = pairs.analyse("pyraminx_no_tips", G, b, bn, sums, space.n_points, pieces, exact)  # assert פנימי
    assert res["n_pairs"] == 45 and len(res["curve"]) == 46
    assert all(x <= y + 1e-12 for x, y in zip(res["curve"], res["curve"][1:]))
    # 12 הזוגות הראשונים: מקצוע + המרכז הצירי של אחד מקצותיו
    first = res["pairs"][:12]
    assert all(p["type"] == "AE" and p["n_shared_faces"] == 2 and p["share_layer"] for p in first)
