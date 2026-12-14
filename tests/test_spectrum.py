"""מרחב המצבים של spectrum/: טבלאות המהלכים, BFS, והמודלים."""
import numpy as np
import pytest

from pyraminx_engine import AXIAL_CENTERS, EDGES, TIPS, PyraminxEngine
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


@pytest.mark.slow
def test_cube2_distribution():
    _, dist, _ = cube2().bfs()
    assert np.bincount(dist).tolist() == CUBE2_KNOWN_DISTRIBUTION
