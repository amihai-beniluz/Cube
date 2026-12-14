import numpy as np
import pytest

from cube_engine import CubeEngine, CENTER_INDICES

T_PERM = "R U R' U' R' F R2 U' R' U' R U R' F'"

CASES = [
    ("standard", "U", 4),
    ("standard", "R U R' U'", 6),
    ("standard", "R2 U2", 6),
    ("standard", "R U", 105),
    ("standard", T_PERM, 2),
    ("standard", "R U2 D' B D'", 1260),
    ("standard", "M2 U M2 U2 M2 U M2", 2),
    ("standard", "x", 4),
    ("supercube", "R U", 420),
    ("supercube", T_PERM, 4),
]


_engines = {}


def get_engine(mode):
    if mode not in _engines:
        _engines[mode] = CubeEngine(mode=mode)
    return _engines[mode]


@pytest.fixture(params=["standard", "supercube"])
def engine(request):
    return get_engine(request.param)


@pytest.mark.parametrize("mode,seq,expected", CASES, ids=[f"{m}:{s}" for m, s, _ in CASES])
def test_order_spectral(mode, seq, expected):
    eng = get_engine(mode)
    M = eng.get_sequence_matrix(seq)
    assert eng.analyze_spectral_structure(M) == expected


@pytest.mark.parametrize("mode,seq,expected", CASES, ids=[f"{m}:{s}" for m, s, _ in CASES])
def test_order_brute_force(mode, seq, expected):
    eng = get_engine(mode)
    M = eng.get_sequence_matrix(seq)
    assert eng.brute_force_order(M) == expected


def test_dimensions(engine):
    assert engine.dim_v == {"standard": 207, "supercube": 243}[engine.mode]
    assert engine.v_solved.shape == (engine.dim_v,)
    assert len(engine.dim_to_cubie) == engine.dim_v


def test_moves_orthogonal(engine):
    eye = np.eye(engine.dim_v)
    for name, op in engine.moves.items():
        d = op.toarray()
        assert np.allclose(d @ d.T, eye), name


def test_projection_commutes_with_moves():
    """Π·M_full = M_std·Π: הייצוג המוקטן הוא באמת מנה של המודל המלא."""
    eng = get_engine("standard")
    P = eng.projection
    for name, full_op in eng.full_moves.items():
        assert np.allclose((P @ full_op).toarray(), (eng.moves[name] @ P).toarray()), name


def test_tperm_squared_differs_only_by_center_spin():
    """T-perm² פותר קוביה רגילה; ב-supercube רק מרכז U (14) נשאר מסובב."""
    std, sup = get_engine("standard"), get_engine("supercube")
    M_std = std.get_sequence_matrix(f"({T_PERM})2")
    M_sup = sup.get_sequence_matrix(f"({T_PERM})2")
    assert std.is_solved(M_std @ std.v_solved)
    v = M_sup @ sup.v_solved
    unsolved = [i for i in range(27)
                if not np.allclose(v[sup.block_slices[i]], sup.v_solved[sup.block_slices[i]])]
    assert unsolved == [14]


def test_whole_cube_rotation_not_solved():
    eng = get_engine("standard")
    for seq in ["x", "y", "z", "x2", "M", "E", "S"]:
        M = eng.get_sequence_matrix(seq)
        v = M @ eng.v_solved
        assert not eng.is_solved(v), seq
        moved = [c for c in CENTER_INDICES
                 if not np.allclose(v[eng.block_slices[c]], eng.v_solved[eng.block_slices[c]])]
        assert moved, seq


def test_to_full_state_roundtrip():
    eng = get_engine("standard")
    for seq in ["x", "R U M' E2 S y'", T_PERM]:
        M = eng.get_sequence_matrix(seq)
        v = M @ eng.v_solved
        full = eng.to_full_state(v)
        assert np.allclose(eng.projection @ full, v), seq
        for i in range(27):
            R = full[i * 9:(i + 1) * 9].reshape(3, 3, order="F")
            assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1), (seq, i)


@pytest.mark.parametrize("mode,seq,expected", CASES, ids=[f"{m}:{s}" for m, s, _ in CASES])
def test_order_structural(mode, seq, expected):
    eng = get_engine(mode)
    M = eng.get_sequence_matrix(seq)
    assert eng.calculate_order_structural(M) == expected


@pytest.mark.parametrize("seq", ["R U", T_PERM, "R U2 D' B D'", "x", "M2 U M2 U2 M2 U M2", "r U' f2 E S'"])
def test_structural_piece_orders_match_spectral(engine, seq):
    """לכל קוביה: הסדר המבני = LCM של סדרי הערכים העצמיים שהווקטורים העצמיים שלהם נוגעים בה."""
    from fractions import Fraction
    import math
    M = engine.get_sequence_matrix(seq)
    evals, evecs = np.linalg.eig(M.toarray())
    spectral = [1] * 27
    for ev, vec in zip(evals, evecs.T):
        phase = abs(np.angle(ev) / (2 * np.pi))
        q = 1 if phase < 1e-8 else Fraction(phase).limit_denominator(5000).denominator
        for dim in np.where(np.abs(vec) > 1e-4)[0]:
            c = int(engine.dim_to_cubie[dim])
            spectral[c] = math.lcm(spectral[c], q)
    assert engine.structural_piece_orders(M) == spectral


@pytest.mark.parametrize("seq,length", [("R U R' U'", 4), ("R2", 1), ("(R U)5", 10)])
def test_parse_sequence_api(engine, seq, length):
    """API אחיד בכל המנועים: parse_sequence מחזיר (M, L), ו-get_sequence_matrix רק את M."""
    M, L = engine.parse_sequence(seq)
    assert L == length
    assert np.allclose(engine.get_sequence_matrix(seq).toarray(), M.toarray())
