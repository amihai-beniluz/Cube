from collections import Counter, defaultdict

import numpy as np
import pytest

from megaminx_engine import (MegaminxEngine, FACES, FACE_NORMALS, PIECES, LAYERS, CENTERS, EDGES, CORNERS,
                             piece_position)
from megaminx_visualizer import MegaminxVisualizer

_engines = {}


def get_engine(mode):
    if mode not in _engines:
        _engines[mode] = MegaminxEngine(mode=mode)
    return _engines[mode]


@pytest.fixture(params=["standard", "supercube"])
def engine(request):
    return get_engine(request.param)


@pytest.fixture(scope="module")
def vis():
    return MegaminxVisualizer()


def move_perm(name):
    """מחלץ מהאופרטור המלא: לכל משבצת יעד, מאיזו משבצת הגיע החלק."""
    M = get_engine("supercube").moves[name].tocsr()
    return [int(M[t * 9:(t + 1) * 9].nonzero()[1][0]) // 9 for t in range(len(PIECES))]


# --- גאומטריה ---

def test_piece_counts():
    assert (len(CENTERS), len(EDGES), len(CORNERS)) == (12, 30, 20)
    assert all(len(LAYERS[f]) == 11 for f in FACES)


def test_opposite_faces():
    for a, b in [("U", "D"), ("F", "B"), ("R", "DBL"), ("L", "DBR"), ("BR", "DL"), ("BL", "DR")]:
        assert np.allclose(FACE_NORMALS[a], -FACE_NORMALS[b]), (a, b)


def test_orientation_r_is_right_of_f():
    """מבט מלפנים (y שלילי) עם U למעלה: R בצד x חיובי, L בצד x שלילי."""
    assert FACE_NORMALS["F"][1] < 0 and FACE_NORMALS["R"][0] > 0 and FACE_NORMALS["L"][0] < 0
    assert FACE_NORMALS["DR"][0] > 0 and FACE_NORMALS["DL"][0] < 0


def test_u_turn_is_clockwise_from_above():
    """כמו בקובייה: U עם כיוון השעון מעביר את המקצוע U-F למשבצת U-L."""
    perm = move_perm("U")
    idx = {frozenset(p): i for i, p in PIECES.items()}
    assert perm[idx[frozenset(("U", "L"))]] == idx[frozenset(("U", "F"))]


# --- מהלכים ---

def test_dimensions(engine):
    assert engine.dim_v == {"standard": 486, "supercube": 558}[engine.mode]
    assert engine.v_solved.shape == (engine.dim_v,)


@pytest.mark.parametrize("name", FACES)
def test_move_is_rotation_of_order_5(engine, name):
    M = engine.moves[name].toarray()
    eye = np.eye(engine.dim_v)
    assert np.allclose(M @ M.T, eye)
    assert not np.allclose(M, eye)
    assert np.allclose(np.linalg.matrix_power(M, 5), eye)
    assert np.allclose(M @ engine.moves[name + "'"].toarray(), eye)


@pytest.mark.parametrize("name", FACES)
def test_move_matches_geometry(name):
    R = MegaminxEngine.get_rotation_matrix(name)
    perm = move_perm(name)
    for t in range(len(PIECES)):
        if t in LAYERS[name]:
            assert np.allclose(R @ piece_position(perm[t]), piece_position(t)), t
        else:
            assert perm[t] == t, t


@pytest.mark.parametrize("name", FACES)
def test_move_cycles_five_edges_and_five_corners(name):
    perm = move_perm(name)
    moved = {t for t in range(len(PIECES)) if perm[t] != t}
    assert moved == set(LAYERS[name]) - set(CENTERS)
    assert len(moved & set(EDGES)) == 5 and len(moved & set(CORNERS)) == 5


def test_opposite_faces_commute(engine):
    for a, b in [("U", "D"), ("F", "B"), ("R", "DBL")]:
        assert np.allclose(engine.get_sequence_matrix(f"{a} {b}").toarray(),
                           engine.get_sequence_matrix(f"{b} {a}").toarray())


def test_projection_commutes_with_moves():
    eng = get_engine("standard")
    P = eng.projection
    for name, full_op in eng.full_moves.items():
        assert np.allclose((P @ full_op).toarray(), (eng.moves[name] @ P).toarray()), name


def test_to_full_state_roundtrip():
    eng = get_engine("standard")
    for seq in ["R U R' U'", "BR2 DBL' F", "(R U)7"]:
        v = eng.apply_sequence(seq)
        full = eng.to_full_state(v)
        assert np.allclose(eng.projection @ full, v), seq
        for i in range(len(PIECES)):
            R = full[i * 9:(i + 1) * 9].reshape(3, 3, order="F")
            assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1), (seq, i)


def test_center_spin_only_in_supercube():
    """U⁵ = I בשני המצבים, אבל (R U)⁶³ פותר רק במצב standard: המרכזים נשארים מסובבים."""
    std, sup = get_engine("standard"), get_engine("supercube")
    assert std.is_solved(std.apply_sequence("(R U)63"))
    v = sup.apply_sequence("(R U)63")
    unsolved = {i for i in range(len(PIECES))
                if not np.allclose(v[sup.block_slices[i]], sup.v_solved[sup.block_slices[i]])}
    assert unsolved and unsolved <= set(CENTERS)


# --- נוסחאות ---

@pytest.mark.parametrize("grouped,flat", [
    ("(R U R' U')3", "R U R' U' R U R' U' R U R' U'"),
    ("U2", "U U"),
    ("BR'2", "BR' BR'"),
    ("DBL5", ""),
    ("((R U)2 F')2", "R U R U F' R U R U F'"),
    ("B (R U)0 L", "B L"),
])
def test_parentheses_and_powers(engine, grouped, flat):
    assert np.allclose(engine.get_sequence_matrix(grouped).toarray(),
                       engine.get_sequence_matrix(flat).toarray())


def test_multi_letter_faces_are_greedy(engine):
    """BR היא הפאה BR, ו-"B R" (עם רווח) הוא שני מהלכים."""
    br = engine.get_sequence_matrix("BR").toarray()
    assert np.allclose(br, engine.moves["BR"].toarray())
    assert not np.allclose(br, engine.get_sequence_matrix("B R").toarray())
    assert np.allclose(engine.get_sequence_matrix("DBRDBL").toarray(),
                       engine.get_sequence_matrix("DBR DBL").toarray())


@pytest.mark.parametrize("seq,length", [("R U R' U'", 4), ("U2", 1), ("(R U)5", 10), ("((R U)2 F')3 BR", 16)])
def test_sequence_length(seq, length):
    assert get_engine("standard").parse_sequence(seq)[1] == length


@pytest.mark.parametrize("seq", ["(R U", "R U)", "R X", "Y", "R2''"])
def test_invalid_sequence_raises(seq):
    with pytest.raises(ValueError):
        get_engine("standard").parse_sequence(seq)


# --- סדר ---

ORDER_CASES = [
    ("standard", "U", 5),
    ("standard", "R U R' U'", 6),
    ("standard", "R U", 63),
    ("standard", "U D", 5),
    ("supercube", "U", 5),
]


@pytest.mark.parametrize("mode,seq,expected", ORDER_CASES, ids=[f"{m}:{s}" for m, s, _ in ORDER_CASES])
def test_known_orders_all_methods(mode, seq, expected):
    eng = get_engine(mode)
    M = eng.get_sequence_matrix(seq)
    assert eng.brute_force_order(M) == expected
    assert eng.calculate_order_spectral(M) == expected
    assert eng.calculate_order_structural(M) == expected
    assert eng.analyze_spectral_structure(M) == expected


@pytest.mark.parametrize("seq", ["R U", "R U2 R' U'", "R U F", "BR' DL2 F", "(R U R' U')2 DBR"])
def test_structural_matches_spectral_per_piece(engine, seq):
    M = engine.get_sequence_matrix(seq)
    assert engine.structural_piece_orders(M) == engine.spectral_piece_orders(M)
    k = engine.calculate_order_structural(M)
    assert k == engine.calculate_order_spectral(M)
    assert engine.is_solved(engine.sparse_power(M, k) @ engine.v_solved)


# --- ויזואלייזר ---

def face_colors(vis, seq):
    eng = get_engine("standard")
    state = eng.to_full_state(eng.apply_sequence(seq))
    faces = defaultdict(Counter)
    for piece, face, _ in vis.stickers:
        faces[face][vis.sticker_color(state, piece, face)] += 1
    return faces


def test_visualizer_stickers(vis):
    assert len(vis.stickers) == 132
    per_piece = Counter(p for p, _, _ in vis.stickers)
    assert all(per_piece[i] == len(PIECES[i]) for i in PIECES)
    # כל מדבקה יושבת על פאה שהחלק שלה באמת נוגע בה
    assert all(face in PIECES[piece] for piece, face, _ in vis.stickers)


def test_visualizer_solved_faces_are_single_colored(vis):
    faces = face_colors(vis, "")
    assert all(len(c) == 1 and sum(c.values()) == 11 for c in faces.values())


@pytest.mark.parametrize("name", FACES)
def test_visualizer_move_changes_three_stickers_per_neighbor(vis, name):
    faces = face_colors(vis, name)
    for face, counts in faces.items():
        own = vis.face_colors[face]
        assert "black" not in counts
        neighbor = face != name and np.isclose(FACE_NORMALS[face] @ FACE_NORMALS[name], 1 / np.sqrt(5))
        assert counts[own] == (8 if neighbor else 11), (face, counts)


def test_visualizer_state_after_u_on_f(vis):
    """כמו בקובייה: אחרי U, השורה העליונה של F מקבלת את הצבע של R."""
    eng = get_engine("standard")
    state = eng.to_full_state(eng.apply_sequence("U"))
    top_of_f = [vis.sticker_color(state, p, f) for p, f, _ in vis.stickers if f == "F" and "U" in PIECES[p]]
    assert top_of_f == ["red"] * 3


# --- סימון ההגרלות של WCA (Pochmann) ---

WCA_SCRAMBLE = ("R-- D++ R++ D-- R++ D-- R-- D++ R-- D-- U' "
                "R++ D++ R-- D++ R-- D-- R++ D++ R-- D++ U2'")


@pytest.mark.parametrize("letter,axis,fixed", [("R", "DBR", "L"), ("D", "D", "U")])
def test_pochmann_big_turn(engine, letter, axis, fixed):
    """R++ / D++: כל הפאזל חוץ מהשכבה שמול הציר מסתובב ב-144° סביב הציר."""
    M = engine.moves[letter + "++"].toarray()
    eye = np.eye(engine.dim_v)
    assert np.allclose(M @ engine.moves[letter + "--"].toarray(), eye)
    assert np.allclose(np.linalg.matrix_power(M, 5), eye)
    perm = move_perm(letter + "++")
    G = np.linalg.matrix_power(MegaminxEngine.get_rotation_matrix(axis), 2)
    for t in range(len(PIECES)):
        if t in LAYERS[fixed]:
            assert perm[t] == t
        else:
            assert np.allclose(G @ piece_position(perm[t]), piece_position(t)), t
    sup = get_engine("supercube").moves[letter + "++"].toarray()
    for t in LAYERS[fixed]:
        blk = slice(9 * t, 9 * t + 9)
        assert np.allclose(sup[blk, blk], np.eye(9))


def test_pochmann_r_lifts_front_up():
    """כמו R בקובייה: צעד של 72° סביב DBR מעביר את F ל-U, ו-R++ (144°) מעביר אותו ל-BL."""
    G = MegaminxEngine.get_rotation_matrix("DBR")

    def image(face, R):
        return max(FACES, key=lambda f: (R @ FACE_NORMALS[face]) @ FACE_NORMALS[f])

    assert image("F", G) == "U"
    assert image("F", G @ G) == "BL"


def test_pochmann_d_moves_front_right():
    """כמו D בקובייה: D++ מעביר את F ימינה, דרך R אל BR."""
    G = MegaminxEngine.get_rotation_matrix("D")
    assert max(FACES, key=lambda f: (G @ FACE_NORMALS["F"]) @ FACE_NORMALS[f]) == "R"


def test_pochmann_r_is_puzzle_rotation_times_l_turn():
    """L2' ואחריו R++ = סיבוב של כל הפאזל ב-144° סביב DBR (כי סיבוב סביב DBR הפוך לסיבוב סביב L)."""
    eng = get_engine("supercube")
    G = np.linalg.matrix_power(eng.get_rotation_matrix("DBR"), 2)
    spin = eng._turn_operator("spin", G, list(range(len(PIECES)))).toarray()
    assert np.allclose(eng.get_sequence_matrix("L2' R++").toarray(), spin)


def test_wca_scramble_parses(engine):
    M, L = engine.parse_sequence(WCA_SCRAMBLE)
    assert L == 22
    assert not engine.is_solved(M @ engine.v_solved)
    assert engine.calculate_order_structural(M) == engine.calculate_order_spectral(M)


@pytest.mark.parametrize("a,b", [("U2'", "U'2"), ("U2'", "U' U'"), ("R++2", "R++ R++"), ("D--", "D++4")])
def test_pochmann_and_prime_after_power(engine, a, b):
    assert np.allclose(engine.get_sequence_matrix(a).toarray(), engine.get_sequence_matrix(b).toarray())


@pytest.mark.parametrize("seq", ["U'2'", "R+", "R+-", "F++", "R++'"])
def test_invalid_pochmann_raises(seq):
    with pytest.raises(ValueError):
        get_engine("standard").parse_sequence(seq)


def test_visualizer_after_r_plus_plus(vis):
    faces = face_colors(vis, "R++")
    assert faces["L"] == Counter({vis.face_colors["L"]: 11})
    assert all("black" not in c for c in faces.values())
    # המרכז של F עבר למשבצת של BL (F -> U -> BL)
    eng = get_engine("standard")
    state = eng.to_full_state(eng.apply_sequence("R++"))
    bl_center = FACES.index("BL")
    assert vis.sticker_color(state, bl_center, "BL") == vis.face_colors["F"]
