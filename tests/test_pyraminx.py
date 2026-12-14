import numpy as np
import pytest

from pyraminx_engine import PyraminxEngine, LAYERS, PIECES, piece_position
from pyraminx_visualizer import PyraminxShellVisualizer

TIPS = {'U': 4, 'R': 0, 'L': 8, 'B': 14}
AXIALS = {'U': 10, 'R': 12, 'L': 11, 'B': 13}


@pytest.fixture(scope="module")
def engine():
    return PyraminxEngine()


def move_perm(engine, name):
    """מחלץ מהאופרטור: לכל משבצת יעד, מאיזו משבצת הגיע החלק."""
    M = engine.moves[name].toarray()
    return [int(np.argmax(np.abs(M[t * 9:(t + 1) * 9]).reshape(9, 15, 9).sum(axis=(0, 2))))
            for t in range(15)]


def test_visualizer_stickers():
    from collections import Counter
    vis = PyraminxShellVisualizer()
    per_piece = Counter(p for p, _, _ in vis.stickers)
    assert len(vis.stickers) == 36
    assert all(per_piece[i] == (2 if len(PIECES[i]) == 2 else 3) for i in per_piece)
    assert 9 not in per_piece


def face_colors(engine, vis, seq):
    from collections import Counter, defaultdict
    state = engine.apply_sequence(seq)
    faces = defaultdict(Counter)
    for piece, face, _ in vis.stickers:
        faces[face][vis.sticker_color(state, piece, face)] += 1
    return faces


def test_visualizer_solved_faces_are_single_colored(engine):
    faces = face_colors(engine, PyraminxShellVisualizer(), "")
    assert all(len(c) == 1 and sum(c.values()) == 9 for c in faces.values())


@pytest.mark.parametrize("name", list(LAYERS))
def test_visualizer_move_changes_four_stickers_per_side_face(engine, name):
    vis = PyraminxShellVisualizer()
    faces = face_colors(engine, vis, name)
    for face, counts in faces.items():
        own = vis.face_colors[face]
        assert "gray" not in counts
        assert counts[own] == (9 if face == name else 5), (face, counts)


@pytest.mark.parametrize("name", list(LAYERS))
def test_move_is_rotation_of_order_3(engine, name):
    M = engine.moves[name].toarray()
    eye = np.eye(engine.dim_v)
    assert np.allclose(M @ M.T, eye)
    assert not np.allclose(M, eye)
    assert np.allclose(M @ M @ M, eye)
    assert np.allclose(M @ engine.moves[name + "'"].toarray(), eye)


@pytest.mark.parametrize("name", list(LAYERS))
def test_move_matches_geometry(engine, name):
    """R·pos(מקור) = pos(יעד) לכל חלק בשכבה, וכל השאר לא זזים."""
    R = engine.get_rotation_matrix(name)
    perm = move_perm(engine, name)
    for t in range(15):
        if t in LAYERS[name]:
            assert np.allclose(R @ piece_position(perm[t]), piece_position(t)), t
        else:
            assert perm[t] == t, t


@pytest.mark.parametrize("name", list(LAYERS))
def test_move_cycles_three_edges(engine, name):
    perm = move_perm(engine, name)
    moved = sorted(t for t in range(15) if perm[t] != t)
    edges = sorted(set(LAYERS[name]) - {TIPS[name], AXIALS[name]})
    assert moved == edges
    assert perm[TIPS[name]] == TIPS[name] and perm[AXIALS[name]] == AXIALS[name]


def test_tip_turns_with_layer(engine):
    """הקצה לא זז ממקומו, אבל מסתובב: אחרי מהלך אחד הוא לא פתור, אחרי שלושה כן."""
    v = engine.apply_sequence("U")
    tip = slice(4 * 9, 5 * 9)
    assert not np.allclose(v[tip], engine.v_solved[tip])
    assert np.allclose(engine.apply_sequence("U U U"), engine.v_solved)


def test_group_size(engine):
    """BFS על כל המצבים: לפירמינקס בלי קצוות יש 6!/2 · 2^5 · 3^4 = 933,120 מצבים."""
    rots = [np.eye(3)]
    gens = [engine.get_rotation_matrix(n) for n in LAYERS]
    i = 0
    while i < len(rots):
        for g in gens:
            r = g @ rots[i]
            if not any(np.allclose(r, x) for x in rots):
                rots.append(r)
        i += 1
    assert len(rots) == 12

    def rid(r):
        return next(k for k, x in enumerate(rots) if np.allclose(r, x, atol=1e-6))

    mul = [[rid(a @ b) for b in rots] for a in rots]
    moves = []
    for name in engine.moves:
        if name[0].islower():  # מהלכי קצוות: כל קצה מוסיף פקטור 3 בלתי תלוי, ה-BFS סופר בלעדיהם
            continue
        M = engine.moves[name].toarray()
        perm = move_perm(engine, name)
        rot = [rid(M[t * 9:t * 9 + 3, perm[t] * 9:perm[t] * 9 + 3]) for t in range(15)]
        moves.append((perm, rot))

    start = (0,) * 15
    seen, frontier = {start}, [start]
    while frontier:
        nxt = []
        for st in frontier:
            for perm, rot in moves:
                ns = tuple([mul[rot[t]][st[perm[t]]] for t in range(15)])
                if ns not in seen:
                    seen.add(ns)
                    nxt.append(ns)
        frontier = nxt
    assert len(seen) == 933120


@pytest.mark.parametrize("name", list(LAYERS))
def test_tip_move_rotates_only_its_tip(engine, name):
    tip = name.lower()
    M = engine.moves[tip].toarray()
    eye = np.eye(engine.dim_v)
    assert np.allclose(M @ M @ M, eye)
    assert np.allclose(M @ engine.moves[tip + "'"].toarray(), eye)
    # מחוץ לבלוק של הקצה זו מטריצת יחידה
    others = [i for i in range(engine.dim_v) if i // 9 != TIPS[name]]
    assert np.allclose(M[np.ix_(others, others)], np.eye(len(others)))
    # הקצה מסתובב בדיוק כמו בשכבה הגדולה
    block = slice(TIPS[name] * 9, TIPS[name] * 9 + 9)
    assert np.allclose(M[block, block], engine.moves[name].toarray()[block, block])


@pytest.mark.parametrize("name", list(LAYERS))
def test_visualizer_tip_move_changes_one_sticker_per_side_face(engine, name):
    vis = PyraminxShellVisualizer()
    faces = face_colors(engine, vis, name.lower())
    for face, counts in faces.items():
        assert counts[vis.face_colors[face]] == (9 if face == name else 8), (face, counts)


def test_tip_moves_commute_with_everything(engine):
    for tip in "urlb":
        for other in ["U", "R", "L", "B", "u", "r", "l", "b"]:
            a = engine.get_sequence_matrix(tip + other).toarray()
            b = engine.get_sequence_matrix(other + tip).toarray()
            assert np.allclose(a, b), (tip, other)


SPECTRAL_SEQS = ["U", "u", "RUR'U'", "RU", "RUL'B", "R'L'RL", "rUb'L", "RL'BU'rlb", "RULB", "U'LR'B'u"]


@pytest.mark.parametrize("seq", SPECTRAL_SEQS)
def test_spectral_order_matches_brute_force(engine, seq):
    M = engine.get_sequence_matrix(seq)
    k = engine.calculate_order_spectral(M)
    assert k == engine.brute_force_order(M)
    assert engine.analyze_spectral_structure(M) == k


@pytest.mark.parametrize("seq", SPECTRAL_SEQS)
def test_spectral_piece_orders_match_brute_force(engine, seq):
    """לכל חלק: הסדר הספקטרלי = מספר הביצועים עד שהבלוק שלו חוזר למצב הפתור."""
    M = engine.get_sequence_matrix(seq)
    expected = []
    for piece in range(15):
        blk = slice(piece * 9, piece * 9 + 9)
        v, k = M @ engine.v_solved, 1
        while not np.allclose(v[blk], engine.v_solved[blk], atol=1e-6):
            v, k = M @ v, k + 1
        expected.append(k)
    assert engine.spectral_piece_orders(M) == expected


@pytest.mark.parametrize("grouped,flat", [
    ("(RUR'U')3", "RUR'U' RUR'U' RUR'U'"),
    ("U2", "UU"),
    ("U'2", "U'U'"),
    ("r3", ""),
    ("((RU)2 L')2", "RURUL' RURUL'"),
    ("B (RU)0 L", "BL"),
    ("(R(UL)2)2 b", "RULUL RULUL b"),
])
def test_parentheses_and_powers(engine, grouped, flat):
    assert np.allclose(engine.get_sequence_matrix(grouped).toarray(),
                       engine.get_sequence_matrix(flat).toarray())


@pytest.mark.parametrize("seq,length", [("RUR'U'", 4), ("U2", 1), ("(RU)5", 10), ("((RU)2 L')3 b", 16)])
def test_sequence_length(engine, seq, length):
    assert engine.parse_sequence(seq)[1] == length


@pytest.mark.parametrize("seq", ["(RU", "RU)", "R)(U", "RX", "D", "R2'"])
def test_invalid_sequence_raises(engine, seq):
    with pytest.raises(ValueError):
        engine.parse_sequence(seq)


def test_power_matches_spectral_order(engine):
    """(seq)^k עם k = הסדר הספקטרלי מחזיר למצב הפתור."""
    k = engine.calculate_order_spectral(engine.get_sequence_matrix("RUL'B"))
    assert engine.is_solved(engine.apply_sequence(f"(RUL'B){k}"))
    assert not engine.is_solved(engine.apply_sequence(f"(RUL'B){k // 2}"))


@pytest.mark.parametrize("seq", SPECTRAL_SEQS + ["(RUL'B)5", "((RU)2 L')3 b"])
def test_structural_matches_spectral(engine, seq):
    M = engine.get_sequence_matrix(seq)
    assert engine.structural_piece_orders(M) == engine.spectral_piece_orders(M)
    assert engine.calculate_order_structural(M) == engine.calculate_order_spectral(M)


def test_structural_rejects_non_monomial(engine):
    M = engine.moves['U'] + engine.moves['R']
    with pytest.raises(ValueError):
        engine.calculate_order_structural(M)
