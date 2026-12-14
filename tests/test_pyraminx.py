import numpy as np
import pytest

from pyraminx_engine import PyraminxEngine, LAYERS, PIECES, piece_position
from PyraminxVisualizer import PyraminxShellVisualizer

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
