"""גודל החבורה שהמהלכים יוצרים, מול ערכים ידועים מהספרות: עוגן חיצוני לנכונות המהלכים."""
import numpy as np
import pytest
from sympy.combinatorics import PermutationGroup

from cube_engine import CubeEngine
from group_order import (CUBE_GENERATORS, KNOWN_ORDERS, MEGAMINX_GENERATORS, MEGAMINX_SUPERCUBE_COMPUTED,
                         PYRAMINX_GENERATORS, PYRAMINX_TIP_GENERATORS, cube_directions, group_order,
                         megaminx_directions, move_permutations)
from megaminx_engine import MegaminxEngine
from pyraminx_engine import PyraminxEngine


@pytest.fixture(scope="module")
def pyra():
    return PyraminxEngine()


@pytest.mark.parametrize("mode", ["standard", "supercube"])
def test_cube_blocks(mode):
    assert group_order(CubeEngine(mode=mode), CUBE_GENERATORS) == KNOWN_ORDERS[("cube", mode)]


@pytest.mark.parametrize("mode", ["standard", "supercube"])
def test_cube_stickers_match_blocks(mode):
    """הייצוג המצומצם (כיווני מדבקות) נותן את אותו גודל כמו הייצוג הישיר."""
    eng = CubeEngine(mode=mode)
    assert group_order(eng, CUBE_GENERATORS, cube_directions(eng)) == KNOWN_ORDERS[("cube", mode)]


def test_pyraminx_no_tips(pyra):
    assert group_order(pyra, PYRAMINX_GENERATORS) == KNOWN_ORDERS[("pyraminx", "no tips")]


def test_pyraminx_with_tips(pyra):
    assert group_order(pyra, PYRAMINX_TIP_GENERATORS) == KNOWN_ORDERS[("pyraminx", "with tips")]


def test_permutations_are_faithful_on_a_sequence(pyra):
    """המכפלה של התמורות של R U שווה לתמורה של המטריצה של R U (הייצוג הוא הומומורפיזם)."""
    pyra.moves["RU"] = pyra.get_sequence_matrix("R U")
    try:
        (r, u, ru), _ = move_permutations(pyra, ["R", "U", "RU"])  # קריאה אחת: אותו אינדקס לנקודות
    finally:
        del pyra.moves["RU"]
    # sympy מפעיל משמאל לימין: p*q = קודם p ואז q
    assert r * u == ru
    assert u * r != ru


def test_wrong_move_is_detected(pyra):
    """באג טיפוסי, מהלך U שנבנה עם מטריצת הסיבוב של הציר של R, משנה את גודל החבורה."""
    from pyraminx_engine import LAYERS
    perm = np.arange(15)
    src, _ = __import__("structural").monomial_blocks(pyra.moves["U"], pyra.block_slices, pyra.dim_to_cubie)
    perm[:] = src
    bad = pyra.build_move_operator_sparse(perm, pyra.get_rotation_matrix("R"), LAYERS["U"])
    pyra.moves["U_bad"] = bad
    try:
        order = group_order(pyra, ["U_bad", "R", "L", "B"])
    except ValueError:
        order = None  # גם דחייה (המהלך לא סוגר את הכיוונים) היא זיהוי של הבאג
    finally:
        del pyra.moves["U_bad"]
    assert order != KNOWN_ORDERS[("pyraminx", "no tips")]


@pytest.mark.slow
def test_megaminx_standard():
    eng = MegaminxEngine(mode="standard")
    assert group_order(eng, MEGAMINX_GENERATORS, megaminx_directions()) == KNOWN_ORDERS[("megaminx", "standard")]


@pytest.mark.slow
def test_megaminx_supercube_regression():
    """ערך מחושב ולא מאומת (ראו group_order.py): בדיקת רגרסיה בלבד."""
    eng = MegaminxEngine(mode="supercube")
    order = group_order(eng, MEGAMINX_GENERATORS, megaminx_directions())
    assert order == MEGAMINX_SUPERCUBE_COMPUTED
    assert order == KNOWN_ORDERS[("megaminx", "standard")] * 5 ** 12


def test_megaminx_directions_are_faithful():
    """בכל משבצת יש לפחות שני כיוונים בלתי תלויים, כך שהם קובעים את הסיבוב."""
    for dirs in megaminx_directions():
        assert np.linalg.matrix_rank(np.array(dirs)) >= 2
