"""
גודל החבורה שהמהלכים יוצרים (Schreier-Sims): עוגן חיצוני לנכונות של הגדרות המהלכים.

השיטות לחישוב סדר (ספקטרלית, מבנית, הכפלה חוזרת) מחושבות כולן מאותן מטריצות מהלך,
ולכן ההסכמה ביניהן לא מוכיחה שהמהלכים נכונים. גודל החבורה ידוע מהספרות לכל פאזל,
ומהלך אחד שגוי (או שכנות שגויה בין פאות) כמעט תמיד משנה אותו.

השיטה: כל מטריצת מהלך מונומיאלית בבלוקים, כלומר החלק במשבצת s עובר למשבצת t
ווקטור הכיוון שלו x (הבלוק שלו בווקטור המצב) הופך ל-B·x. לכן המהלך הוא תמורה על
הנקודות (משבצת, כיוון). אוספים את כל הנקודות הישיגות מהמצב הפתור (BFS), נותנים
לכל אחת אינדקס, ובונים מכל מהלך תמורה. הפעולה נאמנה: אם איבר מקבע כל נקודה, אז כל
חלק, בכל משבצת ובכל כיוון, נשאר במקומו ובכיוונו, כלומר האיבר הוא הזהות.
"""
import time

import numpy as np
from sympy.combinatorics import Permutation, PermutationGroup

from structural import monomial_blocks

# יוצרים וגדלים ידועים (מהספרות). הקוביה: רק סיבובי פאות, בלי פרוסות ובלי סיבובי קוביה.
CUBE_GENERATORS = ["U", "D", "L", "R", "F", "B"]
PYRAMINX_GENERATORS = ["U", "R", "L", "B"]
PYRAMINX_TIP_GENERATORS = PYRAMINX_GENERATORS + ["u", "r", "l", "b"]
MEGAMINX_GENERATORS = ["U", "F", "R", "L", "BR", "BL", "DR", "DL", "DBR", "DBL", "B", "D"]

KNOWN_ORDERS = {
    ("cube", "standard"): 43252003274489856000,
    ("cube", "supercube"): 88580102706155225088000,
    ("pyraminx", "no tips"): 933120,
    ("pyraminx", "with tips"): 75582720,  # = 933120 · 3⁴
    ("megaminx", "standard"):
        100669616553523347122516032313645505168688116411019768627200000000000,
}

# מגהמינקס במצב supercube: ערך מחושב ולא מאומת. אין לו מקור חיצוני שווה אמון, והוא
# יוצא מהמהלכים של המנוע עצמו, ולכן הוא רק בדיקת רגרסיה ולא הוכחה שהמהלכים נכונים.
# הוא שווה בדיוק ל-standard × 5¹²: הסיבובים של 12 המרכזים חופשיים לגמרי. זה סביר, כי כל
# סיבוב פאה הוא תמורה זוגית (מחזורים של 5) של המקצועות והפינות, ואין אילוץ שקושר אותם
# לסיבובי המרכזים (בניגוד לקוביה, שבה היחס הוא 4⁶ / 2).
MEGAMINX_SUPERCUBE_COMPUTED = \
    24577543103887535918583015701573609660324247170659123200000000000000000000000


def _key(x):
    """מפתח יציב לווקטור כיוון (המטריצות במגהמינקס ובפירמינקס אינן שלמות)."""
    return tuple(np.round(x, 6) + 0.0)  # + 0.0 מאחד את 0.0- עם 0.0


def _rotation_of_block(B):
    """הסיבוב G מתוך בלוק של 9 מהצורה I₃ ⊗ G."""
    G = B[:3, :3]
    if not np.allclose(B, np.kron(np.eye(3), G)):
        raise ValueError("הבלוק אינו מהצורה I₃ ⊗ G")
    return G


def move_permutations(engine, generators, directions=None):
    """
    ממיר כל מהלך לתמורה על הנקודות (משבצת, כיוון) הישיגות מהמצב הפתור.

    שני ייצוגים של "כיוון":
    - ברירת מחדל: הבלוק של החלק בווקטור המצב (9 מספרים, או 3 למרכז במצב standard).
      זה הייצוג הישיר, אבל במגהמינקס יש 60 כיוונים אפשריים בכל משבצת של פינה
      ו-3000 נקודות בסך הכול, ו-Schreier-Sims של sympy איטי מאוד על זה.
    - directions[slot] = רשימה של כיוונים (וקטורי 3, במצב הפתור) שמוצמדים למשבצת,
      למשל הנורמלים של המדבקות של החלק. נקודה = (משבצת, כיוון d), ומהלך שולח אותה
      ל-(t, G·d), כאשר G הוא הסיבוב בבלוק (I₃ ⊗ G). הייצוג נאמן אם הכיוונים של כל
      משבצת קובעים את הסיבוב: שני כיוונים בלתי תלויים לפחות (למרכז: הנורמל ועוד כיוון).
      משבצת עם בלוק של 3 (מרכז במצב standard) נשארת בייצוג הישיר.

    Returns:
        (רשימת תמורות sympy, מספר הנקודות)
    """
    n = len(engine.block_slices)
    # לכל יוצר: dst[s] = המשבצת שהחלק מ-s מגיע אליה, block[t] = הבלוק שמסובב אותו בדרך
    moves = []
    for name in generators:
        src, block = monomial_blocks(engine.moves[name], engine.block_slices, engine.dim_to_cubie)
        dst = [0] * n
        for t, s in enumerate(src):
            dst[s] = t
        rot = [_rotation_of_block(B) if directions is not None and B.shape == (9, 9) else None
               for B in block]
        moves.append((dst, block, rot))

    def act(move, slot, kind, x):
        dst, block, rot = move
        t = dst[slot]
        return t, (rot[t] if kind == "d" else block[t]) @ x

    index = {}  # (משבצת, סוג, מפתח) -> אינדקס
    points = []
    queue = []

    def visit(slot, kind, x):
        k = (slot, kind, _key(x))
        if k not in index:
            index[k] = len(points)
            points.append((slot, kind, x))
            queue.append(k)

    for t in range(n):
        solved = engine.v_solved[engine.block_slices[t]]
        if directions is not None and solved.size == 9:
            for d in directions[t]:
                visit(t, "d", np.asarray(d, dtype=float))
        else:
            visit(t, "v", solved)
    head = 0
    while head < len(queue):
        slot, kind, x = points[index[queue[head]]]
        head += 1
        for move in moves:
            t, y = act(move, slot, kind, x)
            visit(t, kind, y)

    perms = []
    for name, move in zip(generators, moves):
        image = []
        for slot, kind, x in points:
            t, y = act(move, slot, kind, x)
            image.append(index[(t, kind, _key(y))])
        if len(set(image)) != len(image):
            raise ValueError(f"המהלך {name} אינו תמורה על הנקודות (משבצת, כיוון)")
        perms.append(Permutation(image))
    return perms, len(points)


def cube_directions(engine):
    """לכל משבצת בקוביה: הנורמלים של המדבקות שלה, ולמרכזים גם כיוון ניצב (בשביל הסיבוב שלהם)."""
    directions = []
    for i in range(engine.n_cubies):
        p = engine.center_normal(i)
        dirs = [np.eye(3)[a] * p[a] for a in range(3) if p[a]]
        if len(dirs) == 1:
            dirs.append(np.roll(np.abs(p), 1))
        elif not dirs:  # הליבה: לא זזה אף פעם, אבל צריכה כיוונים שקובעים את הסיבוב שלה
            dirs = [np.eye(3)[0], np.eye(3)[1]]
        directions.append(dirs)
    return directions


def megaminx_directions():
    """לכל משבצת במגהמינקס: הנורמלים של הפאות של החלק, ולמרכז גם הנורמל של פאה שכנה."""
    from megaminx_engine import FACE_NORMALS, FACES, PIECES, CENTERS
    directions = []
    for i, faces in PIECES.items():
        dirs = [FACE_NORMALS[f] for f in faces]
        if i in CENTERS:
            dirs.append(next(FACE_NORMALS[g] for g in FACES
                             if np.isclose(FACE_NORMALS[g] @ FACE_NORMALS[faces[0]], 1 / np.sqrt(5))))
        directions.append(dirs)
    return directions


def group_order(engine, generators, directions=None):
    """גודל החבורה שהמהלכים generators יוצרים (Schreier-Sims של sympy)."""
    perms, _ = move_permutations(engine, generators, directions)
    return PermutationGroup(perms).order()


def compute_all():
    """
    מחשב את כל הגדלים, אחד אחרי השני (generator):
    (פאזל, מצב, ייצוג, נקודות, מחושב, ידוע או None, שניות).
    הקוביה מחושבת בשני הייצוגים, כבדיקה צולבת של הייצוג המצומצם.
    """
    from cube_engine import CubeEngine
    from pyraminx_engine import PyraminxEngine
    from megaminx_engine import MegaminxEngine

    cube_std, cube_sup = CubeEngine(mode="standard"), CubeEngine(mode="supercube")
    pyra = PyraminxEngine()
    cases = [
        ("cube", "standard", "blocks", cube_std, CUBE_GENERATORS, None),
        ("cube", "standard", "stickers", cube_std, CUBE_GENERATORS, cube_directions(cube_std)),
        ("cube", "supercube", "blocks", cube_sup, CUBE_GENERATORS, None),
        ("cube", "supercube", "stickers", cube_sup, CUBE_GENERATORS, cube_directions(cube_sup)),
        ("pyraminx", "no tips", "blocks", pyra, PYRAMINX_GENERATORS, None),
        ("pyraminx", "with tips", "blocks", pyra, PYRAMINX_TIP_GENERATORS, None),
        ("megaminx", "standard", "stickers", MegaminxEngine(mode="standard"), MEGAMINX_GENERATORS,
         megaminx_directions()),
        ("megaminx", "supercube", "stickers", MegaminxEngine(mode="supercube"), MEGAMINX_GENERATORS,
         megaminx_directions()),
    ]
    for puzzle, mode, rep, engine, gens, directions in cases:
        start = time.time()
        perms, degree = move_permutations(engine, gens, directions)
        order = PermutationGroup(perms).order()
        known = KNOWN_ORDERS.get((puzzle, mode))
        yield puzzle, mode, rep, degree, order, known, time.time() - start


if __name__ == "__main__":
    print("🔢 גודל החבורה (Schreier-Sims)")
    print("=" * 50)
    for puzzle, mode, rep, degree, order, known, secs in compute_all():
        if known is None:
            status = "⚠️ מחושב, לא מאומת"
        else:
            status = "✅ תואם לערך הידוע" if order == known else f"❌ שונה מהערך הידוע {known}"
        print(f"{puzzle} ({mode}, {rep}): {order}")
        print(f"   ∟ {status} | {degree} נקודות | {secs:.2f} שניות", flush=True)
