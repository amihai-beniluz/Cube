"""
מערכת ייחוס חלופית לפירמינקס (שלב 2ב).

המרכזים הציריים מסתובבים עם השכבה, ולכן "מקצוע במקום" מוגדר רק יחסית אליהם. בקידוד
הרגיל המקצוע נמדד במערכת הקבועה של המנוע. כאן הוא נמדד ביחס למרכז שכן: אם המרכז של
שכבה X מסובב c פעמים, מפעילים על הנקודה של המקצוע את X^(-c), כלומר "מחזירים את השכבה
של המרכז לאפס" ורואים איפה המקצוע היה נמצא. מקצוע שלא נמצא בשכבה X לא זז מזה.

לכל מקצוע יש שני מרכזים שכנים: המרכזים של שתי השכבות שהמשבצת הביתית שלו שייכת אליהן
(שתי האותיות בשם, למשל UR ← המרכזים של U ושל R). שלוש גרסאות:
- first / second: כל מקצוע ביחס למרכז השכן הראשון או השני (לפי הסדר U, R, L, B).
  זה קידוד חד-חד-ערכי של אותם מצבים, עם אותו מספר משתנים ועמודות כמו הקידוד הרגיל.
- both: לכל מקצוע שני משתנים, אחד ביחס לכל מרכז שכן (16 משתנים במקום 10). זה כבר לא
  אותו מבנה סדרים: זוג משתנים של אותו מקצוע הוא פונקציה של מקצוע ושני מרכזים.
המרכזים עצמם נשארים כמו שהם.
"""
import numpy as np

from pyraminx_engine import AXIAL_CENTERS, EDGES, LAYERS

VARIANTS = ("first", "second", "both")


def _center_of_layer(layer):
    (c,) = [p for p in LAYERS[layer] if p in AXIAL_CENTERS]
    return c


def pyraminx_relative(space, V, variant):
    """
    Args:
        space: StateSpace של פירמינקס בלי קצוות (spectrum.puzzles.pyraminx_no_tips)
        V: מערך (מצבים × חלקים) של מספרי נקודות, מ-space.decode
        variant: first, second או both
    Returns:
        (V חדש, מספר הנקודות לכל משתנה, שמות המשתנים)
    """
    if variant not in VARIANTS:
        raise ValueError(f"גרסה לא מוכרת: {variant!r}. אפשרויות: {VARIANTS}")
    col = {p: j for j, p in enumerate(space.pieces)}
    move = {name: m for m, name in enumerate(space.move_names)}

    # לכל שכבה: הסיבוב של המרכז שלה (0, 1, 2) בכל מצב, וטבלאות X^0, X^-1, X^-2 לכל מקצוע
    rotation, inverse = {}, {}
    for layer in LAYERS:
        c = col[_center_of_layer(layer)]
        forward = space.move_tables[move[layer]][c]
        power = np.zeros(space.n_points[c], np.int64)
        point = 0
        for k in range(3):
            power[point] = k
            point = forward[point]
        if point != 0 or len(set(power.tolist())) != 3:
            raise ValueError(f"למרכז של {layer} אין 3 סיבובים")
        rotation[layer] = power[V[:, c]]
        inverse[layer] = {e: np.stack([np.arange(space.n_points[col[e]]),
                                       space.move_tables[move[f"{layer}^2"]][col[e]],  # X^-1 = X^2
                                       space.move_tables[move[layer]][col[e]]])        # X^-2 = X
                          for e in EDGES}

    columns, n_points, names = [], [], []
    for e in EDGES:
        neighbours = [layer for layer in LAYERS if e in LAYERS[layer]]
        chosen = {"first": neighbours[:1], "second": neighbours[1:], "both": neighbours}[variant]
        for layer in chosen:
            columns.append(inverse[layer][e][rotation[layer], V[:, col[e]]])
            n_points.append(space.n_points[col[e]])
            names.append(f"edge {e} / center {layer}")
    for c in AXIAL_CENTERS:
        columns.append(V[:, col[c]])
        n_points.append(space.n_points[col[c]])
        names.append(f"center {c}")
    return np.stack(columns, 1).astype(np.int32), np.array(n_points, np.int64), names
