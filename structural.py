"""
חישוב סדר מבני: מנצל את המבנה של מטריצת מהלך במקום פירוק עצמי צפוף.

מטריצת מהלך (או רצף) היא מונומיאלית בבלוקים: בכל שורת-בלוק יש בלוק אחד בלבד
שאינו אפס, כלומר החלק במשבצת t מגיע מחלק אחד s, מסובב בבלוק אורתוגונלי.
לכן:
  1. מפרקים את התמורה של החלקים למחזורים - O(nnz).
  2. לכל מחזור באורך c מכפילים את הבלוקים לאורכו -> מטריצה קטנה Q (סיבוב מצטבר).
  3. M^k מחזירה את חלקי המחזור למקומם ולכיוונם בדיוק כש-k מתחלק ב- c · order(Q).
  4. הסדר של M = LCM של כל המחזורים.
זה אותו ספקטרום כמו בחישוב הספקטרלי: הערכים העצמיים של M על המחזור הם
שורשי c של הערכים העצמיים של Q - רק שכאן הכול במספרים שלמים, בלי ניחוש שברים.
"""
import math

import numpy as np


def _block_order(Q, max_order, atol):
    """הסדר של בלוק אורתוגונלי קטן: m הקטן ביותר עם Q^m = I."""
    eye = np.eye(Q.shape[0])
    P = Q
    for m in range(1, max_order + 1):
        if np.allclose(P, eye, atol=atol):
            return m
        P = Q @ P
    raise ValueError(f"לבלוק אין סדר עד {max_order} - המטריצה אינה מהלך חוקי")


def monomial_blocks(M, block_slices, dim_to_cubie):
    """
    מפרק מטריצה מונומיאלית בבלוקים: src[t] = החלק שמגיע למשבצת t,
    block[t] = הבלוק M[t, src[t]] (המטריצה הקטנה שמסובבת אותו בדרך).

    Args:
        M: מטריצה דלילה, מונומיאלית בבלוקים
        block_slices: לכל חלק, טווח הממדים שלו בווקטור המצב
        dim_to_cubie: לכל ממד, לאיזה חלק הוא שייך
    """
    M = M.tocsr()
    n = len(block_slices)
    src = [0] * n
    block = [None] * n
    for t, rows in enumerate(block_slices):
        sources = set(dim_to_cubie[M[rows].nonzero()[1]].tolist())
        if len(sources) != 1:
            raise ValueError(f"המשבצת {t} מקבלת מ-{sorted(sources)}: המטריצה אינה מונומיאלית בבלוקים")
        src[t] = sources.pop()
        block[t] = M[rows, block_slices[src[t]]].toarray()
    return src, block


def structural_piece_orders(M, block_slices, dim_to_cubie, max_block_order=12, atol=1e-6):
    """לכל חלק: אחרי כמה ביצועים של M הוא חוזר למקומו ולכיוונו (הארגומנטים כמו ב-monomial_blocks)."""
    n = len(block_slices)
    src, block = monomial_blocks(M, block_slices, dim_to_cubie)

    orders = [0] * n
    for start in range(n):
        if orders[start]:
            continue
        # הולכים אחורה לאורך המחזור: start <- src[start] <- ...
        cycle, Q, t = [], np.eye(block[start].shape[0]), start
        while True:
            cycle.append(t)
            Q = Q @ block[t]
            t = src[t]
            if t == start:
                break
        order = len(cycle) * _block_order(Q, max_block_order, atol)
        for t in cycle:
            orders[t] = order
    return orders


def structural_order(M, block_slices, dim_to_cubie, **kwargs):
    """הסדר של M: LCM של הסדרים של כל המחזורים."""
    return math.lcm(*structural_piece_orders(M, block_slices, dim_to_cubie, **kwargs))
