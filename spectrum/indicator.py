"""
מטריצת אינדיקטורים בלי data: רק האינדקסים.

במודל מסדר k כל שורה (מצב) מכילה בדיוק m = C(n, k) אחדות, אחת לכל k-יה של חלקים, וכל
k-יה c תופסת טווח עמודות משלה [offset_c, offset_c + width_c). לכן מספיק לשמור לכל k-יה
את הקוד המקומי של כל שורה, codes[c, i] < width_c, ולחשב את המכפלות ישירות:
    (X v)[i]               = Σ_c v[offset_c + codes[c, i]]          (gather)
    (Xᵀu)[offset_c + j]    = Σ_{i: codes[c,i]=j} u[i]               (bincount)
עם משקל לשורה r (√w, ו-0 לשורה שלא משתתפת בהתאמה) ונרמול עמודות s:
    X̃ = diag(r) · X · diag(s).
אין עותק של המטריצה אחרי הנרמול, ואין data. הקודים נשמרים ב-uint16 כשכל רוחב ≤ 65,536
(אחרת uint32): 2·N·m בתים, פי 6 פחות מ-CSR עם data ב-float64 ואינדקסים ב-int64.
העבודה היא לכל k-יה בנפרד: ה-gather קורא מוקטור של width_c ערכים בלבד (נכנס ל-cache),
ו-bincount כותב לטווח של width_c, כך שאין גישה אקראית לכל וקטור העמודות.
המכפלות רצות במקביל על קבוצות של k-יות (threads; numpy משחרר את ה-GIL ב-gather). נמדד
ב-relative_both סדר 3: matvec מ-1.9 ל-0.9 שניות ב-4 threads, rmatvec מ-1.5 ל-1.2-1.3
(bincount כמעט לא מרוויח). יותר מ-4 threads לא עזר (רוחב הפס של הזיכרון).
כללי: משמש כל פאזל וכל סדר (גם בשלב 3, ⟨R,U⟩).
"""
import itertools
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.sparse.linalg import LinearOperator

THREADS = 4
_POOL = ThreadPoolExecutor(THREADS)


class IndicatorMatrix:
    """
    Args:
        V: מערך (מצבים × משתנים) של מספרי נקודות
        n_points: מספר הנקודות האפשריות לכל משתנה
        k: סדר המודל (גודל הקבוצות של משתנים)
    """

    def __init__(self, V, n_points, k):
        N, n = V.shape
        combos = list(itertools.combinations(range(n), k))
        self.widths = np.array([int(np.prod([n_points[j] for j in c])) for c in combos], np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.widths)])
        dtype = np.uint16 if self.widths.max() <= 2 ** 16 else np.uint32
        if self.widths.max() > 2 ** 32:
            raise ValueError("k-יה עם יותר מ-2³² צירופים")
        self.codes = np.empty((len(combos), N), dtype)
        for c, combo in enumerate(combos):
            code = np.zeros(N, np.int64)
            for j in combo:
                code = code * n_points[j] + V[:, j]
            self.codes[c] = code
        self.shape = (N, int(self.offsets[-1]))
        self.m = len(combos)

    @property
    def nbytes(self):
        return self.codes.nbytes

    def _groups(self):
        """הקבוצות של k-יות, אחת לכל thread."""
        return [g for g in np.array_split(np.arange(self.m), THREADS) if g.size]

    def matvec(self, v, row_scale=None):
        """X·v, ואם נתון row_scale: diag(row_scale)·X·v."""
        def part(group):
            out = np.zeros(self.shape[0])
            for c in group:
                out += v[self.offsets[c]:self.offsets[c + 1]][self.codes[c]]
            return out
        out = sum(_POOL.map(part, self._groups()))
        return out if row_scale is None else out * row_scale

    def rmatvec(self, u, row_scale=None):
        """Xᵀ·u, ואם נתון row_scale: Xᵀ·diag(row_scale)·u."""
        if row_scale is not None:
            u = u * row_scale
        out = np.empty(self.shape[1])

        def part(group):  # כל k-יה כותבת לטווח עמודות משלה: אין התנגשויות בין threads
            for c in group:
                a, b = self.offsets[c], self.offsets[c + 1]
                out[a:b] = np.bincount(self.codes[c], weights=u, minlength=b - a)
        list(_POOL.map(part, self._groups()))
        return out

    def gram(self):
        """
        Xᵀ·X צפוף. בלוק של שתי k-יות c1, c2 הוא היסטוגרמה דו-ממדית של הקודים שלהן
        (bincount על c1·width_c2 + c2); בלוק של k-יה עם עצמה הוא אלכסוני (אחד לכל שורה).
        כל thread אחראי על k-יות c1 משלו, ולכן הבלוקים שהוא כותב לא חופפים לאחרים.
        """
        n = self.shape[1]
        G = np.zeros((n, n))

        def part(group):
            for c1 in group:
                a1, b1 = int(self.offsets[c1]), int(self.offsets[c1 + 1])
                code1 = self.codes[c1].astype(np.int64)
                diag = np.arange(a1, b1)
                G[diag, diag] += np.bincount(code1, minlength=b1 - a1)
                for c2 in range(c1 + 1, self.m):
                    a2, b2 = int(self.offsets[c2]), int(self.offsets[c2 + 1])
                    block = np.bincount(code1 * (b2 - a2) + self.codes[c2],
                                        minlength=(b1 - a1) * (b2 - a2)).reshape(b1 - a1, b2 - a2)
                    G[a1:b1, a2:b2] += block
                    G[a2:b2, a1:b1] += block.T
        # קבוצות משולבות (c, c+T, c+2T...), כי ל-k-יות הראשונות יש יותר זוגות
        list(_POOL.map(part, [range(t, self.m, THREADS) for t in range(THREADS)]))
        return G

    def column_sq_norms(self, row_scale=None):
        """‖עמודה‖² של diag(row_scale)·X: סכום r² על השורות שבהן העמודה דולקת."""
        sq = np.ones(self.shape[0]) if row_scale is None else row_scale ** 2
        return self.rmatvec(sq)

    def operator(self, row_scale=None, col_scale=None):
        """LinearOperator של diag(row_scale)·X·diag(col_scale), בשביל lsmr."""
        s = np.ones(self.shape[1]) if col_scale is None else col_scale
        return LinearOperator(
            self.shape, dtype=np.float64,
            matvec=lambda v: self.matvec(s * np.ravel(v), row_scale),
            rmatvec=lambda u: s * self.rmatvec(np.ravel(u), row_scale))
