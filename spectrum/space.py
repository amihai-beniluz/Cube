"""
מרחב המצבים של פאזל, כטבלה מלאה: מצב = (משבצת, אוריינטציה) לכל חלק.

כל מטריצת מהלך מונומיאלית בבלוקים (structural.monomial_blocks): החלק במשבצת s עובר
למשבצת t, והבלוק שלו x הופך ל-B·x. לכן לכל חלק אוספים את הנקודות (משבצת, בלוק)
הישיגות מהמצב הפתור, ממספרים אותן, וכל מהלך הופך לטבלת חיפוש על המספרים האלה.
המצב של הפאזל = וקטור של מספרי נקודות, אחד לכל חלק, מקודד כמספר אחד בבסיס מעורב.
זה כללי לכל המנועים: אין כאן שום ידע על קוביה או פירמינקס.

המהלכים ב-half-turn metric: לכל יוצר g כל החזקות g, g², ... עד לפני הזהות.
הקבוצה סגורה להפכי, ולכן ב-BFS שכנים של שכבה k נמצאים רק בשכבות k-1, k, k+1.
"""
import numpy as np

from structural import monomial_blocks


def _key(x):
    """מפתח יציב לבלוק (המטריצות בפירמינקס ובמגהמינקס אינן שלמות)."""
    return tuple(np.round(x, 6) + 0.0)  # + 0.0 מאחד את 0.0- עם 0.0


def _member(x, sorted_set):
    """לכל איבר של x: האם הוא נמצא במערך הממוין sorted_set."""
    if sorted_set.size == 0:
        return np.zeros(x.size, bool)
    i = np.minimum(np.searchsorted(sorted_set, x), sorted_set.size - 1)
    return sorted_set[i] == x


class StateSpace:
    """
    Args:
        engine: מנוע עם moves, block_slices, dim_to_cubie, v_solved
        generators: שמות המהלכים ב-engine.moves (רק הבסיסיים, החזקות נוצרות כאן)
        pieces: החלקים שנכנסים למצב. חלק שלא זז אף פעם (נקודה אחת) מושמט.
                הקבוצה חייבת להיות סגורה: חלק מהרשימה לא נכנס למשבצת של חלק מחוץ לה.
    """

    BFS_CHUNK = 1 << 22  # מצבים בחזית לכל חתיכה (השכנים: חתיכה × מהלכים × 8 בתים)

    def __init__(self, engine, generators, pieces):
        n = len(engine.block_slices)
        gens = []  # לכל יוצר: dst[s] = המשבצת שהחלק מ-s מגיע אליה, block[t] = הסיבוב בדרך
        for name in generators:
            src, block = monomial_blocks(engine.moves[name], engine.block_slices, engine.dim_to_cubie)
            dst = [0] * n
            for t, s in enumerate(src):
                dst[s] = t
            gens.append((dst, block))

        # BFS נפרד לכל חלק על הנקודות (משבצת, בלוק) שלו
        piece_points, piece_tables = [], []
        allowed = set(pieces)
        for p in pieces:
            start = (p, engine.v_solved[engine.block_slices[p]])
            index, points = {(p, _key(start[1])): 0}, [start]
            head = 0
            while head < len(points):
                s, x = points[head]
                head += 1
                for dst, block in gens:
                    t = dst[s]
                    if t not in allowed:
                        raise ValueError(f"החלק {p} נכנס למשבצת {t}, מחוץ לרשימת החלקים")
                    y = block[t] @ x
                    if (t, _key(y)) not in index:
                        index[(t, _key(y))] = len(points)
                        points.append((t, y))
            tables = np.empty((len(gens), len(points)), np.int32)
            for g, (dst, block) in enumerate(gens):
                for i, (s, x) in enumerate(points):
                    t = dst[s]
                    tables[g, i] = index[(t, _key(block[t] @ x))]
            if len(points) > 1:
                piece_points.append(points)
                piece_tables.append(tables)
        self.pieces = [pts[0][0] for pts in piece_points]
        # (משבצת, אוריינטציה) לכל נקודה: האוריינטציה = מספר הבלוק בתוך המשבצת, לפי סדר הגילוי
        self.point_labels = []
        for pts in piece_points:
            seen = {}
            labels = []
            for s, x in pts:
                seen.setdefault(s, {}).setdefault(_key(x), len(seen.get(s, {})))
                labels.append((s, seen[s][_key(x)]))
            self.point_labels.append(labels)

        # מהלכים: כל החזקות של כל יוצר, עד שחוזרים לזהות על כל החלקים
        self.move_names, tables = [], []
        for g, name in enumerate(generators):
            power = [np.arange(t.shape[1], dtype=np.int32) for t in piece_tables]
            for k in range(1, 100):
                power = [t[g][q] for t, q in zip(piece_tables, power)]
                if all((q == np.arange(q.size)).all() for q in power):
                    break
                self.move_names.append(name if k == 1 else f"{name}^{k}")
                tables.append(power)
            else:
                raise ValueError(f"למהלך {name} אין סדר עד 100")
        self.move_tables = tables  # move_tables[m][j][point] = הנקודה החדשה של חלק j

        self.n_points = np.array([len(p) for p in piece_points], np.int64)
        self.radix = np.concatenate([[1], np.cumprod(self.n_points[:-1])]).astype(np.int64)
        if np.prod(self.n_points.astype(float)) >= 2 ** 62:
            raise ValueError("מרחב הקידוד גדול מדי ל-int64")

    # ------------------------------------------------------------------
    def decode(self, codes):
        """קודים -> מערך (מצבים × חלקים) של מספרי נקודות."""
        return ((codes[:, None] // self.radix) % self.n_points).astype(np.int32)

    def apply(self, codes, m):
        """מפעיל את המהלך m על מערך קודים (וקטורי)."""
        V = self.decode(codes)
        out = np.zeros(codes.size, np.int64)
        for j, table in enumerate(self.move_tables[m]):
            out += table[V[:, j]].astype(np.int64) * self.radix[j]
        return out

    def neighbours(self, codes):
        """מערך (מצבים × מהלכים) של קודי השכנים."""
        V = self.decode(codes)
        out = np.zeros((codes.size, len(self.move_tables)), np.int64)
        for m, tables in enumerate(self.move_tables):
            for j, table in enumerate(tables):
                out[:, m] += table[V[:, j]].astype(np.int64) * self.radix[j]
        return out

    def bfs(self):
        """
        BFS וקטורי מהמצב הפתור. מחזיר (codes, dist, nbr):
        codes ממוינים, dist[i] = המרחק של codes[i], nbr[i, m] = האינדקס של השכן במהלך m.
        """
        solved = np.zeros(1, np.int64)  # כל חלק בנקודה 0, שהיא המצב הפתור שלו
        layers = [solved]
        prev, cur = np.empty(0, np.int64), solved
        while cur.size:
            # בחתיכות של החזית, כדי שהשכנים (חזית × מהלכים) לא ייווצרו כולם בבת אחת.
            # cur ו-prev ממוינים (פלט של unique), ולכן הסינון הוא searchsorted, בלי מיון נוסף
            parts = []
            for a in range(0, cur.size, self.BFS_CHUNK):
                nb = np.unique(self.neighbours(cur[a:a + self.BFS_CHUNK]))
                parts.append(nb[~_member(nb, cur) & ~_member(nb, prev)])
            nb = np.unique(np.concatenate(parts))
            del parts
            prev, cur = cur, nb
            if nb.size:
                layers.append(nb)
        codes = np.concatenate(layers)
        dist = np.repeat(np.arange(len(layers), dtype=np.int8), [l.size for l in layers])
        order = np.argsort(codes)
        codes, dist = codes[order], dist[order]
        nbr = np.empty((codes.size, len(self.move_tables)), np.int32)
        chunk = 1 << 20
        for a in range(0, codes.size, chunk):
            nbr[a:a + chunk] = np.searchsorted(codes, self.neighbours(codes[a:a + chunk]))
        return codes, dist, nbr
