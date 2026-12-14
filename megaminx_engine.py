import itertools
import math
import re
from fractions import Fraction

import numpy as np
import scipy.sparse as sp

from structural import structural_order, structural_piece_orders

# --- גאומטריה: דודקהדרון, z למעלה, x ימינה, y אחורה (הצופה עומד ב- y שלילי) ---
# הנורמלים של 12 הפאות הם קודקודי איקוסהדרון: U למעלה, טבעת עליונה של 5 פאות,
# טבעת תחתונה של 5 פאות (מוזזת ב-36°), ו-D למטה.
# זווית אזימוט φ נמדדת מהחזית (F) לכיוון ימין (R): כיוון = (sin φ, -cos φ).
_SIN_E, _COS_E = 1 / math.sqrt(5), 2 / math.sqrt(5)  # הגובה של הטבעות: arctan(1/2)


def _ring_normal(azimuth_deg, up):
    phi = math.radians(azimuth_deg)
    return np.array([_COS_E * math.sin(phi), -_COS_E * math.cos(phi), _SIN_E if up else -_SIN_E])


FACE_NORMALS = {
    'U': np.array([0.0, 0.0, 1.0]),
    # טבעת עליונה
    'F': _ring_normal(0, True),
    'R': _ring_normal(72, True),
    'BR': _ring_normal(144, True),
    'BL': _ring_normal(216, True),
    'L': _ring_normal(288, True),
    # טבעת תחתונה: כל פאה מול פאה של הטבעת העליונה
    'DR': _ring_normal(36, False),    # מול BL
    'DBR': _ring_normal(108, False),  # מול L
    'B': _ring_normal(180, False),    # מול F
    'DBL': _ring_normal(252, False),  # מול R
    'DL': _ring_normal(324, False),   # מול BR
    'D': np.array([0.0, 0.0, -1.0]),
}
FACES = list(FACE_NORMALS)


def _adjacent(a, b):
    """שתי פאות שכנות (חולקות צלע): הזווית בין הנורמלים היא arccos(1/√5)."""
    return np.isclose(FACE_NORMALS[a] @ FACE_NORMALS[b], 1 / math.sqrt(5))


# החלקים: 12 מרכזים, 30 מקצועות, 20 פינות. כל חלק = קבוצת הפאות שהוא נוגע בהן.
CENTERS = list(range(12))
_EDGE_FACES = [p for p in itertools.combinations(FACES, 2) if _adjacent(*p)]
_CORNER_FACES = [t for t in itertools.combinations(FACES, 3)
                 if all(_adjacent(a, b) for a, b in itertools.combinations(t, 2))]
PIECES = {i: (f,) for i, f in enumerate(FACES)}
PIECES.update({12 + i: p for i, p in enumerate(_EDGE_FACES)})
PIECES.update({42 + i: t for i, t in enumerate(_CORNER_FACES)})
EDGES = list(range(12, 42))
CORNERS = list(range(42, 62))
N_PIECES = len(PIECES)

# שכבה של פאה X: כל החלקים שנוגעים ב-X (מרכז, 5 מקצועות, 5 פינות)
LAYERS = {f: [i for i, p in PIECES.items() if f in p] for f in FACES}
MODES = ("standard", "supercube")

# סימון ההגרלות של WCA (סימון Pochmann, תקנה 12d), כפי שהוא ממומש ב-TNoodle, המגריל הרשמי:
# R++ / R-- = bigTurn(DBR, ±2): כל הפאזל חוץ מהשכבה של L מסתובב ב-144° סביב הציר של DBR,
#             עם כיוון השעון (++) או נגדו (--) במבט על DBR.
# D++ / D-- = bigTurn(D, ±2): כל הפאזל חוץ מהשכבה של U מסתובב ב-144° סביב הציר של D.
# האות R לא מתייחסת לפאה R: הציר הוא של DBR, והשכבה שנשארת במקומה היא L (הפאה שמול DBR).
POCHMANN_AXES = {'R': 'DBR', 'D': 'D'}

# תבנית של מהלך אחד: מהלך Pochmann, או שם פאה (השמות הארוכים קודם, כדי ש-DBR לא ייקרא D B R).
# ' להיפוך יכול לבוא לפני החזקה או אחריה (U'2 או U2', כמו בהגרלות של WCA), אבל לא בשני המקומות.
# שימו לב: BR היא הפאה BR. כדי לבצע B ואחריו R כותבים "B R" עם רווח.
POCHMANN_PATTERN = r"[RD](?:\+\+|--)"
FACE_PATTERN = "(?:" + "|".join(sorted(FACES, key=len, reverse=True)) + ")"
TOKEN_PATTERN = re.compile(r"\s+|(?P<pochmann>" + POCHMANN_PATTERN + r")(?P<pochmann_pow>\d*)"
                           r"|(?P<face>" + FACE_PATTERN + r")(?P<pre>'?)(?P<move_pow>\d*)(?P<post>'?)"
                           r"|(?P<open>\()|(?P<close>\))(?P<close_pow>\d*)")


def piece_name(i):
    return "-".join(PIECES[i])


def piece_position(i):
    """כיוון החלק i מהמרכז: הנורמל של מרכז, אמצע צלע, או קודקוד (וקטור יחידה)."""
    v = sum(FACE_NORMALS[f] for f in PIECES[i])
    return v / np.linalg.norm(v)


def opposite_face(face):
    return next(f for f in FACES if np.allclose(FACE_NORMALS[f], -FACE_NORMALS[face]))


def corner_vertex(faces):
    """הקודקוד של הדודקהדרון שבו נפגשות 3 פאות: חיתוך המישורים n·x = 1 (רדיוס פנימי 1)."""
    N = np.array([FACE_NORMALS[f] for f in faces])
    return np.linalg.solve(N, np.ones(3))


def rotation_about(axis, theta):
    """מטריצת סיבוב בזווית theta סביב axis (נוסחת רודריגס)."""
    v = axis / np.linalg.norm(axis)
    K = np.array([[0, -v[2], v[1]],
                  [v[2], 0, -v[0]],
                  [-v[1], v[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def rotation_from_to(a, b):
    """סיבוב כלשהו ששולח וקטור יחידה a לווקטור יחידה b."""
    c = a @ b
    if np.isclose(c, 1):
        return np.eye(3)
    if np.isclose(c, -1):
        perp = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0])
        return rotation_about(perp, np.pi)
    return rotation_about(np.cross(a, b), math.acos(np.clip(c, -1, 1)))


class MegaminxEngine:
    """
    מנוע ספקטרלי למגהמינקס: מטריצת סיבוב 3×3 לכל אחד מ-62 החלקים.

    supercube: כל חלק (כולל מרכזים) = בלוק של 9, ממד 62 × 9 = 558.
    standard:  כל מרכז = בלוק של 3 בלבד (Rᵀ·p, הנורמל המקורי של המרכז שבמשבצת),
               כי סיבוב של מרכז סביב הציר שלו לא נראה. ממד 50 × 9 + 12 × 3 = 486.
    """

    def __init__(self, mode="standard"):
        self.n_cubies = N_PIECES
        self.full_dim = 9 * N_PIECES
        self.full_v_solved = np.tile(np.eye(3).flatten(order='F'), N_PIECES)
        self.full_moves = self._generate_all_moves()
        self.set_mode(mode)

    # ------------------------------------------------------------------
    # מצבים: standard / supercube (כמו במנוע הקובייה)
    # ------------------------------------------------------------------
    def set_mode(self, mode):
        if mode not in MODES:
            raise ValueError(f"מצב לא מוכר: {mode!r}. אפשרויות: {MODES}")
        self.mode = mode

        sizes = [3 if (mode == "standard" and i in CENTERS) else 9 for i in range(N_PIECES)]
        offsets = np.concatenate([[0], np.cumsum(sizes)])
        self.dim_v = int(offsets[-1])
        self.block_slices = [slice(int(offsets[i]), int(offsets[i + 1])) for i in range(N_PIECES)]
        self.dim_to_cubie = np.repeat(np.arange(N_PIECES), sizes)

        if mode == "supercube":
            self.projection = None
            self.moves = self.full_moves
            self.v_solved = self.full_v_solved
            return

        # Π: לכל מרכז שומרים (Rᵀp)_j = Σ_a p_a·R[a, j], כאשר R[a, j] נמצא ב- j*3+a (order='F')
        rows, cols, data = [], [], []
        for i in range(N_PIECES):
            off = int(offsets[i])
            if i in CENTERS:
                p = FACE_NORMALS[PIECES[i][0]]
                for j in range(3):
                    for a in range(3):
                        if abs(p[a]) > 1e-12:
                            rows.append(off + j); cols.append(i * 9 + j * 3 + a); data.append(p[a])
            else:
                for j in range(9):
                    rows.append(off + j); cols.append(i * 9 + j); data.append(1.0)
        P = sp.csc_matrix((data, (rows, cols)), shape=(self.dim_v, self.full_dim))
        self.projection = P
        self.moves = {name: (P @ op @ P.T).tocsc() for name, op in self.full_moves.items()}
        self.v_solved = P @ self.full_v_solved

    def to_full_state(self, v):
        """
        ממיר וקטור מצב (בכל מצב) לווקטור 558 המלא, בשביל הוויזואלייזר.
        במצב standard הסיבוב של מרכז סביב הציר שלו לא ידוע, ולכן נבחר סיבוב
        כלשהו ששולח את w (הנורמל המקורי) ל-p (המשבצת). זה לא משפיע על הציור.
        """
        if self.mode == "supercube":
            return v
        full = np.zeros(self.full_dim)
        for i in range(N_PIECES):
            block = v[self.block_slices[i]]
            if i in CENTERS:
                p = FACE_NORMALS[PIECES[i][0]]
                block = rotation_from_to(block / np.linalg.norm(block), p).flatten(order='F')
            full[i * 9:(i + 1) * 9] = block
        return full

    # ------------------------------------------------------------------
    # מהלכים
    # ------------------------------------------------------------------
    @staticmethod
    def get_rotation_matrix(face):
        """סיבוב של 72° עם כיוון השעון כשמסתכלים על הפאה מבחוץ."""
        return rotation_about(FACE_NORMALS[face], -2 * np.pi / 5)

    def build_move_operator_sparse(self, permutation, R_matrix, layer_indices):
        """
        אופרטור מהלך דליל: החלק שמגיע למשבצת t הוא permutation[t],
        וחלקים בשכבה מסתובבים ב-R (הבלוק I₃ ⊗ R).
        """
        orientation_op = np.kron(np.eye(3), R_matrix)
        layer_set = set(layer_indices)
        rows, cols, data = [], [], []
        for target in range(N_PIECES):
            source = permutation[target]
            op = orientation_op if target in layer_set else np.eye(9)
            for i in range(9):
                for j in range(9):
                    if abs(op[i, j]) > 1e-12:
                        rows.append(target * 9 + i)
                        cols.append(source * 9 + j)
                        data.append(op[i, j])
        return sp.csc_matrix((data, (rows, cols)), shape=(self.full_dim, self.full_dim))

    def _turn_operator(self, name, R, idx):
        """אופרטור שמסובב ב-R את החלקים idx; התמורה נגזרת מהגאומטריה: R·pos(s) = pos(t)."""
        positions = np.array([piece_position(i) for i in range(N_PIECES)])
        perm = np.arange(N_PIECES)
        for t in idx:
            dist = np.linalg.norm(positions - R.T @ positions[t], axis=1)
            s = int(np.argmin(dist))
            if dist[s] > 1e-9 or s not in idx:
                raise ValueError(f"מהלך {name}: לא נמצא חלק מקור עבור {piece_name(t)}")
            perm[t] = s
        return self.build_move_operator_sparse(perm, R, idx)

    def _generate_all_moves(self):
        """12 מהלכי פאה (ב-72°), ו-4 מהלכי Pochmann של הגרלות WCA (ב-144°)."""
        all_moves = {}
        for face, idx in LAYERS.items():
            op = self._turn_operator(face, self.get_rotation_matrix(face), idx)
            all_moves[face] = op
            all_moves[face + "'"] = op.T.tocsc()

        for letter, axis in POCHMANN_AXES.items():
            fixed = set(LAYERS[opposite_face(axis)])
            idx = [i for i in range(N_PIECES) if i not in fixed]
            R = self.get_rotation_matrix(axis)
            op = self._turn_operator(letter + "++", R @ R, idx)
            all_moves[letter + "++"] = op
            all_moves[letter + "--"] = op.T.tocsc()
        return all_moves

    # ------------------------------------------------------------------
    # נוסחאות
    # ------------------------------------------------------------------
    def sparse_power(self, matrix, n):
        """העלאה בחזקה בשיטת Binary Exponentiation על מטריצה דלילה."""
        result = sp.eye(self.dim_v, format='csc')
        base = matrix
        while n > 0:
            if n % 2 == 1:
                result = base @ result
            base = base @ base
            n //= 2
        return result

    def parse_sequence(self, sequence):
        """
        ממיר נוסחה למטריצה אחת, עם סוגריים (גם מקוננים) וחזקות:
        "R U R' U'", "(R U)5", "BR2 DBL'", "((R U)2 F')3",
        וגם הגרלות של WCA: "R++ D-- R++ D++ U2'".

        Returns:
            (מטריצה דלילה, מספר המהלכים L). מהלך עם חזקה נספר כמהלך אחד,
            וקבוצה בחזקה n נספרת n פעמים.
        """
        stack = [[sp.eye(self.dim_v, format='csc'), 0]]
        pos = 0
        while pos < len(sequence):
            m = TOKEN_PATTERN.match(sequence, pos)
            if not m:
                raise ValueError(f"תו לא חוקי במיקום {pos}: {sequence[pos]!r} "
                                 f"(מותר: {' '.join(FACES)}, R++ R-- D++ D--, ' להיפוך, סוגריים וחזקות)")
            pos = m.end()
            if m.group("face") or m.group("pochmann"):
                if m.group("face"):
                    if m.group("pre") and m.group("post"):
                        raise ValueError(f"היפוך כפול במיקום {m.start()}: {m.group(0)!r}")
                    name = m.group("face") + ("'" if m.group("pre") or m.group("post") else "")
                    n = int(m.group("move_pow") or 1)
                else:
                    name = m.group("pochmann")
                    n = int(m.group("pochmann_pow") or 1)
                stack[-1][0] = self.sparse_power(self.moves[name], n) @ stack[-1][0]
                stack[-1][1] += 1
            elif m.group("open"):
                stack.append([sp.eye(self.dim_v, format='csc'), 0])
            elif m.group("close"):
                if len(stack) == 1:
                    raise ValueError(f"סוגר ')' בלי '(' מתאים במיקום {m.start()}")
                inner, count = stack.pop()
                n = int(m.group("close_pow") or 1)
                stack[-1][0] = self.sparse_power(inner, n) @ stack[-1][0]
                stack[-1][1] += count * n
        if len(stack) > 1:
            raise ValueError("חסר ')' לסגירת סוגריים")
        M, L = stack[0]
        return M.tocsc(), L

    def get_sequence_matrix(self, sequence):
        """ממיר נוסחה למטריצה דלילה אחת (בלי מספר המהלכים; לזה יש parse_sequence)."""
        return self.parse_sequence(sequence)[0]

    def apply_sequence(self, sequence, state=None):
        if state is None:
            state = self.v_solved
        return self.get_sequence_matrix(sequence) @ state

    def is_solved(self, v, atol=1e-5):
        return np.allclose(v, self.v_solved, atol=atol)

    # ------------------------------------------------------------------
    # סדר
    # ------------------------------------------------------------------
    def brute_force_order(self, M, max_k=100000):
        """מפעיל את M שוב ושוב על המצב הפתור עד שחוזרים אליו."""
        v = self.v_solved
        for k in range(1, max_k + 1):
            v = M @ v
            if self.is_solved(v):
                return k
        raise RuntimeError(f"לא חזרנו למצב הפתור תוך {max_k} צעדים")

    @staticmethod
    def _eigen_order(ev):
        """הסדר של ערך עצמי על מעגל היחידה: e^(2πi·p/q) -> q (ו-1 עבור ערך עצמי 1)."""
        phase = abs(np.angle(ev) / (2 * np.pi))
        if phase < 1e-8:
            return 1
        return Fraction(phase).limit_denominator(5000).denominator

    def calculate_order_spectral(self, M):
        """הסדר = LCM של המכנים של הפאזות של כל הערכים העצמיים."""
        evals = np.linalg.eigvals(M.toarray())
        return math.lcm(*{self._eigen_order(ev) for ev in evals})

    def spectral_piece_orders(self, M):
        """לכל חלק: LCM של סדרי הערכים העצמיים שהווקטורים העצמיים שלהם נוגעים בו."""
        evals, evecs = np.linalg.eig(M.toarray())
        orders = [1] * N_PIECES
        for ev, vec in zip(evals, evecs.T):
            q = self._eigen_order(ev)
            for dim in np.where(np.abs(vec) > 1e-4)[0]:
                piece = int(self.dim_to_cubie[dim])
                orders[piece] = math.lcm(orders[piece], q)
        return orders

    def structural_piece_orders(self, M):
        """לכל חלק: הסדר שלו מתוך פירוק התמורה למחזורים (O(nnz), בלי פירוק עצמי)."""
        return structural_piece_orders(M, self.block_slices, self.dim_to_cubie)

    def calculate_order_structural(self, M):
        """הסדר של M מתוך המבנה: LCM של אורך מחזור × סדר הסיבוב המצטבר, לכל מחזור."""
        return structural_order(M, self.block_slices, self.dim_to_cubie)

    def analyze_spectral_structure(self, M):
        """מדפיס את פירוק M למחזורים (לפי סוג חלק) ומחזיר את הסדר: LCM של כל המחזורים."""
        orders = self.spectral_piece_orders(M)
        by_order = {}
        for piece, q in enumerate(orders):
            by_order.setdefault(q, []).append(piece)

        print("\n" + "=" * 40)
        print("🔍 ניתוח מבני ספקטרלי (Spectral Analysis)")
        print("=" * 40)
        for q in sorted(by_order):
            pieces = by_order[q]
            if q == 1:
                print(f"🔹 מחזור 1 (סטטיים): {len(pieces)} חלקים.")
            else:
                print(f"🔸 מחזור {q}: {len(pieces)} חלקים משתתפים.")
            for label, group in (("פינות", CORNERS), ("מקצועות", EDGES), ("מרכזים", CENTERS)):
                names = [piece_name(i) for i in pieces if i in group]
                if names:
                    print(f"   ∟ {label}: {names}")
        print("=" * 40)

        k = math.lcm(*orders)
        print(f"📊 LCM (הסדר): {k}")
        return k


def choose_mode():
    print("\n🎛️  בחר מצב:")
    print("   1. standard  - מגהמינקס רגיל (סיבוב מרכז סביב הציר שלו לא נחשב)")
    print("   2. supercube - גם הסיבוב של המרכזים נחשב")
    choice = input("בחירה (1/2, Enter = standard): ").strip().lower()
    return "supercube" if choice in ("2", "supercube", "s") else "standard"


if __name__ == "__main__":
    import time
    from megaminx_visualizer import MegaminxVisualizer

    print("⬟ Megaminx Spectral Engine")
    print("=" * 50)

    engine = MegaminxEngine(mode=choose_mode())
    visualizer = MegaminxVisualizer()
    print(f"🎛️  מצב נוכחי: {engine.mode} (הקלד 'mode' כדי להחליף, 'exit' ליציאה)")
    print(f"   פאות: {' '.join(FACES)}  (BR היא פאה אחת; ל-B ואחריו R כתבו 'B R')")
    print("   הגרלות WCA: R++ R-- D++ D-- U U' U2 U2'  (החזיקו את הלבן למעלה ואת הירוק מקדימה)")

    while True:
        user_input = input(f"\n[{engine.mode}] הזן נוסחה (לדוגמה: R U R' U', (R U)5 או BR2 DBL'): ")
        if user_input.strip().lower() == 'exit':
            break
        if user_input.strip().lower() == 'mode':
            engine.set_mode(choose_mode())
            print(f"✅ עברנו למצב: {engine.mode}")
            continue

        try:
            start_time = time.time()

            M_seq, L = engine.parse_sequence(user_input)

            k = engine.analyze_spectral_structure(M_seq)
            k_struct = engine.calculate_order_structural(M_seq)
            verified = engine.is_solved(engine.sparse_power(M_seq, k) @ engine.v_solved)
            duration = time.time() - start_time

            print(f"\n📊 תוצאות עבור: {user_input} (מצב: {engine.mode})")
            print(f"   • סדר (k): {k}")
            print(f"   • סה\"כ מהלכים (L*k): {L * k}")
            print(f"   • זמן חישוב: {duration:.4f} שניות")
            print(f"   • סדר מבני (מחזורי התמורה): {k_struct} {'✅' if k_struct == k else '❌ שונה מהספקטרלי!'}")
            if verified:
                print("   • אימות: ✅ בביצוע k פעמים המגהמינקס חוזר לפתרון מלא.")
            else:
                print(f"   • אימות: ❌ סטייה! סדר בהכפלה חוזרת: {engine.brute_force_order(M_seq)}")

            print("מציג את מצב המגהמינקס אחרי הרצף...")
            visualizer.draw(engine.to_full_state(M_seq @ engine.v_solved), title=f"State after: {user_input}")

        except Exception as e:
            print(f"❌ שגיאה בניתוח הרצף: {e}")
