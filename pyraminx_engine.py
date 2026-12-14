import numpy as np
import scipy.sparse as sp
import math
import re
from fractions import Fraction

# שוחזר מתוך __pycache__/pyraminx_engine.cpython-313.pyc (ההערות המקוריות לא נשמרו ב-bytecode)

# --- גאומטריה: אותם קודקודים כמו ב-PyraminxVisualizer ---
_H = math.sqrt(2 / 3)
VERTICES = {
    'U': np.array([0, _H, 0]),
    # כשמסתכלים על הפאה הקדמית (מול B) עם U למעלה, הצופה עומד בצד z שלילי ומסתכל לכיוון +z,
    # ולכן ימין במסך הוא x שלילי: R חייב להיות ב-x שלילי, אחרת הפירמידה היא תמונת מראה.
    'L': np.array([0.5, 0, -math.sqrt(3) / 6]),
    'R': np.array([-0.5, 0, -math.sqrt(3) / 6]),
    'B': np.array([0, 0, math.sqrt(3) / 3]),
}
CENTROID = sum(VERTICES.values()) / 4

# כל חלק = ממוצע הקודקודים שלו (זהה ל-centers בוויזואלייזר)
PIECES = {
    0: 'R', 1: 'RB', 2: 'UR', 3: 'UB', 4: 'U', 5: 'RL', 6: 'LB', 7: 'UL',
    8: 'L', 9: 'URLB', 10: 'RBL', 11: 'URB', 12: 'LBU', 13: 'ULR', 14: 'B',
}

# סוגי החלקים (לפי מספר הקודקודים בשם): קצה, מקצוע, מרכז צירי; URLB הוא הליבה ולא זז אף פעם
TIPS = [i for i, p in PIECES.items() if len(p) == 1]
EDGES = [i for i, p in PIECES.items() if len(p) == 2]
AXIAL_CENTERS = [i for i, p in PIECES.items() if len(p) == 3]
CORE = [i for i, p in PIECES.items() if len(p) == 4]

# שכבה של קודקוד X: הקצה (tip), 3 המקצועות שנוגעים בו, והמרכז הצירי שלו.
# המרכז הצירי יושב על הציר של X, במרכז הפאה שמול X (10/11/12/13).
# תבנית של מהלך אחד: אות גדולה = שכבה (2 שכבות), אות קטנה = קצה (tip) בלבד, ' = הפוך
MOVE_PATTERN = r"[URLBurlb]'?"

LAYERS = {
    'U': [4, 2, 3, 7, 10],
    'R': [0, 1, 2, 5, 12],
    'L': [8, 5, 6, 7, 11],
    'B': [14, 1, 3, 6, 13],
}


def piece_position(i):
    """מיקום החלק i ביחס למרכז הפירמידה."""
    return sum(VERTICES[c] for c in PIECES[i]) / len(PIECES[i]) - CENTROID


class PyraminxEngine:
    """
    מנוע ספקטרלי לפירמינקס - מבוסס על ייצוג מטריצות סיבוב 3×3 לכל חלק.
    15 חלקים × 9 אלמנטים = 135 ממדים
    """

    def __init__(self):
        self.n_cubies = 15
        self.dim_v = 135

        # מצב פתור: מטריצת יחידה לכל חלק
        vec_i3 = np.eye(3).flatten(order='F')
        self.v_solved = np.tile(vec_i3, self.n_cubies)

        # יצירת כל המהלכים
        self.moves = self._generate_all_moves()

    def get_rotation_matrix(self, axis_name):
        """
        מחזיר מטריצת סיבוב של 120° סביב אחד מצירי הפירמינקס.
        הצירים מתאימים לפאות: U (עליון), R (ימני), L (שמאלי), B (אחורי)
        כיוון: עם כיוון השעון כשמסתכלים על הקודקוד מבחוץ (הסימון המקובל).
        """
        theta = -2 * np.pi / 3

        # הציר: מהמרכז אל הקודקוד (וקטור יחידה), באותה גאומטריה של הוויזואלייזר
        axis = VERTICES[axis_name] - CENTROID
        v = axis / np.linalg.norm(axis)

        # נוסחת רודריגס
        K = np.array([
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0]
        ])

        R = np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)
        return R

    def build_move_operator_sparse(self, permutation, R_matrix, layer_indices):
        """
        בונה אופרטור מהלך דליל (sparse) שמבצע:
        1. תמורה (permutation) של החלקים
        2. סיבוב (rotation) של החלקים בשכבה הנעה

        Args:
            permutation: מערך של 15 אינדקסים - לאן כל חלק עובר
            R_matrix: מטריצת סיבוב 3×3
            layer_indices: רשימת החלקים שמסתובבים (לא רק משתנים מקום)
        """
        orientation_op = np.kron(np.eye(3), R_matrix)

        rows, cols, data = [], [], []
        layer_set = set(layer_indices)

        for target_idx in range(self.n_cubies):
            source_idx = permutation[target_idx]

            # חלק בשכבה מסתובב, חלק מחוץ לשכבה נשאר כמו שהוא
            op = orientation_op if target_idx in layer_set else np.eye(9)

            for i in range(9):
                for j in range(9):
                    if abs(op[i, j]) > 1e-9:
                        rows.append(target_idx * 9 + i)
                        cols.append(source_idx * 9 + j)
                        data.append(op[i, j])

        return sp.csc_matrix((data, (rows, cols)), shape=(self.dim_v, self.dim_v))

    def _generate_all_moves(self):
        """
        יוצר את כל מהלכי הפירמינקס הבסיסיים:
        U, R, L, B - תמורה וסיבוב של 5 חלקים (קצה, 3 מקצועות, מרכז צירי)
        u, r, l, b - סיבוב של הקצה בלבד (הוא יושב על הציר, אז לא זז ממקומו)
        """
        positions = np.array([piece_position(i) for i in range(self.n_cubies)])
        all_moves = {}

        for move_name, idx in LAYERS.items():
            R = self.get_rotation_matrix(move_name)

            # התמורה נגזרת מהגאומטריה: החלק שמגיע ל-t הוא s כך ש- R·pos(s) = pos(t)
            perm = np.arange(self.n_cubies)
            for t in idx:
                dist = np.linalg.norm(positions - R.T @ positions[t], axis=1)
                s = int(np.argmin(dist))
                if dist[s] > 1e-9 or s not in idx:
                    raise ValueError(f"מהלך {move_name}: לא נמצא חלק מקור עבור {t}")
                perm[t] = s

            op = self.build_move_operator_sparse(perm, R, idx)

            all_moves[move_name] = op
            all_moves[move_name + "'"] = op.T

            tip = next(i for i in idx if PIECES[i] == move_name)
            tip_op = self.build_move_operator_sparse(np.arange(self.n_cubies), R, [tip])
            all_moves[move_name.lower()] = tip_op
            all_moves[move_name.lower() + "'"] = tip_op.T

        return all_moves

    def get_sequence_matrix(self, sequence):
        """
        ממיר רצף מהלכים (כמו "R U R' U'") למטריצה אחת.

        Args:
            sequence: מחרוזת עם מהלכים (רווחים אופציונליים)

        Returns:
            מטריצה דלילה המייצגת את כל הרצף
        """
        tokens = re.findall(MOVE_PATTERN, sequence)

        final_matrix = sp.eye(self.dim_v, format='csc')

        for token in tokens:
            final_matrix = self.moves[token] @ final_matrix

        return final_matrix

    def apply_sequence(self, sequence, state=None):
        """
        מבצע רצף מהלכים על מצב נתון.

        Args:
            sequence: רצף מהלכים
            state: וקטור מצב (ברירת מחדל: פתור)

        Returns:
            וקטור המצב החדש
        """
        if state is None:
            state = self.v_solved

        M = self.get_sequence_matrix(sequence)
        return M @ state

    def is_solved(self, v, atol=1e-5):
        return np.allclose(v, self.v_solved, atol=atol)

    def brute_force_order(self, M, max_k=10000):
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
        """
        הסדר של M מתוך הערכים העצמיים בלבד.
        M אורתוגונלית ושייכת לחבורה סופית, לכן כל ערך עצמי הוא שורש יחידה e^(2πi·p/q),
        ו-M^k = I בדיוק כש-k מתחלק בכל המכנים q. הסדר = LCM של המכנים.
        """
        evals = np.linalg.eigvals(M.toarray())
        return math.lcm(*{self._eigen_order(ev) for ev in evals})

    def spectral_piece_orders(self, M):
        """
        לכל חלק: אחרי כמה ביצועים של M הוא חוזר למקומו ולכיוונו.
        כל וקטור עצמי מערב רק חלקים שהמחזור שלהם מכיל את הערך העצמי שלו,
        אז הסדר של חלק = LCM של סדרי הערכים העצמיים שהווקטורים שלהם נוגעים בו.
        """
        evals, evecs = np.linalg.eig(M.toarray())
        orders = [1] * self.n_cubies
        for ev, vec in zip(evals, evecs.T):
            q = self._eigen_order(ev)
            for dim in np.where(np.abs(vec) > 1e-4)[0]:
                piece = dim // 9
                orders[piece] = math.lcm(orders[piece], q)
        return orders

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
            for label, group in (("קצוות", TIPS), ("מקצועות", EDGES), ("מרכזים צירים", AXIAL_CENTERS), ("ליבה", CORE)):
                names = [PIECES[i] for i in pieces if i in group]
                if names:
                    print(f"   ∟ {label}: {names}")
        print("=" * 40)

        k = math.lcm(*orders)
        print(f"📊 LCM (הסדר): {k}")
        return k


def validate_sequence(sequence):
    """זורק שגיאה אם יש בנוסחה תווים שהמנוע לא מכיר (במקום להתעלם מהם בשקט)."""
    leftover = re.sub(MOVE_PATTERN + r"|\s", "", sequence)
    if leftover:
        raise ValueError(f"תווים לא חוקיים: {leftover!r} (מותר: U R L B, u r l b לקצוות, עם ' להיפוך)")


if __name__ == "__main__":
    import time
    from PyraminxVisualizer import PyraminxShellVisualizer

    print("🔺 Pyraminx Spectral Engine")
    print("=" * 50)

    engine = PyraminxEngine()
    visualizer = PyraminxShellVisualizer()
    print("הקלד 'exit' ליציאה")

    while True:
        user_input = input("\nהזן נוסחה (לדוגמה: RUR'U' או r'U, ניתן להשתמש בתווים URLB ובקצוות urlb): ")
        if user_input.strip().lower() == 'exit':
            break

        try:
            validate_sequence(user_input)
            start_time = time.time()

            M_seq = engine.get_sequence_matrix(user_input)
            L = len(re.findall(MOVE_PATTERN, user_input))

            # הסדר מתוך הערכים העצמיים, ואימות בהעלאה בחזקה
            k = engine.analyze_spectral_structure(M_seq)
            verified = engine.is_solved(np.linalg.matrix_power(M_seq.toarray(), k) @ engine.v_solved)
            duration = time.time() - start_time

            print(f"\n📊 תוצאות עבור: {user_input}")
            print(f"   • סדר (k): {k}")
            print(f"   • סה\"כ מהלכים (L*k): {L * k}")
            print(f"   • זמן חישוב: {duration:.4f} שניות")
            if verified:
                print("   • אימות: ✅ בביצוע k פעמים הפירמינקס חוזר לפתרון מלא.")
            else:
                print(f"   • אימות: ❌ סטייה! סדר בהכפלה חוזרת: {engine.brute_force_order(M_seq)}")

            print("מציג את מצב הפירמינקס אחרי הרצף...")
            visualizer.draw(M_seq @ engine.v_solved, title=f"State after: {user_input}")

        except Exception as e:
            print(f"❌ שגיאה בניתוח הרצף: {e}")
