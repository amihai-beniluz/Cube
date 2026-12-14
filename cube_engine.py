import numpy as np
import scipy.sparse as sp
from fractions import Fraction
import math
import re
import time
from structural import structural_order, structural_piece_orders
from cube_visualizer import CubeVisualizer

CENTER_INDICES = (4, 10, 12, 14, 16, 22)
CORE_INDEX = 13
MODES = ("standard", "supercube")


class CubeEngine:
    def __init__(self, mode="standard"):
        self.n_cubies = 27
        vec_i3 = np.eye(3).flatten(order='F')
        # המודל המלא (supercube): 27 בלוקים של 9, נבנה פעם אחת
        self.full_v_solved = np.tile(vec_i3, self.n_cubies)
        self.full_moves = self._generate_all_moves()
        self.set_mode(mode)

    # ------------------------------------------------------------------
    # מצבים: standard / supercube
    # ------------------------------------------------------------------
    @staticmethod
    def center_normal(i):
        """הנורמל המקורי של קוביה i (המיקום שלה ביחס למרכז הקוביה)."""
        return np.array([i // 9 - 1, (i % 9) // 3 - 1, i % 3 - 1])

    def set_mode(self, mode):
        """
        supercube: כל קוביה (כולל מרכזים) = בלוק של 9 (vec(R)), ממד 243.
        standard:  כל מרכז = בלוק של 3 בלבד, הווקטור Rᵀ·p (p = נורמל המשבצת),
                   כלומר הנורמל המקורי של המרכז שיושב במשבצת. ממד 207.
                   R·n = n  ⇔  Rᵀ·p = p, והסיבוב של המרכז סביב הציר שלו נעלם.
        האופרטור המוקטן הוא Π·M·Πᵀ, והוא נשאר ליניארי ואורתוגונלי.
        """
        if mode not in MODES:
            raise ValueError(f"מצב לא מוכר: {mode!r}. אפשרויות: {MODES}")
        self.mode = mode

        sizes = [3 if (mode == "standard" and i in CENTER_INDICES) else 9
                 for i in range(self.n_cubies)]
        offsets = np.concatenate([[0], np.cumsum(sizes)])
        self.dim_v = int(offsets[-1])
        self.block_slices = [slice(int(offsets[i]), int(offsets[i + 1])) for i in range(self.n_cubies)]
        self.dim_to_cubie = np.repeat(np.arange(self.n_cubies), sizes)

        if mode == "supercube":
            self.projection = None
            self.moves = self.full_moves
            self.v_solved = self.full_v_solved
            return

        # בניית Π: מטריצת בחירה (עם סימן) בגודל 207×243
        rows, cols, data = [], [], []
        for i in range(self.n_cubies):
            off = int(offsets[i])
            if i in CENTER_INDICES:
                p = self.center_normal(i)
                a = int(np.flatnonzero(p)[0])
                for j in range(3):  # (Rᵀp)_j = p_a · R[a, j],  R[a, j] נמצא ב- j*3+a (order='F')
                    rows.append(off + j); cols.append(i * 9 + j * 3 + a); data.append(p[a])
            else:
                for j in range(9):
                    rows.append(off + j); cols.append(i * 9 + j); data.append(1)
        P = sp.csc_matrix((data, (rows, cols)), shape=(self.dim_v, 243))
        self.projection = P
        self.moves = {name: (P @ op @ P.T).tocsc() for name, op in self.full_moves.items()}
        self.v_solved = P @ self.full_v_solved

    def is_solved(self, v, atol=1e-5):
        return np.allclose(v, self.v_solved, atol=atol)

    def brute_force_order(self, M, max_k=100000):
        """מפעיל את M שוב ושוב על המצב הפתור עד שחוזרים אליו."""
        v = self.v_solved
        for k in range(1, max_k + 1):
            v = M @ v
            if self.is_solved(v):
                return k
        raise RuntimeError(f"לא חזרנו למצב הפתור תוך {max_k} צעדים")

    def to_full_state(self, v):
        """
        ממיר וקטור מצב (בכל מצב) לווקטור 243 המלא, בשביל הוויזואלייזר.
        במצב standard הסיבוב של מרכז סביב הציר שלו לא ידוע, ולכן נבחר סיבוב
        מינימלי כלשהו ששולח את w (הנורמל המקורי) ל-p (המשבצת). זה לא משפיע על הציור.
        """
        if self.mode == "supercube":
            return v
        full = np.zeros(243)
        for i in range(self.n_cubies):
            block = v[self.block_slices[i]]
            if i not in CENTER_INDICES:
                full[i * 9:(i + 1) * 9] = block
                continue
            p = self.center_normal(i).astype(float)
            w = np.round(block)
            if np.allclose(w, p):
                R = np.eye(3)
            elif np.allclose(w, -p):
                a = np.roll(np.abs(p), 1)  # ציר ניצב ל-p
                R = 2 * np.outer(a, a) - np.eye(3)
            else:
                k = np.cross(w, p)
                K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                R = np.eye(3) + K + K @ K  # רודריגס עבור 90°
            full[i * 9:(i + 1) * 9] = R.flatten(order='F')
        return full

    def get_rotation_matrix(self, axis):
        if axis == 'x':
            return np.array([[1, 0, 0],
                             [0, 0, -1],
                             [0, 1, 0]])
        if axis == 'y':
            return np.array([[0, 0, 1],
                             [0, 1, 0],
                             [-1, 0, 0]])
        if axis == 'z':
            return np.array([[0, -1, 0],
                             [1, 0, 0],
                             [0, 0, 1]])
        return np.eye(3)

    def build_move_operator_sparse(self, permutation, R_matrix, layer_indices):
        """
        בונה את אופרטור המהלך.

        Args:
            permutation: פרמוטציה של כל 27 הקוביות
            R_matrix: מטריצת הסיבוב
            layer_indices: רשימת האינדקסים של הקוביות בשכבה שזז (לא כולל הפרמוטציה!)
        """
        orientation_op = np.kron(np.eye(3), R_matrix)
        identity_op = np.eye(9)

        rows, cols, data = [], [], []

        # מסכת הקוביות שצריכות להסתובב = כל הקוביות בשכבה
        layer_set = set(layer_indices)

        for target, source in enumerate(permutation):
            # האם הקובייה הזו נמצאת בשכבה שזז? אם כן - סובב!
            op = orientation_op if target in layer_set else identity_op

            for i in range(9):
                for j in range(9):
                    if op[i, j] != 0:
                        rows.append(target * 9 + i)
                        cols.append(source * 9 + j)
                        data.append(op[i, j])
        return sp.csc_matrix((data, (rows, cols)), shape=(243, 243))

    def _generate_all_moves(self):
        layers = {
            # --- שכבות X (קדימה/אחורה) ---
            'D_layer': {'axis': 'z', 'idx': [0, 3, 6, 9, 12, 15, 18, 21, 24],
                        'rot_idx': [6, 15, 24, 3, 12, 21, 0, 9, 18]},
            'E_layer': {'axis': 'z', 'idx': [1, 4, 7, 10, 13, 16, 19, 22, 25],
                        'rot_idx': [19, 10, 1, 22, 13, 4, 25, 16, 7]},
            'U_layer': {'axis': 'z', 'idx': [2, 5, 8, 11, 14, 17, 20, 23, 26],
                        'rot_idx': [20, 11, 2, 23, 14, 5, 26, 17, 8]},

            # --- שכבות Y (ימין/שמאל) ---
            'L_layer': {'axis': 'y', 'idx': [0, 1, 2, 9, 10, 11, 18, 19, 20],
                        'rot_idx': [18, 9, 0, 19, 10, 1, 20, 11, 2]},
            'M_layer': {'axis': 'y', 'idx': [3, 4, 5, 12, 13, 14, 21, 22, 23],
                        'rot_idx': [5, 14, 23, 4, 13, 22, 3, 12, 21]},
            'R_layer': {'axis': 'y', 'idx': [6, 7, 8, 15, 16, 17, 24, 25, 26],
                        'rot_idx': [8, 17, 26, 7, 16, 25, 6, 15, 24]},

            # --- שכבות Z (למעלה/למטה) ---
            'B_layer': {'axis': 'x', 'idx': [0, 1, 2, 3, 4, 5, 6, 7, 8],
                        'rot_idx': [2, 5, 8, 1, 4, 7, 0, 3, 6]},
            'S_layer': {'axis': 'x', 'idx': [9, 10, 11, 12, 13, 14, 15, 16, 17],
                        'rot_idx': [11, 14, 17, 10, 13, 16, 9, 12, 15]},
            'F_layer': {'axis': 'x', 'idx': [18, 19, 20, 21, 22, 23, 24, 25, 26],
                        'rot_idx': [24, 21, 18, 25, 22, 19, 26, 23, 20]}
        }

        ops = {}
        for name, data in layers.items():
            perm = np.arange(27)
            perm[data['idx']] = data['rot_idx']

            R = self.get_rotation_matrix(data['axis'])
            if name in ['U_layer','R_layer','F_layer','S_layer']:
                R_final = R.T
            else:
                R_final = R

            # העברת רשימת האינדקסים של השכבה
            ops[name] = self.build_move_operator_sparse(perm, R_final, data['idx'])

        # הגדרת המהלכים המורכבים נשארת זהה
        moves = {
            'U': ops['U_layer'], 'D': ops['D_layer'], 'L': ops['L_layer'],
            'R': ops['R_layer'], 'F': ops['F_layer'], 'B': ops['B_layer'],
            'M': ops['M_layer'], 'E': ops['E_layer'], 'S': ops['S_layer'],

            'x': ops['R_layer'] @ ops['M_layer'].T @ ops['L_layer'].T,
            'y': ops['U_layer'] @ ops['E_layer'].T @ ops['D_layer'].T,
            'z': ops['F_layer'] @ ops['S_layer'] @ ops['B_layer'].T,

            'u': ops['U_layer'] @ ops['E_layer'].T,
            'd': ops['D_layer'] @ ops['E_layer'],
            'r': ops['R_layer'] @ ops['M_layer'].T,
            'l': ops['L_layer'] @ ops['M_layer'],
            'f': ops['F_layer'] @ ops['S_layer'],
            'b': ops['B_layer'] @ ops['S_layer'].T
        }

        all_moves = {}
        for name, op in moves.items():
            all_moves[name] = op
            all_moves[name + "'"] = op.T
            all_moves[name + "2"] = op @ op

        return all_moves

    def sparse_power(self, matrix, n):
        """מימוש ידני ואופטימלי של Binary Exponentiation למטריצות דלילות"""
        if n == 0: return sp.eye(self.dim_v, format='csc')
        if n == 1: return matrix

        result = sp.eye(self.dim_v, format='csc')
        base = matrix
        while n > 0:
            if n % 2 == 1:
                result = result @ base
            base = base @ base
            n //= 2
        return result

    def parse_sequence(self, sequence_str):
        """
        ממיר נוסחה למטריצה אחת, עם סוגריים וחזקות.

        Returns:
            (מטריצה דלילה של כל הנוסחה, מספר המהלכים L)
        """
        algo = sequence_str.replace(" ", "")
        temp_data = {}

        def get_simple_data(seq):
            tokens = re.findall(r"([UDLRFBudlrfbMSExyz][2']?)", seq)
            m_res = sp.eye(self.dim_v, format='csc')
            count = 0
            for token in tokens:
                count += 1
                base = token[0]
                if token.endswith("'"):
                    m_res = self.moves[base].T @ m_res
                elif token.endswith('2'):
                    m_res = self.moves[base] @ (self.moves[base] @ m_res)
                else:
                    m_res = self.moves[base] @ m_res
            return m_res, count

        while '(' in algo:
            match = re.search(r"\(([^()]+)\)(\d*)", algo)
            if not match: break

            inner_content = match.group(1)
            multiplier = int(match.group(2)) if match.group(2) else 1

            m_inner = sp.eye(self.dim_v, format='csc')
            inner_count = 0

            parts = re.split(r"(TEMP_\d+)", inner_content)
            for p in parts:
                if p.startswith("TEMP_"):
                    m_inner = temp_data[p]['mat'] @ m_inner
                    inner_count += temp_data[p]['count']
                else:
                    m_p, c_p = get_simple_data(p)
                    m_inner = m_p @ m_inner
                    inner_count += c_p

            # שימוש בחישוב החזקה המהיר שלנו
            m_inner = self.sparse_power(m_inner, multiplier)

            placeholder = f"TEMP_{id(m_inner)}"
            temp_data[placeholder] = {'mat': m_inner, 'count': inner_count * multiplier}
            algo = algo[:match.start()] + placeholder + algo[match.end():]

        # חישוב סופי
        final_m = sp.eye(self.dim_v, format='csc')
        total_steps = 0
        final_parts = re.split(r"(TEMP_\d+)", algo)
        for p in final_parts:
            if p.startswith("TEMP_"):
                final_m = temp_data[p]['mat'] @ final_m
                total_steps += temp_data[p]['count']
            else:
                m_p, c_p = get_simple_data(p)
                final_m = m_p @ final_m
                total_steps += c_p
        return final_m, total_steps

    def get_sequence_matrix(self, sequence_str):
        """ממיר נוסחה למטריצה דלילה אחת (בלי מספר המהלכים; לזה יש parse_sequence)."""
        return self.parse_sequence(sequence_str)[0]

    def calculate_order_spectral(self, M):
        evals = np.linalg.eigvals(M.toarray())
        all_phases = []
        for ev in evals:
            phase = abs(np.angle(ev) / (2 * np.pi))
            if phase > 1e-8:
                frac = Fraction(phase).limit_denominator(5000)
                all_phases.append(frac.denominator)

        unique_orders = sorted(list(set(all_phases)))
        print(f"DEBUG - Found cycle components: {unique_orders}")

        res = 1
        for o in unique_orders:
            res = (res * o) // math.gcd(res, o)
        return res

    def structural_piece_orders(self, M):
        """לכל חלק: הסדר שלו מתוך פירוק התמורה למחזורים (O(nnz), בלי פירוק עצמי)."""
        return structural_piece_orders(M, self.block_slices, self.dim_to_cubie)

    def calculate_order_structural(self, M):
        """הסדר של M מתוך המבנה: LCM של אורך מחזור × סדר הסיבוב המצטבר, לכל מחזור."""
        return structural_order(M, self.block_slices, self.dim_to_cubie)

    def analyze_spectral_structure(self, M):
        """
        מנתח את המבנה המחזורי ומציג את המחזורים בצורה נכונה.
        """
        evals, evecs = np.linalg.eig(M.toarray())

        # מילון שמכיל לכל מחזור את הקוביות הרלוונטיות
        cycle_components = {}

        for idx, ev in enumerate(evals):
            phase = np.angle(ev) / (2 * np.pi)

            # טיפול בערכים קרובים לאפס
            if np.isclose(phase, 0, atol=1e-7) or np.isclose(abs(phase), 1, atol=1e-7):
                order = 1
            else:
                frac = Fraction(abs(phase)).limit_denominator(5000)
                order = frac.denominator

            # מציאת קוביות פעילות בווקטור העצמי
            active_dimensions = np.where(np.abs(evecs[:, idx]) > 1e-4)[0]
            active_cubies = set(int(self.dim_to_cubie[dim]) for dim in active_dimensions)

            if order not in cycle_components:
                cycle_components[order] = set()
            cycle_components[order].update(active_cubies)

        # הדפסה
        print("\n" + "=" * 40)
        print("🔍 ניתוח מבני ספקטרלי (Spectral Analysis)")
        print("=" * 40)

        for order in sorted(cycle_components.keys()):
            cubies = sorted(list(cycle_components[order]))
            if not cubies:
                continue

            corners = [c for c in cubies if c in [0, 2, 6, 8, 18, 20, 24, 26]]
            edges = [c for c in cubies if c in [1, 3, 5, 7, 9, 11, 15, 17, 19, 21, 23, 25]]
            centers = [c for c in cubies if c in [4, 10, 12, 13, 14, 16, 22]]

            if order == 1:
                print(f"🔹 מחזור 1 (סטטיות): {len(cubies)} קוביות.")
            else:
                print(f"🔸 מחזור {order}: {len(cubies)} קוביות משתתפות.")

            if corners:
                print(f"   ∟ פינות:   {corners}")
            if edges:
                print(f"   ∟ מקצועות: {edges}")
            if centers:
                print(f"   ∟ מרכזי:  {centers}")

        print("=" * 40)

        # חישוב הסדר האמיתי: LCM של כל המחזורים (לא כולל 1)
        relevant_orders = [o for o in cycle_components.keys() if o > 1]

        if not relevant_orders:
            return 1

        # שימוש ב-math.lcm (Python 3.9+)
        k = math.lcm(*relevant_orders)

        print(f"\n🔄 מחזורים זוהו: {relevant_orders}")
        print(f"📊 LCM (הסדר האמיתי): {k}")

        return k

    def verify_order_detailed(self, M, k_predicted):
        # בדיקה אחרי 2 צעדים (מה שציפינו שיקרה ב-T-Perm)
        M2 = np.linalg.matrix_power(M.toarray(), 2)
        v2 = M2 @ self.v_solved

        print("\n--- דוח ניתוח אחרי 2 ביצועים ---")
        for i in range(27):
            blk = self.block_slices[i]
            # השוואת הבלוק של הקובייה ה-i לבלוק הפתור שלה
            if not np.allclose(v2[blk], self.v_solved[blk], atol=1e-3):
                print(f"❌ קובייה {i} לא חזרה למצבה המקורי!")
                if v2[blk].size != 9:
                    continue  # מרכז במצב standard: רק כיוון הפאה, אין מטריצה
                # בדיקה אם המיקום חזר אבל הכיוון השתנה
                pos_solved = self.v_solved[blk].reshape(3, 3)
                pos_current = v2[blk].reshape(3, 3)
                if np.trace(pos_current.T @ pos_solved) > 0:  # המיון כלשהו במיקום
                    print(f"   מצב: המיקום נכון, אבל האוריינטציה 'מסובבת'.")


# --- Main ---
def choose_mode():
    print("\n🎛️  בחר מצב:")
    print("   1. standard  - קוביה רגילה (סיבוב מרכז סביב הציר שלו לא נחשב)")
    print("   2. supercube - גם הסיבוב של המרכזים נחשב")
    choice = input("בחירה (1/2, Enter = standard): ").strip().lower()
    return "supercube" if choice in ("2", "supercube", "s") else "standard"


if __name__ == "__main__":
    engine = CubeEngine(mode=choose_mode())
    visualizer = CubeVisualizer()
    print("--- מנוע ספקטרלי לקוביה הונגרית ---")
    print(f"🎛️  מצב נוכחי: {engine.mode} (הקלד 'mode' כדי להחליף, 'exit' ליציאה)")

    while True:
        user_input = input(f"\n[{engine.mode}] הזן נוסחה (לדוגמה: RUR'U', ניתן להשתמש בתווים UDLRFBudlrfbMSExyz): ")
        if user_input.lower() == 'exit':
            break
        if user_input.strip().lower() == 'mode':
            engine.set_mode(choose_mode())
            print(f"✅ עברנו למצב: {engine.mode}")
            continue

        try:
            start_time = time.time()

            # 1. חישוב מטריצת הרצף
            M_seq, L = engine.parse_sequence(user_input)
            print("מציג את מצב הקוביה אחרי הרצף...")
            v_after_seq = M_seq @ engine.v_solved
            visualizer.draw_cube(engine.to_full_state(v_after_seq), title=f"State after: {user_input}")

            # 2. חישוב הסדר (k) באמצעות ערכים עצמיים
            k = engine.analyze_spectral_structure(M_seq)
            k_struct = engine.calculate_order_structural(M_seq)
            # engine.print_full_spectral_table(M_seq)

            print(f"🔄 מחשב אימות עבור k={k}...")

            # 3. אימות: העלאת המטריצה בחזקת k ובדיקה אם חזרנו למצב הפתור
            # המרת המטריצה הדלילה למערך numpy רגיל לצורך העלאה בחזקה
            M_k = np.linalg.matrix_power(M_seq.toarray(), k)
            v_final = M_k @ engine.v_solved

            # בדיקה אם הווקטור הסופי זהה לווקטור הפתור
            is_solved = engine.is_solved(v_final)

            duration = time.time() - start_time

            print(f"\n📊 תוצאות עבור: {user_input} (מצב: {engine.mode})")
            print(f"   • סדר (k): {k}")
            print(f"   • סה\"כ מהלכים (L*k): {L * k}")
            print(f"   • זמן חישוב: {duration:.4f} שניות")
            print(f"   • סדר מבני (מחזורי התמורה): {k_struct} {'✅' if k_struct == k else '❌ שונה מהספקטרלי!'}")

            if is_solved:
                print("   • אימות: ✅ המודל מדויק! בביצוע k פעמים הקוביה חוזרת לפתרון מלא.")
            else:
                print("   • אימות: ❌ נמצאה סטייה. ייתכן שהסדר גבוה יותר או שיש שגיאה באוריינטציה.")
                # הרצת ניתוח מפורט כדי לראות מה השתבש
                engine.verify_order_detailed(M_seq, k)

        except Exception as e:
            print(f"❌ שגיאה בניתוח הרצף: {e}")
            print("ודא שהשתמשת באותיות חוקיות (U, D, L, R, F, B) ובפורמט נכון.")
