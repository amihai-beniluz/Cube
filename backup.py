import numpy as np
import scipy.sparse as sp
from fractions import Fraction
import math
import re
import time
from cube_visualizer import CubeVisualizer


class QuantumCubeEngine:
    def __init__(self):
        self.n_cubies = 27
        self.dim_v = 243
        self.indices = np.arange(27).reshape((3, 3, 3))

        # וקטור המצב הפתור
        vec_i3 = np.eye(3).flatten(order='F')
        self.v_solved = np.tile(vec_i3, self.n_cubies)

        self.moves = self._generate_all_moves()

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

    def get_sequence_matrix(self, sequence_str):
        algo = sequence_str.replace(" ", "")

        # מילון לשמירת המטריצות והמשקלים (כמות המהלכים שהן מייצגות)
        temp_data = {}

        def get_simple_data(seq):
            tokens = re.findall(r"([UDLRFBudlrfbMSExyz][2']?)", seq)
            m_res = sp.eye(self.dim_v, format='csc')
            count = 0
            for token in tokens:
                base = token[0]
                # ספירת מהלכים: מהלך עם '2' הוא עדיין מהלך אחד ברצף,
                # אבל אם אתה רוצה לספור אותו כ-2, שנה ל: count += (2 if '2' in token else 1)
                count += 1
                if token.endswith("'"):
                    m_res = self.moves[base].T @ m_res
                elif token.endswith('2'):
                    m_base = self.moves[base]
                    m_res = (m_base @ m_base) @ m_res
                else:
                    m_res = self.moves[base] @ m_res
            return m_res, count

        while '(' in algo:
            match = re.search(r"\(([^()]+)\)(\d*)", algo)
            if not match: break

            inner_content = match.group(1)
            multiplier = int(match.group(2)) if match.group(2) else 1

            # חישוב המטריצה והספירה הפנימית
            m_inner = sp.eye(self.dim_v, format='csc')
            inner_total_count = 0

            # פירוק לפי Placeholders קיימים
            parts = re.split(r"(TEMP_\d+)", inner_content)
            for p in parts:
                if p.startswith("TEMP_"):
                    m_inner = temp_data[p]['mat'] @ m_inner
                    inner_total_count += temp_data[p]['count']
                else:
                    m_p, c_p = get_simple_data(p)
                    m_inner = m_p @ m_inner
                    inner_total_count += c_p

            # החלה של המכפל (Multiplier)
            final_count = inner_total_count * multiplier
            if multiplier > 1:
                m_inner = sp.csc_matrix(np.linalg.matrix_power(m_inner.toarray(), multiplier))
            elif multiplier == 0:
                m_inner = sp.eye(self.dim_v, format='csc')
                final_count = 0

            placeholder = f"TEMP_{id(m_inner)}"
            temp_data[placeholder] = {'mat': m_inner, 'count': final_count}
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

        # ניהול מטריצות זמניות עבור חלקי הסוגריים שחושבו
        temp_matrices = {}

        while '(' in algo:
            # מוצא את הביטוי הפנימי ביותר: (ביטוי)מספר
            match = re.search(r"\(([^()]+)\)(\d*)", algo)
            if not match: break

            inner_content = match.group(1)
            multiplier = int(match.group(2)) if match.group(2) else 1

            # חישוב המטריצה של מה שבתוך הסוגריים
            # אם יש שם Placeholder, נשלוף אותו מהמילון
            m_inner = sp.eye(self.dim_v, format='csc')
            parts = re.split(r"(TEMP_\d+)", inner_content)
            for p in parts:
                if p.startswith("TEMP_"):
                    m_inner = temp_matrices[p] @ m_inner
                else:
                    m_inner = matrix_from_simple_seq(p) @ m_inner

            # העלאה בחזקה לוגריתמית יעילה
            if multiplier > 1:
                m_inner = sp.csc_matrix(np.linalg.matrix_power(m_inner.toarray(), multiplier))
            elif multiplier == 0:
                m_inner = sp.eye(self.dim_v, format='csc')

            # החלפת הביטוי ב-Placeholder
            placeholder = f"TEMP_{id(m_inner)}"
            temp_matrices[placeholder] = m_inner
            algo = algo[:match.start()] + placeholder + algo[match.end():]

        # חישוב סופי של המחרוזת שנותרה
        final_m = sp.eye(self.dim_v, format='csc')
        final_parts = re.split(r"(TEMP_\d+)", algo)
        total_tokens_count = 0  # לצורך הדיווח ב-Main

        for p in final_parts:
            if p.startswith("TEMP_"):
                final_m = temp_matrices[p] @ final_m
                total_tokens_count += 1
            else:
                final_m = matrix_from_simple_seq(p) @ final_m
                total_tokens_count += len(re.findall(r"([UDLRFBudlrfbMSExyz][2']?)", p))

        return final_m, total_tokens_count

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
            active_cubies = set(int(dim // 9) for dim in active_dimensions)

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
            start = i * 9
            end = (i + 1) * 9
            # השוואת הבלוק של הקובייה ה-i לבלוק הפתור שלה
            if not np.allclose(v2[start:end], self.v_solved[start:end], atol=1e-3):
                print(f"❌ קובייה {i} לא חזרה למצבה המקורי!")
                # בדיקה אם המיקום חזר אבל הכיוון השתנה
                pos_solved = self.v_solved[start:end].reshape(3, 3)
                pos_current = v2[start:end].reshape(3, 3)
                if np.trace(pos_current.T @ pos_solved) > 0:  # המיון כלשהו במיקום
                    print(f"   מצב: המיקום נכון, אבל האוריינטציה 'מסובבת'.")


# --- Main ---
if __name__ == "__main__":
    engine = QuantumCubeEngine()
    visualizer = CubeVisualizer()
    print("--- מנוע ספקטרלי לקוביה הונגרית (עם אימות עצמי) ---")

    while True:
        user_input = input("\nהזן נוסחה (לדוגמה: RUR'U', T-Perm, או 'exit'): ")
        if user_input.lower() == 'exit':
            break

        try:
            start_time = time.time()

            # 1. חישוב מטריצת הרצף
            M_seq, L = engine.get_sequence_matrix(user_input)
            print("מציג את מצב הקוביה אחרי הרצף...")
            v_after_seq = M_seq @ engine.v_solved
            visualizer.draw_cube(v_after_seq, title=f"State after: {user_input}")

            # 2. חישוב הסדר (k) באמצעות ערכים עצמיים
            k = engine.analyze_spectral_structure(M_seq)
            # engine.print_full_spectral_table(M_seq)

            print(f"🔄 מחשב אימות עבור k={k}...")

            # 3. אימות: העלאת המטריצה בחזקת k ובדיקה אם חזרנו למצב הפתור
            # המרת המטריצה הדלילה למערך numpy רגיל לצורך העלאה בחזקה
            M_k = np.linalg.matrix_power(M_seq.toarray(), k)
            v_final = M_k @ engine.v_solved

            # בדיקה אם הווקטור הסופי זהה לווקטור הפתור
            is_solved = np.allclose(v_final, engine.v_solved, atol=1e-5)

            duration = time.time() - start_time

            print(f"\n📊 תוצאות עבור: {user_input}")
            print(f"   • סדר (k): {k}")
            print(f"   • סה\"כ מהלכים (L*k): {L * k}")
            print(f"   • זמן חישוב: {duration:.4f} שניות")

            if is_solved:
                print("   • אימות: ✅ המודל מדויק! בביצוע k פעמים הקוביה חוזרת לפתרון מלא.")
            else:
                print("   • אימות: ❌ נמצאה סטייה. ייתכן שהסדר גבוה יותר או שיש שגיאה באוריינטציה.")
                # הרצת ניתוח מפורט כדי לראות מה השתבש
                engine.verify_order_detailed(M_seq, k)

        except Exception as e:
            print(f"❌ שגיאה בניתוח הרצף: {e}")
            print("ודא שהשתמשת באותיות חוקיות (U, D, L, R, F, B) ובפורמט נכון.")
