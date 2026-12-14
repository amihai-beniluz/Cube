import numpy as np
import time
from cube_engine import QuantumCubeEngine
from cube_visualizer import CubeVisualizer


def run_debug_analysis(engine, sequence_str):
    """
    מבצע ניתוח מעמיק של המטריצות כדי להבין אם השגיאה במנוע או בויזואלייזר.
    """
    print(f"\n{'=' * 40}")
    print(f"🔍 דוח דיבאג עבור הרצף: {sequence_str}")
    print(f"{'=' * 40}")

    # 1. חישוב המטריצה המשולבת
    M_seq, _ = engine.get_sequence_matrix(sequence_str)
    M_dense = M_seq.toarray()

    # 2. בדיקת אורתוגונליות גלובלית (האם המנוע 'מעקם' את המרחב?)
    # מטריצת סיבוב חוקית חייבת לקיים: M * M.T = I
    ortho_check = np.allclose(M_dense @ M_dense.T, np.eye(243), atol=1e-5)
    print(f"1. בדיקת אורתוגונליות גלובלית: {'✅ תקין' if ortho_check else '❌ שגיאה במנוע (המטריצה לא אורתוגונלית)'}")

    # 3. בדיקת דטרמיננטה (האם יש שיקוף/Reflect במקום סיבוב?)
    # דטרמיננטה של מטריצת סיבוב חייבת להיות 1.0
    det = np.linalg.det(M_dense)
    print(f"2. דטרמיננטה של האופרטור: {det:.4f} ({'✅ 1.0' if np.isclose(det, 1.0) else '❌ לא 1.0'})")

    # 4. בדיקת עקביות הופכית (Inverse Consistency)
    # נבדוק אם המהלכים המבטלים (בסדר הפוך) מחזירים למצב פתור
    if sequence_str == "UL":
        inv_sequence = "L' U'"
        M_inv, _ = engine.get_sequence_matrix(inv_sequence)
        identity_check = np.allclose((M_inv @ M_seq).toarray(), np.eye(243), atol=1e-5)
        print(f"3. בדיקת ביטול (L' U' * UL == I): {'✅ תקין' if identity_check else '❌ שגיאה במנוע (חוסר עקביות)'}")

    print(f"{'=' * 40}\n")
    return M_seq


if __name__ == "__main__":
    # אתחול המערכות
    engine = QuantumCubeEngine(mode="supercube")  # בדיקות על המודל המלא (243)
    visualizer = CubeVisualizer()

    # רצף הבדיקה הבעייתי
    test_sequence = "UL"

    print("מריץ ניתוח עבור המקרה הבעייתי...")

    # הרצת הדיבאג
    M_test = run_debug_analysis(engine, test_sequence)

    # הצגה בויזואלייזר
    print("פותח ויזואלייזר... (בדוק את האוריינטציה של הפינות ב-F/L)")
    v_after = M_test @ engine.v_solved

    # הערה: הקובייה מוצגת ב-Visualizer
    visualizer.draw_cube(v_after, title=f"Debug State: {test_sequence}")

    # המשך עבודה רגילה עם קלט משתמש
    while True:
        user_input = input("\nהזן נוסחה נוספת לבדיקה (או 'exit'): ")
        if user_input.lower() == 'exit':
            break

        try:
            M_seq, L = engine.get_sequence_matrix(user_input)
            v_after_seq = M_seq @ engine.v_solved

            # בדיקת סדר (k)
            k = engine.analyze_spectral_structure(M_seq)
            print(f"סדר (k) שנמצא: {k}")

            visualizer.draw_cube(v_after_seq, title=f"State after: {user_input}")
        except Exception as e:
            print(f"❌ שגיאה: {e}")