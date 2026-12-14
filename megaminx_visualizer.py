import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from megaminx_engine import FACE_NORMALS, FACES, PIECES, CORNERS, corner_vertex


class MegaminxVisualizer:
    """
    מצייר את המגהמינקס: 12 פאות מחומשות, 11 מדבקות בכל פאה
    (מרכז מחומש, 5 מקצועות, 5 פינות בצורת מעוין).

    הצבע של מדבקה נקבע כמו בפירמינקס: המדבקה יושבת במשבצת t, על פאה עם נורמל n.
    החלק שנמצא שם מסובב במטריצה M (הבלוק ה-t בווקטור המצב המלא), ולכן המדבקה
    פנתה במקור לכיוון Mᵀ·n, והצבע שלה הוא הצבע של הפאה שזה הנורמל שלה.
    """

    # היחס בין צלע המעוין של פינה לצלע הפאה (קובע את עומק החיתוכים)
    CUT_RATIO = 0.3

    def __init__(self):
        self.elev, self.azim = 30, -75  # מבט מלפנים ומעט מימין, כדי לראות את U, F ו-R

        self.face_colors = {
            'U': 'white', 'F': 'green', 'R': 'red', 'BR': 'blue', 'BL': 'gold', 'L': 'purple',
            'D': 'lightgray', 'B': 'lightgreen', 'DBL': 'orange', 'DL': 'lightskyblue',
            'DR': 'khaki', 'DBR': 'pink',
        }
        self.stickers = self._build_stickers()

    def _build_stickers(self):
        """רשימה של (חלק, פאה, נקודות המצולע) לכל 132 המדבקות."""
        stickers = []
        for face, n in FACE_NORMALS.items():
            # הקודקודים של הפאה, ממוינים לפי זווית סביב הנורמל
            corners = [i for i in CORNERS if face in PIECES[i]]
            verts = {i: corner_vertex(PIECES[i]) for i in corners}
            center = n  # מרכז הפאה (רדיוס פנימי 1)
            e1 = verts[corners[0]] - center
            e2 = np.cross(n, e1)
            corners.sort(key=lambda i: np.arctan2((verts[i] - center) @ e2, (verts[i] - center) @ e1))

            V = [verts[i] for i in corners]
            side = np.linalg.norm(V[1] - V[0])
            s = self.CUT_RATIO * side

            def toward(a, b):
                return a + s * (b - a) / np.linalg.norm(b - a)

            inner = []  # קודקודי המחומש הפנימי (המרכז)
            for k in range(5):
                prev, cur, nxt = V[k - 1], V[k], V[(k + 1) % 5]
                inner.append(cur + s * (nxt - cur) / side + s * (prev - cur) / side)

            stickers.append((FACES.index(face), face, np.array(inner)))  # מרכז: אינדקס = מספר הפאה
            for k in range(5):
                prev, cur, nxt = V[k - 1], V[k], V[(k + 1) % 5]
                # פינה: מעוין בקודקוד
                stickers.append((corners[k], face,
                                 np.array([cur, toward(cur, nxt), inner[k], toward(cur, prev)])))
                # מקצוע: בין שתי הפינות של הצלע k -> k+1
                edge_faces = set(PIECES[corners[k]]) & set(PIECES[corners[(k + 1) % 5]])
                edge = next(i for i, p in PIECES.items() if set(p) == edge_faces)
                stickers.append((edge, face, np.array([toward(cur, nxt), toward(nxt, cur),
                                                        inner[(k + 1) % 5], inner[k]])))
        return stickers

    def sticker_color(self, state_vector, piece, face):
        M = state_vector[piece * 9:(piece + 1) * 9].reshape((3, 3), order='F')
        original = M.T @ FACE_NORMALS[face]
        best = max(FACE_NORMALS, key=lambda f: original @ FACE_NORMALS[f])
        if original @ FACE_NORMALS[best] < 0.99:
            return 'black'  # לא אמור לקרות: סיבוב שלא שולח פאה לפאה
        return self.face_colors[best]

    def draw(self, state_vector, title="Megaminx"):
        """state_vector: וקטור המצב המלא (558). במצב standard: engine.to_full_state(v)."""
        fig = plt.figure(figsize=(9, 9))
        ax = fig.add_subplot(111, projection='3d')
        ax.set_axis_off()

        polys = [pts for _, _, pts in self.stickers]
        colors = [self.sticker_color(state_vector, piece, face) for piece, face, _ in self.stickers]
        ax.add_collection3d(Poly3DCollection(polys, facecolors=colors, edgecolors='black', linewidths=1.5))

        r = 1.1
        ax.set_xlim(-r, r)
        ax.set_ylim(-r, r)
        ax.set_zlim(-r, r)
        ax.set_box_aspect((1, 1, 1))

        ax.view_init(elev=self.elev, azim=self.azim)
        plt.title(title + "\n(Click and drag to rotate)")
        plt.show()
