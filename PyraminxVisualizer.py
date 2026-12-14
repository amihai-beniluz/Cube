import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from pyraminx_engine import VERTICES, CENTROID, PIECES, LAYERS


class PyraminxShellVisualizer:
    """
    מצייר את הפירמינקס כמו שהוא נראה באמת: 4 פאות, 9 מדבקות בכל פאה.

    איך נקבע הצבע של מדבקה: המדבקה יושבת בעמדה t, על פאה עם נורמל n.
    החלק שנמצא שם עכשיו סובב במטריצה M (הבלוק ה-t בווקטור המצב), כלומר
    כיוון מקורי u הפך ל-M·u. לכן המדבקה הזו פנתה במקור לכיוון Mᵀ·n,
    והצבע שלה הוא הצבע של הפאה שזה הנורמל שלה.
    """

    def __init__(self):
        # מבט על הפאה הקדמית (מול B), מוזז קצת ימינה כדי לראות גם את הפאה הימנית
        self.elev, self.azim = 25, 135

        # כל פאה נקראת על שם הקודקוד שמולה (הפאה התחתונה = מול U)
        self.face_colors = {'U': 'yellow', 'B': 'red', 'L': 'green', 'R': 'blue'}

        self.normals = {}
        for x, vx in VERTICES.items():
            d = vx - CENTROID
            self.normals[x] = -d / np.linalg.norm(d)

        # הגאומטריה בנויה עם y למעלה, אבל ב-matplotlib ציר z הוא למעלה.
        # סיבוב של 90° סביב x (ולא החלפת y,z, שהייתה הופכת את התמונה לתמונת מראה).
        self.to_display = np.array([[1, 0, 0],
                                    [0, 0, -1],
                                    [0, 1, 0]])

        self.stickers = self._build_stickers()

    def _piece_of(self, weights, corners):
        """לאיזה חלק שייכת מדבקה, לפי הקואורדינטות הבריצנטריות של מרכזה בפאה."""
        order = np.argsort(weights)[::-1]
        top = corners[order[0]]
        if weights[order[0]] > 0.7:  # 7/9: קצה (tip)
            return next(i for i, p in PIECES.items() if p == top)
        if weights[order[0]] > 0.5:  # 5/9: מרכז צירי של הקודקוד הזה
            return next(i for i in LAYERS[top] if len(PIECES[i]) == 3)
        pair = {top, corners[order[1]]}  # 4/9 + 4/9: מקצוע
        return next(i for i, p in PIECES.items() if set(p) == pair)

    def _build_stickers(self):
        """רשימה של (חלק, פאה, 3 נקודות) לכל 36 המדבקות."""
        stickers = []
        for face in VERTICES:
            corners = [x for x in VERTICES if x != face]
            A, B, C = (VERTICES[x] - CENTROID for x in corners)

            def P(i, j):
                return A + (B - A) * i / 3 + (C - A) * j / 3

            tris = []
            for i in range(3):
                for j in range(3 - i):
                    tris.append(((i + 1 / 3, j + 1 / 3), [P(i, j), P(i + 1, j), P(i, j + 1)]))
                    if i + j <= 1:
                        tris.append(((i + 2 / 3, j + 2 / 3),
                                     [P(i + 1, j), P(i, j + 1), P(i + 1, j + 1)]))

            for (bi, bj), pts in tris:
                weights = np.array([1 - (bi + bj) / 3, bi / 3, bj / 3])
                piece = self._piece_of(weights, corners)
                stickers.append((piece, face, np.array(pts)))
        return stickers

    def sticker_color(self, state_vector, piece, face):
        M = state_vector[piece * 9:(piece + 1) * 9].reshape((3, 3), order='F')
        original = M.T @ self.normals[face]
        best = max(self.normals, key=lambda f: original @ self.normals[f])
        if original @ self.normals[best] < 0.99:
            return 'gray'  # לא אמור לקרות: סיבוב שלא שולח פאה לפאה
        return self.face_colors[best]

    def draw(self, state_vector, title="Pyraminx"):
        fig = plt.figure(figsize=(9, 9))
        ax = fig.add_subplot(111, projection='3d')
        ax.set_axis_off()

        polys, colors = [], []
        for piece, face, pts in self.stickers:
            polys.append(pts @ self.to_display.T)
            colors.append(self.sticker_color(state_vector, piece, face))

        ax.add_collection3d(Poly3DCollection(polys, facecolors=colors,
                                             edgecolors='black', linewidths=2.5))

        # צירים שווים סביב מרכז הפירמידה, כדי שלא תימתח
        r = 0.45
        ax.set_xlim(-r, r)
        ax.set_ylim(-r, r)
        ax.set_zlim(-r, r)
        ax.set_box_aspect((1, 1, 1))

        ax.view_init(elev=self.elev, azim=self.azim)
        plt.title(title)
        plt.show()
