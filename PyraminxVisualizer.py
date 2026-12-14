import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# שוחזר מתוך __pycache__/PyraminxVisualizer.cpython-313.pyc (ההערות המקוריות לא נשמרו ב-bytecode)
class PyraminxShellVisualizer:
    def __init__(self):
        self.elev, self.azim = 20, 45

        self.centers = self._init_pyraminx_centers()

        self.face_colors = {'U': 'blue', 'L': 'green', 'R': 'red', 'B': 'yellow'}

    def _init_pyraminx_centers(self):
        # קודקודי הטטרהדרון
        h = np.sqrt(2 / 3)
        v = {
            'Top': np.array([0, h, 0]),
            'Left': np.array([-0.5, 0, -np.sqrt(3) / 6]),
            'Right': np.array([0.5, 0, -np.sqrt(3) / 6]),
            'Back': np.array([0, 0, np.sqrt(3) / 3])
        }

        # מרכז כל אחד מ-15 החלקים: קודקודים, אמצעי מקצועות, מרכזי פאות, וחלק פנימי (9)
        c = {
            4: v['Top'], 0: v['Right'], 8: v['Left'], 14: v['Back'],
            2: (v['Top'] + v['Right']) / 2,
            7: (v['Top'] + v['Left']) / 2,
            3: (v['Top'] + v['Back']) / 2,
            1: (v['Right'] + v['Back']) / 2,
            6: (v['Left'] + v['Back']) / 2,
            5: (v['Right'] + v['Left']) / 2,
            11: (v['Top'] + v['Right'] + v['Back']) / 3,
            10: (v['Right'] + v['Back'] + v['Left']) / 3,
            12: (v['Left'] + v['Back'] + v['Top']) / 3,
            13: (v['Top'] + v['Left'] + v['Right']) / 3,
            9: np.array([0, h / 4, 0])
        }
        return c

    def draw(self, state_vector, title="Pyraminx"):
        fig = plt.figure(figsize=(9, 9))
        ax = fig.add_subplot(111, projection='3d')
        ax.set_axis_off()

        # ציור סמן לכל חלק, חוץ מהחלק הפנימי (9)
        for i in range(15):
            if i == 9:
                continue

            rot_mat = state_vector[i * 9:(i + 1) * 9].reshape((3, 3), order='F')
            center = self.centers[i]

            self._draw_marker(ax, center, rot_mat, i)

        ax.view_init(elev=self.elev, azim=self.azim)
        plt.title(title)
        plt.show()

    def _draw_marker(self, ax, center, rot_mat, idx):
        # משולש קטן שמראה את האוריינטציה של החלק
        s = 0.15

        p = np.array([[0, s, 0], [s, -s / 2, 0], [-s, -s / 2, 0]])

        p_rot = (rot_mat @ p.T).T + center

        poly = Poly3DCollection([p_rot], facecolors='cyan', edgecolors='black', alpha=0.9)
        ax.add_collection3d(poly)
