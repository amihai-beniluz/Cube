import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

class CubeVisualizer:
    def __init__(self):
        # מיפוי חוקי באוקטן החיובי: X+=אדום, Y+=ירוק, Z+=לבן
        self.face_colors = {
            'z+': 'white', 'z-': 'yellow',
            'y+': 'red', 'y-': 'orange',
            'x+': 'green', 'x-': 'blue'

        }
        self.is_dragging = False
        self.last_mouse_pos = None
        self.elev = 30
        self.azim = 45  # זווית שמראה את הפינה החיובית (R, F, U)
        self.state_vector = None

    def draw_cube(self, state_vector, title="Rubik's Cube"):
        self.state_vector = state_vector
        self.fig = plt.figure(figsize=(10, 10))
        self.ax = self.fig.add_subplot(111, projection='3d')
        self._render_scene(title)

        self.fig.canvas.mpl_connect('button_press_event', self._on_press)
        self.fig.canvas.mpl_connect('button_release_event', self._on_release)
        self.fig.canvas.mpl_connect('motion_notify_event', self._on_motion)
        plt.show()

    def _render_scene(self, title=None):
        self.ax.clear()
        if title: self.ax.set_title(title + "\n(Click and drag to rotate)")
        self.ax.set_xlim(-0.5, 2.5); self.ax.set_ylim(-0.5, 2.5); self.ax.set_zlim(-0.5, 2.5)
        self.ax.set_xticks([]); self.ax.set_yticks([]); self.ax.set_zticks([])

        for i in range(27):
            cx, cy, cz = i // 9, (i % 9) // 3, i % 3 # תואם order='F'
            rot_mat = self.state_vector[i * 9: (i + 1) * 9].reshape((3, 3), order='F')
            self._draw_cubie(cx, cy, cz, rot_mat)

        self.ax.view_init(elev=self.elev, azim=self.azim)
        self.fig.canvas.draw_idle()

    def _draw_cubie(self, cx, cy, cz, rot_mat):
        d = 0.40  # חצי רוחב הקובייה

        # הגדרת הפאות המקוריות והצבעים הקבועים שלהן
        base_faces = {
            'x+': ([1, 0, 0], self.face_colors['x+']),
            'x-': ([-1, 0, 0], self.face_colors['x-']),
            'y+': ([0, 1, 0], self.face_colors['y+']),
            'y-': ([0, -1, 0], self.face_colors['y-']),
            'z+': ([0, 0, 1], self.face_colors['z+']),
            'z-': ([0, 0, -1], self.face_colors['z-'])
        }

        for face_id, (n, color) in base_faces.items():
            # 1. יצירת גיאומטריה מקומית (סביב ראשית הצירים של הקובייה הקטנה)
            if abs(n[0]) > 0:
                yy, zz = np.meshgrid([-d, d], [-d, d])
                xx = np.full_like(yy, n[0] * d)
            elif abs(n[1]) > 0:
                xx, zz = np.meshgrid([-d, d], [-d, d])
                yy = np.full_like(xx, n[1] * d)
            else:
                xx, yy = np.meshgrid([-d, d], [-d, d])
                zz = np.full_like(xx, n[2] * d)

            local_verts = np.stack([xx.flatten(), yy.flatten(), zz.flatten()], axis=1)

            # 2. סיבוב פיזי של הקודקודים בכפל משמאל (Standard Left-multiplication)
            # הפעולה (rot_mat @ local_verts.T).T שקולה למתמטיקה של המנוע: R * v
            rotated_verts = (rot_mat @ local_verts.T).T

            # 3. הזזה למיקום הסופי של הקובייה הקטנה במרחב
            final_verts = rotated_verts + np.array([cx, cy, cz])

            v = [tuple(row) for row in final_verts]
            # סדר הקודקודים (0, 1, 3, 2) מבטיח ציור של מרובע תקין מ-Meshgrid
            verts_ordered = [[v[0], v[1], v[3], v[2]]]

            self.ax.add_collection3d(Poly3DCollection(verts_ordered,
                                                      facecolors=color, edgecolors='black', linewidths=1))

    def _on_press(self, event):
        if event.inaxes == self.ax:
            self.is_dragging = True
            self.last_mouse_pos = (event.x, event.y)

    def _on_release(self, event): self.is_dragging = False

    def _on_motion(self, event):
        if self.is_dragging and event.inaxes == self.ax:
            dx, dy = event.x - self.last_mouse_pos[0], event.y - self.last_mouse_pos[1]
            mul = -1 if 90 < (self.elev % 360) < 270 else 1
            self.azim -= dx * 0.5 * mul
            self.elev -= dy * 0.5
            self.last_mouse_pos = (event.x, event.y)
            self._render_scene()