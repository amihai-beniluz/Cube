import os
import sys

# בלי חלונות: חייב להיקבע לפני ש-matplotlib נטען (cube_engine מייבא את cube_visualizer)
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
