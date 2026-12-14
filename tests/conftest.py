import os
import sys

# בלי חלונות: חייב להיקבע לפני ש-matplotlib נטען (engine מייבא את visualizer)
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
