"""
הפאזלים של המחקר, כקבוצת חלקים ויוצרים בתוך המנועים הקיימים.

- 2×2×2: הפינות של הקוביה 3×3×3, מהלכים U, R, F. הפינה DBL לא זזה ומושמטת לבד.
- ⟨R,U⟩ (שלב 3): תת-החבורה של 3×3×3 שנוצרת מ-R ו-U. כל החלקים נשלחים, ומי שלא זז (או
  שהמצב שלו לא משתנה, כמו המרכזים במצב standard) מושמט לבד: נשארות 6 פינות ו-7 מקצועות.
- פירמינקס בלי קצוות: 6 המקצועות ו-4 המרכזים הציריים, מהלכים U, R, L, B. הקצוות (tips)
  מסתובבים יחד עם המרכז הצירי שלהם בכל מהלך שכבה, כך שהם לא מוסיפים מצבים, רק עמודות כפולות.
"""
from spectrum.space import StateSpace

# התפלגות המרחקים הידועה של 2×2×2 ב-half-turn metric, פינה אחת קבועה
CUBE2_KNOWN_DISTRIBUTION = [1, 9, 54, 321, 1847, 9992, 50136, 227536, 870072, 1887748, 623800, 2644]
PYRAMINX_NO_TIPS_STATES = 933120
CUBE_RU_STATES = 73483200  # גודל תת-החבורה ⟨R,U⟩ (ידוע מהספרות)


def cube2():
    from cube_engine import CubeEngine
    eng = CubeEngine(mode="standard")
    corners = [i for i in range(eng.n_cubies) if all(eng.center_normal(i))]
    return StateSpace(eng, ["U", "R", "F"], corners)


def cube_ru():
    from cube_engine import CORE_INDEX, CubeEngine
    eng = CubeEngine(mode="standard")
    return StateSpace(eng, ["R", "U"], [i for i in range(eng.n_cubies) if i != CORE_INDEX])


def pyraminx_no_tips():
    from pyraminx_engine import AXIAL_CENTERS, EDGES, PyraminxEngine
    return StateSpace(PyraminxEngine(), ["U", "R", "L", "B"], EDGES + AXIAL_CENTERS)


PUZZLES = {"cube2": cube2, "pyraminx_no_tips": pyraminx_no_tips}  # שלבים 1-2 (spectrum.run)
