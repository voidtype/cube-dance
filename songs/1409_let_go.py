"""Baby spiders leaving home. Grey specks climb the front posts a step a beat, and at the very top each
lets out one hair of silver light along the top rail, which lifts, waits for wind and slips away. Dots
tiptoe on the floor rail behind them. On the drop they all let go together: hundreds of slanting silver
threads, each with a bright speck hanging from its end, sail up and out through the roof on a dawn-lilac
draught, and every snare sends up a leaning line of light that crosses the whole front from floor to
roof. Then they part to left and right from the middle, cross each other, and lean with the bass. Dawn
goes from lilac to rose to peach as the song goes on. A lull has one long thread left, drifting.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Let Go - Remastered Original Mix", "artist": "TeeBee", "bpm": 175.08, "seconds": 373}
SWATCHES = {"silver": "#dfe6ff", "lilac": "#8a3cff", "rose": "#ff3f9a", "peach": "#ff8a4a", "grey": "#8f96b8"}
SIZE = 256


def _threads(rng, count):
    """A tile of slanting threads that wraps both ways: how bright, and where the spiders are."""
    line, dot = np.zeros((SIZE, SIZE), np.float32), np.zeros((SIZE, SIZE), np.float32)
    for i in range(count):
        x0, y0 = (i + rng.random()) / count * SIZE, rng.random() * SIZE
        long, lean = rng.uniform(60, 105), rng.uniform(0.45, 0.75)
        for k in range(int(long)):
            row = int(y0 + k) % SIZE
            col = (int(x0 + lean * k) + np.arange(-10, 11)) % SIZE
            line[row, col] = np.maximum(line[row, col], 0.95 - 0.65 * k / long)
            if k < 16:
                dot[row, col] = 1.0
    return line, dot


def setup(cube):
    at = Place(cube)
    front, back = at.z > 0.75, at.z < -0.75
    line, dot = _threads(cube.rng, 9)
    return {"hero": Hero("bass"), "score": Score(), "at": at, "line": line, "dot": dot, "front": front,
            "flat": np.where(front | back, at.x, np.sign(at.x) * (1 + (1 - at.z))).astype(np.float32),
            "face": np.where(front, 1.0, np.where(back, 0.07, 0.28)).astype(np.float32),
            "roof": at.y > 0.78, "floor": at.y < -0.78, "side": np.abs(at.x) > 0.78,
            "rise": 0.0, "goal": 0.0, "step": 0.0, "n": 0, "fronts": [], "lean": 1.0, "thump": 0.0,
            "fly": 0.0, "bow": 0.0, "drift": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, dt / s.span
    if f.discontinuity:
        st["fronts"].clear()
        st.update(fly=0.0, goal=0.0, step=0.0)
    alive, drive = min(1.0, 3.5 * f.energy), s.drive
    flat, y, face = st["flat"], g.y, st["face"]

    def ease(name, to, beats):
        st[name] += (to - st[name]) * (1 - np.exp(-b / beats))

    near = float(np.clip(1 - s.togo / 12, 0, 1)) if s.togo < 90 else 0.0
    out = s.since < 24 or s.storm > 0.5
    scene = int(s.scene) % 4 if out else -1
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-b / 0.5)
    if ear.beat:
        st["n"] += 1
        st["goal"] += 1.0 if drive > 0.35 else 0.5
    if s.drop:
        st["fronts"] = [[0.0, 0.0], [-0.35, 0.0], [-0.7, 0.0]]     # floor to roof, three at once
    elif ear.snap and drive > 0.4 and (out or s.opened > 32) and (not st["fronts"] or st["fronts"][-1][0] > 0.35):
        st["lean"] = -st["lean"]
        st["fronts"] = st["fronts"][-2:] + [[0.0, st["lean"]]]
    ease("step", st["goal"], 0.14)
    ease("fly", float(out), 0.05 if s.since < 3 else 2.5)
    ease("bow", (h.pitch - 0.4) * h.level, 0.4)
    st["drift"] += b
    fly = st["fly"]
    calm = float(np.clip((0.45 - drive) * 4, 0, 1)) * (1 - fly)

    # Dawn moves on with every drop and every 32 bars of one
    tone = (max(s.drops - 1, 0) + (max(int(s.scene), 0) // 4 if out else 0)) % 3
    dawn = (c["lilac"], c["rose"], c["peach"])[tone]
    other = (c["rose"], c["peach"], c["lilac"])[tone]

    # --- the draught: a glow that leans up from the floor and swells with the bass -----------
    top = -0.72 + (0.5 + 0.9 * ear.rumble) * fly + 0.10 * calm + 0.25 * drive * (1 - fly) * ear.rumble
    mist = np.clip((top + 0.22 * np.sin(1.6 * flat + 0.4 * st["drift"]) - y) * 1.8, 0, 1) * face
    rgb += dawn * (mist * alive * (0.30 + 0.22 * fly) * (1 - 0.6 * near * (1 - fly)))[:, None]

    # --- climbing, tiptoe, one hair each ---------------------------------------------------------
    wait = (1 - fly) * alive * (1 - 0.55 * near)
    if wait > 0.02:
        climb = wait * (0.35 + 0.65 * (1 - calm))
        # specks: three to a post, a step a beat, the posts taking turns
        up = (y + 1) / 2
        mine = (st["step"] / 8 + np.where(g.x > 0, 1 / 6, 0.0))
        gap = (mine - up) * 3 % 1.0                                   # 0 at a speck, growing below it
        speck = np.clip((0.24 - gap) * 30, 0, 1)
        tail = np.exp(-gap / 0.30)
        posts = st["side"] * face
        rgb += c["silver"] * (speck * posts * climb * 0.95)[:, None]
        rgb += c["grey"] * (tail * posts * climb * 0.35)[:, None]
        # the hair: it grows inwards from the top of each post, trembles, and slips off
        for sign, late in ((-1, 0.0), (1, 4.0)):
            age = (st["step"] + late) % 8
            grow = min(1.0, age / 5) * 1.05
            gone = max(0.0, age - 5.5) * 0.75
            along = 1 + g.x if sign < 0 else 1 - g.x
            hair = np.clip((along - gone) * 18, 0, 1) * np.clip((grow + gone - along) * 18, 0, 1)
            shake = 0.75 + 0.25 * np.sin(7 * along - 2 * np.pi * st["drift"])
            fade = 1 - max(0.0, age - 6.5) / 1.5
            rgb += c["silver"] * (hair * shake * st["roof"] * face * climb * fade * (0.65 + 0.35 * st["thump"]))[:, None]
        # the ones still waiting on the floor rail, up on their toes with each kick
        hop = 0.5 * (st["n"] % 2)
        toes = np.abs((flat * 3 + hop) % 1.0 - 0.5) < 0.17 + 0.10 * st["thump"] * drive
        rgb += other * (toes * st["floor"] * face * climb * drive * (0.35 + 0.55 * st["thump"]))[:, None]

    # --- everybody lets go ----------------------------------------------------------------------------
    st["rise"] += b * (0.16 + 0.16 * drive + 0.18 * st["thump"] * fly) * (1 + 0.4 * fly)
    early = float(np.clip(s.opened / 48 - 1, 0, 1)) if not s.drops else 1.0      # nobody flies at first
    many = max(fly, 0.40 * drive * early * (1 - near))
    if many > 0.03:
        if scene == 1:
            side = 1.15 - np.abs(flat)                          # out from the middle, both ways
            across = -side
        elif scene == 3:
            across = np.where(g.run % 2 == 0, flat, -flat)         # two winds, crossing
        else:
            across = flat
        lean = 0.5 * st["bow"] * y
        col = ((across * 0.42 + lean * 0.25 - 0.35 * st["rise"]) * SIZE).astype(int) % SIZE
        row = ((y * 0.40 - st["rise"]) * SIZE).astype(int) % SIZE
        thread, spider = st["line"][row, col], st["dot"][row, col]
        k = many * alive * face * (0.75 + 0.25 * st["thump"])
        rgb += (c["silver"] * 0.72 + dawn * 0.28) * (thread * k)[:, None]
        rgb += c["silver"] * (spider * k * 0.5)[:, None]

    # --- a gust on each snare: one leaning line, floor to roof -------------------------------------------
    for one in st["fronts"]:
        one[0] += b / 1.7
        if one[0] < 0:
            continue
        way = one[1]
        slope = -0.55 * np.abs(flat) if scene == 1 else 0.45 * way * flat
        place = -1.6 + 3.4 * one[0] + slope
        gap = place - y
        bar = np.clip((0.15 + 0.05 * fly - np.abs(gap)) * 22, 0, 1)
        wake = np.exp(-np.maximum(gap, 0) / 0.35) * (gap > 0)
        k = alive * face * (0.30 + 0.70 * fly) * (1 - 0.7 * near * (1 - fly))
        rgb += c["silver"] * (bar * k)[:, None]
        rgb += other * (wake * k * 0.65)[:, None]
    st["fronts"] = [one for one in st["fronts"] if one[0] < 1.4]

    # --- a lull: one long thread, drifting -----------------------------------------------------------------
    if calm > 0.02:
        mid = (st["drift"] / 24) % 1.0 * 3.4 - 1.7
        gap = np.abs(y - mid - 0.55 * g.x - 0.12 * np.sin(3 * g.x + 0.5 * st["drift"]))
        lone = np.clip((0.17 - gap) * 16, 0, 1) * face
        rgb += c["silver"] * (lone * calm * alive * (0.6 + 0.4 * h.level))[:, None]
        rgb += dawn * (np.exp(-gap / 0.35) * face * calm * alive * 0.35)[:, None]
    rgb *= s.light
