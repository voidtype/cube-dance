"""A thin moon lying on its back, grinning. One bone-white curve hangs between the two front posts in tar black, too
wide, and its ends twitch up the posts on the stabs. The drop opens it: there are steel teeth inside, two jaws of them
that slam shut and tear open through the whole frame, upright, then sideways, then grinding on a slant, then grins
running up every face. Before each drop it shuts its mouth and is only a sweet little curve again.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "That Smile", "artist": "Current Value", "bpm": 177, "seconds": 306}
SWATCHES = {"bone": "#ffe6b8", "steel": "#9cc4ff", "gum": "#e00a24"}
KNOBS = {"grin": Knob(1.0, 0.5, 1.5), "gums": Knob(1.0, 0, 1.5)}
PADS = {"bite": Pad("fire", "gum")}
TOOTH = 0.26  # metres


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    wide = np.maximum(np.abs(x), np.abs(z))
    q = np.where(z >= wide, 0, np.where(x >= wide, 1, np.where(-z >= wide, 2, 3)))
    u = np.choose(q, (x, -z, -x, z)) + 2.6 * q  # metres going round
    front, back, flank = z > 1.0, z < -1.0, np.abs(z) <= 1.0
    # How far along the grin each light is: from the middle of the bottom rail, out to the post and up it.
    run = np.where(flank, np.abs(z), np.abs(x)) + np.where(cube.rails & (y < 0), 0, y + 1.3)
    run = np.where(cube.rails & (y > 0), 5.2 - np.where(flank, np.abs(z), np.abs(x)), run)
    edge = np.where(flank, np.abs(y), np.minimum(np.abs(np.abs(x) - 1.2), np.abs(np.abs(y) - 1.2)))
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "x": x, "y": y, "u": u.astype(np.float32),
            "front": front.astype(np.float32), "rest": (back * 0.75 + flank * 0.6).astype(np.float32),
            "run": run.astype(np.float32), "edge": edge.astype(np.float32), "left": x < 0,
            "wide": 1.4, "twitch": np.zeros(2), "side": 0, "gap": 0.0, "count": 0, "open": 0.0, "slide": 0.0,
            "tilt": 0.0, "roar": 0.0, "hop": 0.0, "all": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st.update(open=0.0, gap=0.0, roar=0.0, hop=0.0)
        st["twitch"][:] = 0
    step = 0.0 if f.freeze else f.dt / s.span

    def ease(name, goal, beats):
        st[name] += (goal - st[name]) * (1 - np.exp(-step / beats))
        return st[name]

    sweet = s.togo < 16 and s.since > 24  # just before a drop: butter wouldn't melt
    beat = s.drive > 0.45
    hungry = s.drops > 0 and (beat or s.since < 16) and not sweet
    if s.drop or f.pad["bite"].pressed:
        st["open"], st["count"], st["roar"], st["gap"] = 1.0, 1, 1.0, 1.05
        hungry = True
    elif ear.beat:
        st["count"] += 1
        st["hop"] = 1.0
        if st["count"] % 2:
            st["roar"] = 1.0
    st["hop"] *= np.exp(-step / 0.5)
    st["roar"] *= np.exp(-step / 0.55)
    opened = ease("open", float(hungry), 0.12 if hungry else 0.8)
    scene = s.scene % 4
    y, run = st["y"], st["run"]

    # --- the jaws: shut on one beat, torn open on the next ---------------------------------
    grin = hungry and scene == 3
    if opened > 0.02 and not grin:
        gap = ease("gap", 1.05 if st["count"] % 2 else 0.0, 0.13)
        st["slide"] += step * (0.5 if scene == 2 else 0.0)
        lean = ease("tilt", (0.0, 0.0, 0.45 if st["count"] % 4 < 2 else -0.45, 0.0)[scene], 0.3)
        if scene == 1:  # sideways: it bites in from both posts at once
            a, u = st["x"], y / TOOTH
        else:
            a, u = y + lean * st["x"], st["u"] / TOOTH
        up = a > 0
        bent = np.where(up, u + st["slide"], u - st["slide"] + 0.5) % 1.0
        point = np.abs(bent - 0.5) * 2  # 0 at the tip of a tooth, 1 between two
        deep = np.abs(a) - gap - 0.22 * point + 0.08  # metres into the jaw from its biting edge
        tooth = (deep > 0) & (deep < 0.85) & (point < 0.62)
        gum = (deep > 0) & (point >= 0.62) & (deep < 0.85)
        shine = (1.0 - 0.45 * np.clip(deep / 0.85, 0, 1)) * (0.65 + 0.35 * st["hop"])
        rgb += c["steel"] * (tooth * shine * opened)[:, None]
        rgb += c["gum"] * (gum * (0.10 + 0.75 * st["roar"]) * opened * f.knob["gums"])[:, None]
        lip = (deep > -0.07) & (deep <= 0.03)
        rgb += c["bone"] * (lip * 0.9 * opened)[:, None]

    # --- the smile ---------------------------------------------------------------------------
    if h.note:
        st["side"] = 1 - st["side"]
        st["twitch"][st["side"]] = 1.0
    st["twitch"] *= np.exp(-step / 0.45)
    if sweet:
        goal = 0.75
    elif grin:
        goal = 2.6 + (1.7 if st["count"] % 2 else 0.0)
    else:
        goal = 2.1 + (0.8 if beat and st["count"] % 2 else 0.0)
    ease("wide", goal * f.knob["grin"], 0.16 if not sweet else 2.0)
    pull = st["twitch"][st["left"].astype(int)] * (0.15 if sweet else 0.6)
    tip = st["wide"] + pull - run  # metres from the end of the curve
    curve = np.clip(tip / 0.05, 0, 1) * np.where(tip < 0.35, st["edge"] < 0.09, True)  # it thins to a point
    faces = ease("all", 1.0 if (beat or grin) and not sweet else 0.0, 0.5)
    where = st["front"] + st["rest"] * faces
    lips = 1.0 if grin else 1 - opened
    if lips > 0.02:
        teeth = 1.0
        if grin:  # by now you can see them through it
            seam = (run / TOOTH + 0.5) % 1.0
            teeth = np.where(seam < 0.62, 1.0, 0.0)
            rgb += c["gum"] * (curve * where * (seam >= 0.62) * (0.15 + 0.7 * st["roar"]))[:, None]
        level = (0.5 if sweet else 0.62) + 0.3 * h.level * (not sweet)
        rgb += (c["steel"] * 0.5 + c["bone"] * 0.5 if grin else c["bone"]) * (curve * where * teeth * level * lips)[:, None]
        glint = np.abs(tip - 0.10) < 0.10
        rgb += c["bone"] * (glint * where * lips * st["twitch"][st["left"].astype(int)])[:, None]
    rgb *= max(s.light, 0.35 * s.hero_light) * min(1.0, 4 * f.energy)
    f.light("bite", c["gum"], 0.3 + 0.7 * st["roar"])
