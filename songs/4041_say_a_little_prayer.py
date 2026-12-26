"""Two hands put together before the coffee's on.

A palm of warm rose stands at the crowd's left and one of apricot at the right, each cut into fingers. Every
sung syllable brings them a little nearer the middle, and the strip between them gets thinner and brighter until
it is one thread of white gold. The backing singers tap five lilac fingertips along the top edges, a new five
each time. Before the big chorus the hands close and dim to that thread alone. Then the palms fly open, blushes
run back along the cube's sides with each kick, and the thread stays, swaying from front post to front post and
lighting each one floor to roof. The second time there are two threads, and they cross.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "I Say a Little Prayer", "artist": "Aretha Franklin", "bpm": 133.33, "seconds": 215}
SWATCHES = {"rose": "#ff3a66", "apricot": "#ff8a2a", "lilac": "#a877ff", "gold": "#ffe6a8", "dusk": "#3a0c22"}


def setup(cube):
    at = Place(cube)
    front = np.clip((at.z - 0.35) / 0.4, 0, 1)
    back = np.clip((-at.z - 0.72) / 0.1, 0, 1)
    slots = np.abs((at.up * 4) % 1.0 - 0.5) < 0.40  # four fingers with dark between them
    return {"hero": Hero("voice", 300, 1150), "score": Score(), "at": at,
            "front": front.astype(np.float32), "back": back.astype(np.float32),
            "fingers": np.where(slots, 1.0, 0.12).astype(np.float32),
            "side": (np.abs(at.x) > 0.86) & (np.abs(at.y) > 0.8), "roof": at.y > 0.86,
            "gap": 0.95, "shut": 0.0, "open": 0.0, "sway": 0.0, "lean": 0.0, "tap": 0.0, "hand": 0,
            "blush": 9.0, "fast": 0.0, "slow": 0.0, "push": 0.0}


def plate(d, half, soft=0.05):
    return np.clip(0.5 + (half - np.abs(d)) / soft, 0, 1)


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(gap=0.95, shut=0.0, open=0.0, tap=0.0, blush=9.0, fast=f.energy, slow=f.energy)

    def ease(name, to, up, down=None):  # in beats
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    # Her choruses are simply louder than her verses, so listen for that as well as the deck's word
    ease("fast", f.energy, 3.0)
    ease("slow", f.energy, 50.0)
    louder = np.clip((st["fast"] / (st["slow"] + 0.02) - 1.06) / 0.14, 0, 1) * (s.drive > 0.5) * (s.opened > 40)
    nearly = float(np.clip(1 - s.togo / 8, 0, 1))
    chorus = s.storm if s.drops and s.storm > 0.6 else 0.0
    if s.drop:
        st["open"], st["blush"], st["sway"], st["gap"] = 1.0, 0.0, 0.0, 0.95
    ease("open", max(louder, chorus) * (nearly == 0), 1.2, 4.0)
    wide = st["open"]

    # --- the hands come together, a syllable at a time
    if h.note:
        st["gap"] -= 0.035
    st["gap"] -= 0.010 * beats * h.level
    if st["gap"] < 0.07:
        st["gap"] = 0.07
        st["shut"] += beats
        if st["shut"] > 5:  # amen: they part again
            st["shut"] = -4.0
    if st["shut"] < 0:
        st["shut"] = min(0.0, st["shut"] + beats)
        st["gap"] += (0.97 - st["gap"]) * (1 - np.exp(-beats / 1.2))
    clap = 0.42 + 0.30 * abs(np.sin(np.pi * st["sway"] * 4))  # open, but clapping: once every two beats
    gap = st["gap"] + (clap - st["gap"]) * wide
    gap = gap + (0.07 - gap) * nearly
    st["push"] = 1.0 if ear.beat else st["push"] * np.exp(-beats / 0.4)
    st["lean"] += beats / 32
    lean = 0.16 * np.sin(2 * np.pi * st["lean"]) * (1 - nearly)
    x = g.x + lean * g.y * (1 - wide)

    reach = st["front"] + 0.35 * wide * st["back"]  # the hands reach right through only in a chorus
    hold = (1 - 0.88 * nearly) * alive
    near = gap + 0.07 * st["push"] * s.drive * (1 - nearly)
    for sign, name in ((-1, "rose"), (1, "apricot")):
        far = sign * x - near  # distance outside the palm's face
        palm = plate(far - 0.21 - 0.12 * wide, 0.21 + 0.12 * wide)
        sleeve = np.clip(far / 0.05, 0, 1) * (1 - palm)
        heel = 0.16 + 0.26 * ear.rumble * (1 - g.up)
        lit = (palm * (0.62 + 0.38 * st["push"] * s.drive) + sleeve * heel) * reach * st["fingers"]
        rgb += c[name] * (lit * hold)[:, None]

    # --- blushes run from the hands to the back along the sides, one for each kick
    st["blush"] = 0.0 if ear.beat else st["blush"] + beats
    if wide > 0.05:
        run = plate((1 - g.z) / 2 - 1.15 * st["blush"], 0.20) * st["side"]
        tone = np.where((g.x < 0)[:, None], c["rose"], c["apricot"])
        rgb += tone * (run * wide * alive * 1.1)[:, None]
    rgb += c["dusk"] * (0.35 * alive * (1 - nearly) * g.up)[:, None]

    # --- the backing singers: five fingertips on the top edges, always answering
    if ear.snap:
        st["tap"], st["hand"] = 1.0, st["hand"] + 1
    st["tap"] *= np.exp(-beats / 0.55)
    if st["tap"] > 0.03:
        shift = (st["hand"] * 0.37) % 1.0
        line = np.where(np.abs(g.z) > 0.86, g.x, g.z)
        tips = plate(((line * 2.5 + shift) % 1.0 - 0.5) / 2.5, 0.085, 0.03) * st["roof"]
        rgb *= (1 - 0.8 * tips * st["tap"])[:, None]
        rgb += c["lilac"] * (tips * st["tap"] * alive * (0.55 + 0.45 * s.drive) * (1 - nearly))[:, None]
    rgb *= s.light

    # --- the thread: what's left between the hands, and then her
    sung = 0.45 + 0.55 * h.level
    tight = float(np.clip(1.1 - gap, 0, 1)) ** 3 * (1 - wide)
    strip = plate(x, max(0.055, gap - 0.03)) * reach
    rgb += c["gold"] * (strip * tight * sung * alive * s.hero_light)[:, None]
    if wide > 0.02:
        st["sway"] += beats / 8
        swing = float(np.clip(1.3 * np.sin(2 * np.pi * st["sway"]), -0.97, 0.97))
        size = 0.09 + 0.07 * h.level
        thread = plate(g.x - swing, size)
        if s.drops >= 2:
            thread = np.maximum(thread, plate(g.x + swing, size))
        thread = thread * reach * wide
        rgb *= (1 - 0.85 * thread)[:, None]
        rgb += c["gold"] * (thread * (0.7 + 0.3 * h.level) * alive * s.hero_light)[:, None]
