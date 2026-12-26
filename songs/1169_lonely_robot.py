"""A film robot left in the props store, facing the crowd. The floor of the front face is his square tin chest with
relays clicking across it, one round amber eye sits on the front of the roof, and a stiff steel arm practises its wave
round the right side: lift, tilt, left, right, lower, one pose a beat. Every bleep makes the eye blink wide and look
somewhere else. A dark red stuffed bear sits against the left post and doesn't move.
In the breakdown somebody's torch passes down the corridor; the eye brightens as it nears, then doesn't.
At the drop a door swings open and a wedge of yellow light crosses the floor, and he does all his old scenes: a red
death ray out of the eye, a stiff walk on four tin legs, a tragic ending toppling over in clunks, then the lot at once.
In the second drop the scenes come in another order and the bear gets up and dances, its pink nose meeting the eye."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "The Lonely Robot", "artist": "Billy Kenny/Walker & Royce", "bpm": 126.0, "seconds": 358}
SWATCHES = {"tin": "#5f86a8", "steel": "#d8ecff", "amber": "#ff9500", "ray": "#ff0a12", "bear": "#a01c08",
            "door": "#ffe88a", "stage": "#6a2cff", "nose": "#ff3aa0"}
WAVE = (0.02, 0.10, 0.17, 0.07, 0.16, 0.08, 0.02, -0.07)  # where the arm points, in turns from straight right
LOOK = (0.0, -0.45, 0.4, 0.0, 0.5, -0.3, 0.2, -0.55)
PLAYS = ((0, 1, 2, 3), (2, 3, 1, 0))  # ray, walk, tragedy, everything


def setup(cube):
    g = Place(cube)
    front = g.z > 0.6
    hinge = np.arctan2(g.z + 1.0, 1.0 - g.x) / (np.pi / 2)  # 0 along the back wall, 1 along the right side
    return {"hero": Hero("lead", 300, 1300), "score": Score(), "at": g, "front": front,
            "roof": front & (g.y > 0.72), "chest": front & (g.y < -0.72), "turn": np.arctan2(g.y, g.x) / TAU,
            "hinge": 1 - hinge, "floor": g.y < -0.72, "leg": (np.abs(g.x) > 0.72) & (np.abs(g.z) > 0.72),
            "pair": g.x * g.z > 0, "left": (g.x < -0.72) & front, "ship": (g.z < -0.6) & (g.x > 0.6),
            "panel": np.floor((g.x + 1) * 3.999).astype(int), "fur": g.grain > 0.35,
            "tick": 0, "tb": 0.0, "arm": 0.0, "look": 0, "eye": 0.0, "wide": 0.0, "sweep": 0.0, "torch": 0.0, "fell": 0.0,
            "jump": 0.0, "bow": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(torch=0.0, fell=0.0, tb=0.0)
    alive = min(1.0, 4 * f.energy)

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    def paint(mask, colour, much):
        if much > 0.01:
            rgb[mask] += much * c[colour]

    # He moves once a beat, then stands dead still
    st["tb"] += beats
    if ear.beat and st["tb"] > 0.6 or st["tb"] > 1.5:
        st["tick"] += 1
        st["tb"] = 0.0
    tick = st["tick"]
    storm = float(np.clip(1.6 * max(s.storm, s.drive) - 0.3, 0, 1)) if s.drops else 0.0
    second = s.drops >= 2
    hold = float(np.clip(s.togo / 16, 0.15, 1)) if s.togo < 16 else 1.0  # shrinks back before a drop
    busy = s.drive * hold
    play = PLAYS[1 if second else 0][s.scene % 4] if storm > 0.4 else -1
    ray, walk, fall = play in (0, 3), play in (1, 3), play == 2
    kick, snare = ear.thump, ear.crack

    # --- the store: chest, bear, half a spaceship ---------------------------------
    corner = st["chest"] & g.corner
    paint(corner, "tin", alive * (0.45 + 0.35 * kick * busy))
    click = st["panel"] % 4 == (tick * 3) % 4
    other = st["panel"] % 4 == (tick * 3 + 2) % 4
    rail = st["chest"] & ~g.corner
    paint(rail & (click | other & (busy > 0.5)), "tin", alive * (0.7 + 0.3 * kick))
    dance = storm if second else 0.0
    if ear.kick:
        st["jump"] = 1.0
    st["jump"] *= np.exp(-beats / 0.45)
    foot = -0.72 + 0.75 * dance * st["jump"]
    bear = st["left"] & (g.y > foot) & (g.y < foot + 0.75 + 0.1 * kick * busy) & st["fur"]
    if not walk or second:
        paint(bear, "bear", alive * (0.65 + 0.35 * dance))
    paint(st["ship"] & (np.floor(g.y * 6 + tick) % 4 == 0), "stage", alive * busy * (0.6 + 0.4 * snare))

    # --- a torch goes by in the corridor --------------------------------------------
    near = 0.0
    if s.drive < 0.45 and s.calm > 4:
        st["torch"] = (st["torch"] + beats / 16) % 1.0
        there = st["torch"] * 3.6 - 1.8
        paint(np.abs(g.x - there) < 0.16, "door", 0.65 * alive)
        near = float(np.exp(-(there / 0.6) ** 2))
    else:
        st["torch"] = 0.0

    # --- the door, by mistake ----------------------------------------------------------
    if storm > 0.05:
        opening = min(1.0, s.since / 2.0)
        fade = max(0.0, 1 - s.since / 14)
        paint(st["floor"] & (st["hinge"] < opening), "door", 0.75 * fade * storm)
        paint(st["ship"] & g.post, "door", 0.5 * fade * storm)

    # --- his scenes -------------------------------------------------------------------------
    legs = 1.0 if walk else 0.0 if storm > 0.4 else 0.8 * (busy > 0.5)
    if legs:
        step = 1 - np.exp(-st["tb"] / 0.10)
        a = step if tick % 2 else 1 - step
        reach = 0.95 if walk else 0.75
        high = -0.75 + reach * np.where(st["pair"], 0.25 + 1.1 * a, 0.25 + 1.1 * (1 - a))
        leg = st["leg"] & (g.y > high - 0.55) & (g.y < high)
        paint(leg, "tin", legs * hold * (0.75 + 0.25 * kick))
        paint(leg & (g.y > high - 0.14), "steel", 0.6 * legs * hold)
    if ray:
        st["sweep"] += beats / 8
        swing = 1.25 * (4 * abs(st["sweep"] % 1 - 0.5) - 1)
        aim = np.arctan2(g.x - st["eye"], 1.05 - g.y)
        size = 0.13 + 0.12 * kick
        beam = (np.abs(aim - swing) < size) | (np.abs(aim + swing) < size)
        paint(beam & (g.y < 0.9), "ray", storm * (0.75 + 0.25 * snare))
    if fall:
        # Topples about the bottom left corner in eight clunks, then is stood up again
        k = tick % 16
        ease("fell", (min(k, 8) if k < 10 else 16 - k) / 8, 0.10)
        a = st["fell"] * np.pi / 2
        off = (g.x + 0.9) * np.cos(a) - (g.y + 0.9) * np.sin(a)
        paint(np.abs(off) < 0.21 + 0.10 * kick, "stage", storm)
        paint(np.abs(off - 0.30) < 0.06, "steel", 0.7 * storm)

    # --- the wave --------------------------------------------------------------------------------
    pose = WAVE[tick % 8] + 0.015 * np.sin(9 * st["tb"]) * np.exp(-4 * st["tb"])
    ease("arm", pose, 0.09)
    arm = st["front"] & (np.abs(st["turn"] - st["arm"]) < 0.055)
    if storm > 0.4 or busy > 0.6 and s.opened > 32:  # in the act he has two
        arm |= st["front"] & (np.abs((st["turn"] - 0.5 + st["arm"] + 0.5) % 1 - 0.5) < 0.055)
    lit = alive * (0.55 + 0.35 * snare * busy) * (0.45 + 0.55 * hold)
    rgb[arm] = rgb[arm] * (1 - lit) + lit * c["steel"]

    rgb *= (1 - 0.3 * h.shine) * s.light

    # --- the eye, last to go out ----------------------------------------------------------------------
    if h.note:
        st["look"] += 1
        st["wide"] = 1.0
    st["wide"] *= np.exp(-beats / 0.6)
    ease("eye", LOOK[st["look"] % 8], 0.10)
    r = 0.17 + 0.16 * st["wide"] + 0.12 * near + 0.08 * storm
    k = min(1.0, alive * (0.6 + 0.4 * max(h.level, st["wide"], near))) * s.hero_light
    gap = np.abs(g.x - st["eye"])
    eye, lid = st["roof"] & (gap < r), st["roof"] & (gap >= r) & (gap < r + 0.10)
    rgb[lid] *= 1 - k
    rgb[eye] = rgb[eye] * (1 - k) + k * c["amber"]
    if second and storm > 0.3:
        nose = st["roof"] & (np.abs(g.x + st["eye"] * 1.1 + 0.35 * np.cos(TAU * (tick % 8) / 8)) < 0.14)
        rgb[nose] = rgb[nose] * (1 - storm) + storm * c["nose"]
