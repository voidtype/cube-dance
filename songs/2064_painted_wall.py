"""A body painted to vanish into a wall. Broken triangles of clay, mustard and olive cover the front, and you only
know somebody's there when a breath slides a shoulder or a hip out of line. Each plucked note lights one triangle
cream. At the drop the figure walks off and leaves a person-shaped hole, black with a cream edge, that dances on in
the pattern: arms on the posts, head on the roof, feet on the floor, a new pose on every kick. Later there are two
holes, who turn away from each other."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Somebody (2024) (feat. Kimbra & Sante Sansone)", "artist": "Gotye, FISHER, Chris Lake", "bpm": 130.0,
        "seconds": 153}
SWATCHES = {"clay": "#d8431c", "mustard": "#f2a20c", "olive": "#5c8a12", "cream": "#ffeeca", "plaster": "#7a4a2a"}
# where the hands, feet (close together) and head cross the frame, as angles from straight up: left hand, right hand, left foot,
# right foot, head
POSES = np.array([[-1.25, 1.25, -2.98, 2.98, 0.0], [-0.8, 2.0, -2.75, -3.05, 0.25], [-2.0, 0.8, 3.05, 2.75, -0.25],
                  [-0.85, 0.85, -2.98, 2.98, 0.0], [-1.95, 1.95, -2.98, 2.98, 0.0], [-0.95, 1.65, 3.0, 2.7, -0.3],
                  [-1.65, 0.95, -2.7, -3.0, 0.3]])
WIDE = np.array([0.20, 0.20, 0.17, 0.17, 0.23])


def setup(cube):
    g = Place(cube)
    ang = np.arctan2(g.x, g.y)
    # unrolled along the frame: one way round it, the other in depth. Triangles in that sheet.
    lap = ang / TAU * 14
    depth = (1 - g.z) * 1.5 + 0.8 * np.maximum(np.abs(g.x), np.abs(g.y)) * 2
    rng = cube.rng
    front = g.z > 0.72
    return {"hero": Hero("lead", 320, 950), "score": Score(), "at": g, "ang": ang.astype(np.float32),
            "lap": lap.astype(np.float32), "row": depth.astype(np.float32), "front": front,
            "deep": ((1 - g.z) / 2).astype(np.float32), "hue": rng.integers(0, 3, 512), "keep": rng.random(512),
            "clock": 0.0, "breath": 0.0, "out": 0.0, "pose": 0, "limbs": POSES[0].copy(), "left": 0, "loud": 0.0,
            "notes": [], "shift": 0.0, "slide": 0.0, "gone": 9.0, "step": 0}


def tiles(lap, row):
    """Which triangle each light is in, and how far it is from that triangle's slanted side."""
    a, b = np.floor(lap), np.floor(row)
    u, v = lap - a, row - b
    flip = (a + b) % 2 == 0
    cut = np.where(flip, u - v, u + v - 1)
    return ((a * 2 + (cut > 0) + b * 46) % 512).astype(int), np.abs(cut)


def add(rgb, colour, light):
    """Only touch the lights that are on: most of them are off."""
    on = np.flatnonzero(light > 0.004)
    rgb[on] += (light[on, None] * colour).astype(np.float32)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(left=0, gone=9.0, out=0.0)
        st["notes"].clear()
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    ease = lambda x, to, slow: x + (to - x) * (1 - np.exp(-beats / slow))
    st["gone"] += beats
    if (s.drop or ear.drop) and st["gone"] > 24:
        st["left"] += 1
        st["gone"] = 0.0
    st["out"] = ease(st["out"], float(s.drive > 0.55 and st["left"] > 0), 0.3)
    out = st["out"]                                   # 1 while the figure is off the wall and dancing
    build = float(np.clip(1 - s.togo / 12, 0, 1)) if s.togo < 90 else 0.0
    ang, front, deep = st["ang"], st["front"], st["deep"]
    scene = max(0, int(st["gone"] // 32)) % 3
    double = st["left"] >= 2 or scene == 2

    # a new pose on each kick, a sway of the hips in between
    if ear.beat and s.drive > 0.4:
        st["step"] += 1
        n = st["step"]
        st["pose"] = (1 + n % 2 if scene == 0 else 3 + n % 2 if scene == 1 else 5 + n % 2) if out > 0.3 else 0
        st["slide"] += 1.0 if out > 0.3 else 0.0      # and the wall itself moves on by one tile every other beat
    st["shift"] = ease(st["shift"], st["slide"] * 0.5, 0.16)
    st["breath"] = ease(st["breath"], max(h.shine, 0.8 * ear.voice), 0.7)
    sway = 0.12 * np.sin(st["clock"] * np.pi) * out
    st["limbs"] += (POSES[st["pose"]] + sway - st["limbs"]) * (1 - np.exp(-beats / 0.10))

    # how deep inside the figure each light is: positive inside
    def figure(limbs, grow):
        gap = np.abs((ang[:, None] - limbs[None].astype(np.float32) + np.pi) % TAU - np.pi)
        return (WIDE.astype(np.float32) * grow - gap).max(axis=1)
    grow = 1.0 + 0.5 * out + 0.25 * ear.thump * out
    body = figure(st["limbs"], grow)
    if double and out > 0.05:
        other = figure(-st["limbs"][[1, 0, 3, 2, 4]] + 0.75 * np.sin(st["clock"] * TAU / 16), grow * 0.8)
        body = np.where(deep > 0.6, other, body)      # the second one dances on the back wall
    within = np.clip(body * 30, 0, 1)

    # the painted wall. Inside the figure the paint is the same, but a breath slides it out of line.
    slip = within * (1 - out) * 0.75 * st["breath"] * (0.75 + 0.25 * np.sin(st["clock"] * TAU / 8))
    cell, side = tiles(st["lap"] + slip + st["shift"], st["row"] + 0.6 * slip)
    hue, keep = st["hue"][cell], st["keep"][cell]
    fill = 0.56 + 0.26 * out - 0.22 * build + 0.10 * s.drive * (1 - out)
    paint = (keep < fill) & (side > 0.07)
    pump = np.where(hue == ear.beats % 3, 0.7 + 0.6 * ear.thump, 0.5)          # one colour jumps on each beat
    level = np.where(s.drive > 0.4, pump * (0.55 + 0.5 * out), 0.40 + 0.15 * st["breath"])
    wall = np.where(front, 1.0, np.where(deep > 0.72, 0.5, 0.1 + 0.35 * ear.crack * out))
    colours = np.stack((c["clay"], c["mustard"], c["olive"])) * 1.15
    rgb += colours[hue] * (paint * level * wall * alive * (1 - 0.65 * build) * (1 - within * out))[:, None]
    # skin under the paint shows as it moves
    skin = within * (1 - out) * front * st["breath"]
    add(rgb, c["mustard"], skin * paint * 0.45 * alive * (1 - 0.6 * build))

    # the hole's edge, cut in cream, and flashing wider on the snare
    if out > 0.02:
        rim = np.clip(1 - np.abs(body + 0.07) / (0.085 + 0.05 * ear.crack), 0, 1) * np.where(front, 1.0, 0.7 * (deep > 0.72) * double)
        add(rgb, c["cream"], rim * out * alive * (0.8 + 0.4 * ear.thump))
        if st["gone"] < 6:                            # walking off: cream footprints run back along the floor and roof
            stride = st["gone"] / 3
            print_ = (np.abs(deep - stride) < 0.12) | (np.abs(deep - stride + 0.35) < 0.08)
            add(rgb, c["cream"], print_ * ~front * alive * (1 - st["gone"] / 6))
    # the bass rolls through the olive on the rails that run back
    add(rgb, c["olive"], (np.abs((deep * 3 - st["clock"] / 2) % 1 - 0.5) < 0.18) * ((deep > 0.14) & (deep < 0.86))
                         * ear.rumble * out * alive * 0.8)
    rgb *= s.light

    # the plucked tune: every note finds one triangle on the front and lights it, hopping by pitch
    if h.note:
        st["notes"] = st["notes"][-5:] + [[0.0, (h.pitch - 0.5) * 4.6 * (1 if len(st["notes"]) % 2 else -1)]]
    for one in st["notes"]:
        one[0] += beats
    st["notes"] = [one for one in st["notes"] if one[0] < 2.5]
    for age, at in st["notes"]:
        x = (st["lap"] / 14 * TAU - at + np.pi) % TAU - np.pi
        tri = (np.abs(x) < 0.26 * np.clip((g.z - 0.70) * 5 + 0.35, 0, 1)) & front
        add(rgb, c["cream"], tri * np.exp(-age / 0.7) * alive * s.hero_light * (1.1 - 0.35 * out))
