"""Water light on the underside of a pier. The sea is never shown, only what it throws up: a loose net of
honey lines that stretches and pinches over the roof and down the posts, deeper as the song fills up. A kick
is a wave running up from the foot of a front post, a snare is daylight through the gaps in the planks, and
every sung note opens one bright loop on the crowd's side. At the drop somebody jumps in: a splash, then the
net is torn into big shaking loops that slowly knit themselves together again.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Reflections (ft. Olan)", "artist": "Mat Zo", "bpm": 172.0, "seconds": 267}
SWATCHES = {"honey": "#ffa428", "pale": "#ffd27a", "amber": "#ff7414", "under": "#08626c", "sea": "#16b8b0"}
# Torn loops on the front: middle, size (metres) and how fast each one shakes
LOOPS = ((-0.75, 0.75, 0.90, 1.0), (1.0, 0.35, 0.95, 1.3), (-0.1, -1.0, 0.75, 0.8))
SUNG = [(x, y) for x in (-0.7, 0.55, -0.15, 0.9, -1.0) for y in (0.9, 0.2, -0.6)]  # where a note's loop can open


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    at = Place(cube)

    def polar(cx, cy):  # how far each light is from a loop's middle, and two waves round it to bend it with
        turn = np.arctan2(y - cy, x - cx)
        return np.hypot(x - cx, y - cy), np.sin(3 * turn), np.cos(3 * turn)

    bends = (1.7 * z, 2.3 * y, 1.9 * x, 1.3 * y, 1.4 * x + 1.2 * z)
    return {"sin": [np.sin(v) for v in bends], "cos": [np.cos(v) for v in bends],
            "base": (2.3 * x + 0.9 * y, 2.1 * z - 1.5 * y, 2.0 * y + 1.5 * x - 1.1 * z),
            "loops": [polar(cx, cy) for cx, cy, _, _ in LOOPS], "sung": [polar(*p) for p in SUNG],
            "near": np.clip((z + 0.5) * 6, 0, 1).astype(np.float32),
            "feet": [np.sqrt((x - 1.3 * k) ** 2 + (y + 1.3) ** 2 + 0.6 * (z - 1.3) ** 2) for k in (-1, 1)],
            "hero": Hero("voice", 280, 1300), "score": Score(), "x": x, "y": y, "z": z,
            "front": np.clip(0.45 + 0.55 * (at.z + 0.6) / 1.2, 0.45, 1).astype(np.float32),
            "slats": ((np.abs(np.sin(5.4 * x + 0.4)) < 0.55) & (y > 0.2)).astype(np.float32),
            "w": 0.0, "sway": 0.0, "side": 1, "waves": [], "rings": [], "step": 0, "crack": 0.0, "reach": 0.5}


def render(f, rgb):
    st, c = f.state, f.colour
    h, x, y, z, front = st["hero"], st["x"], st["y"], st["z"], st["front"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st["waves"].clear(), st["rings"].clear()
    beats = float(f.dt / s.span)
    alive = min(1.0, 3 * f.energy)
    drive = float(s.drive)

    # The water. It's lazy in a breakdown and choppy when the drums are in; a snare knocks it sideways.
    st["crack"] = 1.0 if ear.snap and drive > 0.4 else st["crack"] * float(np.exp(-beats / 0.7))
    st["w"] += beats * (0.16 + 0.34 * drive + 0.9 * st["crack"] * drive)
    st["sway"] += (ear.rumble - st["sway"]) * (1 - np.exp(-beats / 0.4))
    w, sway = float(st["w"]), float(st["sway"]) * drive
    act = min(3, ear.beats // 32)
    st["reach"] += ((-1.5 if drive > 0.5 else 0.35 - 0.2 * act) - st["reach"]) * (1 - float(np.exp(-beats / 5)))

    swell = np.zeros(len(x), np.float32)
    if ear.kick and drive > 0.4:
        st["side"] = -st["side"]
        st["waves"] = st["waves"][-2:] + [[0.0, st["side"]]]
    for wave in st["waves"]:
        wave[0] += beats
        far = st["feet"][wave[1] > 0]
        swell += np.clip(1.6 - np.abs(far - 2.3 * wave[0]) / 0.22, 0, 1) * max(0.0, 1 - wave[0] / 1.9)

    def ripple(i, phase):  # sin(place + phase), from the two halves worked out in setup
        return st["sin"][i] * float(np.cos(phase)) + st["cos"][i] * float(np.sin(phase))

    q1 = st["base"][0] + ripple(0, w) + (0.7 + 0.6 * sway) * ripple(1, -0.7 * w)
    q2 = st["base"][1] + ripple(2, -0.8 * w) + 0.8 * ripple(3, 1.1 * w)
    q3 = st["base"][2] + 1.2 * ripple(4, 0.9 * w)
    thick = 0.07 + 0.03 * drive + 0.09 * sway + 0.07 * swell
    a, b, d = np.abs(np.sin(q1)) / thick, np.abs(np.sin(q2)) / thick, np.abs(np.sin(q3)) / thick
    line = np.minimum(np.minimum(a, b), d)
    knot = np.clip(2 - a, 0, 1) * np.clip(2 - b, 0, 1) + np.clip(2 - b, 0, 1) * np.clip(2 - d, 0, 1)
    net = np.clip(2.2 - 1.8 * line, 0, 1)
    halo = np.clip(2.0 - line, 0, 1) * (1 - net)
    wet = np.clip((y - st["reach"]) * 5, 0, 1)

    # After a jump the net is gone, and comes back over eight bars from the edges of the loops
    torn = float(np.clip(1.25 - s.since / 30, 0, 1)) if s.drops else 0.0
    whole = wet * front * alive * (1 - 0.92 * torn) * (0.5 + 0.5 * drive)
    rgb += c["honey"] * (net * whole * (0.55 + 0.3 * sway))[:, None]
    rgb += c["pale"] * (knot * whole * 0.5)[:, None]
    rgb += c["under"] * (halo * whole * (0.35 + 0.35 * drive))[:, None]
    # A kick's wave, and daylight between the planks on the snare
    rgb += c["amber"] * (swell * drive * alive * front * 0.85)[:, None]
    rgb += c["sea"] * (st["slats"] * st["crack"] ** 1.3 * drive * alive * front * 0.75)[:, None]

    if torn > 0.01:
        shake = float(0.08 + 0.18 * ear.thump + 0.10 * ear.rumble)
        for i, (cx, cy, size, rate) in enumerate(LOOPS):
            gone, three, tri = st["loops"][i]
            r = size * (1 + shake * (three * float(np.sin(5 * rate * w)) + tri * float(np.cos(5 * rate * w))) + 0.45 * (1 - torn))
            gap = np.abs(gone - r)
            show = st["near"] * (min(1.0, 1.6 * torn) * alive)
            rgb += (c["honey"] if i != 1 else c["amber"]) * (np.clip(1.6 - gap / 0.11, 0, 1) * show)[:, None]
            rgb += c["sea"] * (np.clip(1.6 - np.abs(gap - 0.27) / 0.05, 0, 1) * show * 0.6)[:, None]
        if s.since < 4:  # the splash
            far = np.hypot(x, y + 1.3) + 0.25 * (1.3 - z)
            edge = 3.4 * (1 - float(np.exp(-1.3 * s.since)))
            splash = np.clip((edge - far) * 6, 0, 1) * np.clip((far - edge + 0.8) / 0.4, 0, 1)
            rgb += c["sea"] * (splash * (1 - s.since / 4) * 0.9)[:, None]
            rgb += c["pale"] * (np.clip(1.6 - np.abs(far - edge) / 0.2, 0, 1) * (1 - s.since / 4))[:, None]
    rgb *= float(s.light * (1 - 0.35 * h.shine))

    # The voice: one loop a note, opening on the front for as long as the note is held
    if h.note:
        st["step"] += 1
        spot = st["step"] % 5 * 3 + min(2, int(3 * h.pitch))
        st["rings"] = st["rings"][-2:] + [[0.0, spot, 1.0]]
    for i, ring in enumerate(st["rings"]):
        ring[0] += beats
        if not (h.on and i == len(st["rings"]) - 1):
            ring[2] *= float(np.exp(-beats / 0.9))
        if ring[2] < 0.03:
            continue
        gone, three, tri = st["sung"][ring[1]]
        r = float(0.55 + 1.5 * (1 - np.exp(-ring[0] / 2.2))) * (1 + 0.10 * (three * float(np.sin(4 * w)) + tri * float(np.cos(4 * w))))
        loop = np.clip(1.6 - np.abs(gone - r) / 0.10, 0, 1)
        rgb += c["pale"] * (loop * st["near"] * ring[2] * alive * s.hero_light * 1.25)[:, None]
