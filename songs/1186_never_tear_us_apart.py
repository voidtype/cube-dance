"""Two brass bowls with nothing between them. Two half-globes drift together in the middle of the frame, a hand
pump sends the air up the front posts in pale puffs, stroke by stroke, and teams of horses, umber dots in double file,
haul away left and right along the rails. On each string stab the ropes go taut across the front and
quiver, and the air outside hisses at the corners on the snare. The seam, one thin gold line, doesn't budge.

In the chorus the horses gallop and the whole globe is wrenched one way and the other, seam and all. After
the second one they lie down, and the globe hangs there alone and enormous, turning, its gold join
sweeping the front of the frame like the hand of a clock and light running out of it with every note.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Never Tear Us Apart", "artist": "INXS", "bpm": 128.84, "seconds": 186}
SWATCHES = {"brass": "#e07a14", "gold": "#ffd35a", "umber": "#7a1c04", "air": "#5fa8ff"}


def setup(cube):
    at = Place(cube)
    front, rail = at.z > 0.74, np.abs(at.y) > 0.74
    ax = np.abs(at.x)
    # The road the horses take: out from the middle of the front, round the corner and off down the side
    road = np.where(front, ax, np.where(ax > 0.74, 1 + (1 - at.z) / 2, 2 + (1 - ax)))
    return {
        "hero": Hero("stab", 280, 1800), "score": Score(fade=False), "at": at, "xyz": np.asarray(cube.xyz, np.float32),
        "front": front, "rail": rail, "road": road.astype(np.float32), "file": np.where(np.abs(at.y) > 0.88, 0.5, 0.0),
        "ropes": front & rail, "posts": front & (ax > 0.74), "collar": front & rail & (ax > 0.74),
        "apart": 0.9, "trot": 0.0, "tilt": 0.0, "clock": 0.0, "suck": 0.0, "snare": 0.0, "puffs": [], "taut": 0.0,
        "runs": [], "pull": 0.0, "alone": 0.0,
    }


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["puffs"].clear(), st["runs"].clear()
        st["apart"], st["tilt"] = 0.9, 0.0
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    st["clock"] += beats
    st["suck"] = 1.0 if ear.beat else st["suck"] * np.exp(-beats / 0.6)
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.5)
    st["taut"] = 1.0 if h.note else st["taut"] * np.exp(-beats / 0.8)
    if s.drop:
        st["apart"] = 0.0
    ease("apart", 0.0, 22.0)
    # They only haul with everything once the chorus is here
    haul = s.storm * (0.3 if s.togo < 90 else 1.0) if s.drops else 0.0
    ease("pull", haul, 0.3 if haul > st["pull"] else 2.0)
    ease("alone", float(s.drops >= 2), 1.5)
    pull, alone = st["pull"], st["alone"]

    # --- the globe: two halves of a ball, lit where the frame is inside it ---------------------------------
    # It's wrenched left and right by the teams, and once they've gone it turns by itself.
    wrench = 0.55 * pull * np.sin(np.pi * st["clock"] / 8) + 0.05 * st["taut"] * np.sin(st["clock"] * 28)
    if alone > 0.5:
        st["tilt"] += beats * np.pi / 16
    else:
        ease("tilt", wrench, 0.5)
    p = turned(st["xyz"], 0.0, 0.0, st["tilt"], (0.0, 0.0, 0.25))
    side = np.abs(p[:, 0])
    size = 1.78 - 0.55 * st["apart"] + 0.08 * pull + 0.14 * alone + 0.07 * ear.rumble - 0.07 * st["suck"] * (1 - pull) + 0.10 * st["suck"] * pull
    # each half sits this far out from the middle, so there's a gap between them until they meet
    far = np.sqrt(np.square(side - st["apart"]) + np.square(p[:, 1]) + np.square(p[:, 2]))
    ball = np.clip((size - far) * 14, 0, 1) * (side > st["apart"] * 0.8)
    # beaten metal: broad hoops either side of the join, and one slow highlight going round
    hoops = 0.10 + 0.90 * (np.cos(side * 9.0 - alone * st["clock"] * np.pi / 4) > -0.25)
    shine = np.square(np.clip(np.cos(np.arctan2(p[:, 1], p[:, 0]) - 0.3 * st["clock"]), 0, 1))
    glow = 0.30 + 0.14 * ear.voice + 0.30 * pull * st["suck"] + 0.22 * alone
    rgb += c["brass"] * (ball * hoops * (glow + 0.30 * shine) * alive)[:, None]

    # --- the pump: a puff of air goes up the front posts with each stroke ----------------------------------------
    if ear.beat and s.drive > 0.3 and pull < 0.5:
        st["puffs"] = st["puffs"][-3:] + [0.0]
    st["puffs"] = [x + beats for x in st["puffs"] if x < 2.5]
    for x in st["puffs"]:
        gap = g.y - (-1.1 + 1.0 * x)
        rgb += c["air"] * (st["posts"] * np.clip(1.5 - np.abs(gap) * 5, 0, 1) * np.exp(-x / 1.6) * 0.8 * (1 - pull))[:, None]

    # --- the horses, in double file ---------------------------------------------------------------------------------
    st["trot"] += beats * (0.25 + 0.45 * pull) * s.drive
    # They dig in with every beat, and lie down when it's over
    step = (st["road"] * 4 + st["file"] - st["trot"] - 0.18 * st["suck"]) % 1.0
    horses = st["rail"] * (step < 0.36) * (1 - alone * 0.9) * np.clip(2.0 - st["road"], 0, 1)
    rgb += c["umber"] * (horses * alive * (0.55 + 0.35 * st["suck"] + 0.35 * pull))[:, None]
    # the air outside hisses at the front corners on the snare, trying to get in
    rgb += c["air"] * (st["collar"] * st["snare"] * s.drive * (0.35 + 0.65 * pull))[:, None]

    # --- the strings: ropes that go taut and quiver, or light running out of the join --------------------------------
    rgb *= 1 - 0.30 * st["taut"]
    if h.note and alone > 0.5:
        st["runs"] = st["runs"][-3:] + [0.0]
    st["runs"] = [x + beats for x in st["runs"] if x < 2.5]
    ropes = st["ropes"] * (np.abs(g.x) > 0.10) * (1 - alone)
    if st["taut"] > 0.03:
        # a plucked rope: standing waves, more of them the brighter the chord
        wave = np.sin((3 + 4 * h.pitch) * np.pi * g.x) * np.cos(st["clock"] * 22)
        rgb += c["gold"] * (ropes * st["taut"] * np.clip(0.45 + 0.75 * wave, 0, 1) * alive * (0.8 + 0.3 * pull))[:, None]
    for x in st["runs"]:
        edge = np.clip(1.4 - np.abs(side - 1.1 * x) * 7, 0, 1) * np.exp(-x / 1.2)
        rgb += c["gold"] * (edge * np.where(st["front"], 1.0, 0.4) * alone * 0.9)[:, None]
    # one held breath before a chorus
    rgb *= float(np.clip(s.togo / 3, 0.2, 1))
    # and the seam, which doesn't budge
    met = np.clip(1 - st["apart"] * 1.6, 0, 1)
    seam = np.clip(1.6 - side / (0.055 + 0.05 * alone), 0, 1)
    rgb += c["gold"] * (seam * met * (0.7 + 0.5 * st["taut"]) * alive)[:, None]
