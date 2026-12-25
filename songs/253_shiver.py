"""A shiver down a spine. One backbone of separate vertebrae hangs on the black frame, and every
guitar note is a cold touch at the neck: a twitch runs down it, each bone jerking out of line,
flaring ice white and settling back. Far away on the opposite corner a small golden globe turns,
glowing with the voice: the one being looked at, who never looks back. It's the only warm light.

Verse: one post, one spine, which moves house every eight bars. Kicks jolt the bones.
Before a chorus the bones clench together, holding their breath.
First chorus: the back arches, over a rail, down a post, away along the floor, and ribs answer
on the posts beside it. Second: two spines face each other and pass the shiver across.
After that one long serpent winds round the whole frame with the globe riding its tail,
and gooseflesh stands up on the bare rails wherever the shiver has been.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, turned

API = 1
SONG = {"title": "Shiver", "artist": "Coldplay", "bpm": 156.51, "seconds": 299}
SWATCHES = {"marrow": "#0b2f8c", "pale": "#5fb4ff", "ice": "#dff4ff", "globe": "#ffb020"}
KNOBS = {"twitch": Knob(1.0, 0.2, 1.6), "globe": Knob(1.0, 0, 1.4)}
PADS = {"shiver": Pad("fire", "ice"), "clench": Pad("hold", "pale")}
BONES = 6  # to an edge


def spine(cube, stops):
    """Which bone each light is in, and where in it (-0.5 to 0.5). Bone -99 is off the spine."""
    along = np.full(cube.n, -99.0, np.float32)
    for i, (a, b) in enumerate(zip(stops, stops[1:])):
        lights, far = cube.route(a, b)
        free = along[lights] < 0
        along[lights[free]] = i + far[free]
    on = np.flatnonzero(along >= 0)
    along = np.minimum(along[on] * BONES, (len(stops) - 1) * BONES - 1e-3)
    return on, np.floor(along), along % 1 - 0.5, (len(stops) - 1) * BONES


def setup(cube):
    at = Place(cube)
    homes = (5, 0, 1, 4)  # the bottom of each post
    away = lambda c, *ways: [c ^ w for w in ways]
    return {
        "hero": Hero("lead", 330, 900), "voice": Hero("voice", 280, 1100), "score": Score(fade=False), "at": at,
        "post": [spine(cube, away(c, 2, 0)) for c in homes],
        "hook": [spine(cube, away(c, 2, 0, 1)) for c in homes],
        "arch": [spine(cube, away(c, 6, 2, 0, 1)) for c in homes],
        "serpent": [spine(cube, away(c, 2, 6, 4, 5, 7, 3, 1)) for c in homes],
        "ribs": [[spine(cube, away(c, 2 ^ w, w)) for w in (4, 1)] for c in homes],
        "homes": homes, "corners": np.asarray(cube.corner_xyz), "xyz": cube.xyz,
        "rail": ~at.post & ~at.corner, "shivers": [], "wait": 9.0, "jolt": 0.0, "clench": 0.0,
        "goose": np.zeros(cube.n, np.float32), "turn": 0.0, "glow": 0.0, "where": None, "crack": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    voice = st["voice"].hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["shivers"].clear()
        st["goose"][:] = 0
        st["where"] = None
    alive = min(1.0, 4 * f.energy)

    # Which body, and where it hangs
    chorus = s.storm > 0.6 and s.drops > 0
    home = (s.scene + max(s.drops - 1, 0)) % 4
    if not chorus:
        bodies = [st["hook" if s.scene % 2 else "post"][home]]
    elif s.drops == 1:
        bodies = [st["arch"][home]]
    elif s.drops == 2:
        bodies = [st["arch"][home], st["arch"][home ^ 1]]
    else:
        bodies = [st["serpent"][home]]
    long = bodies[0][3]

    # A note at the neck sets one off. The drop is one huge one.
    st["wait"] += beats
    if s.drop or f.pad["shiver"].pressed:
        st["shivers"].clear()
        st["shivers"].append([0.0, 1.8])
        st["crack"], st["wait"] = 1.0, -1.0
    elif st["wait"] > 0.7 and (h.note or chorus and ear.snap and st["wait"] > 1.6):
        st["shivers"].append([0.0, 0.65 + 0.35 * h.level])
        st["wait"] = 0.0
    pace = long / (1.1 + 0.22 * long / BONES)  # bones a beat
    for w in st["shivers"]:
        w[0] += pace * beats
    st["shivers"] = [w for w in st["shivers"] if w[0] < 2 * long + 24][-7:]
    st["jolt"] = 1.0 if ear.beat else st["jolt"] * np.exp(-beats / 0.3)
    st["crack"] *= np.exp(-beats / 2.5)
    tight = max(float(np.clip((4 - s.togo) / 3, 0, 1)), float(f.pad["clench"].held))
    st["clench"] += (tight - st["clench"]) * (1 - np.exp(-beats / 0.4))
    goose = st["goose"]
    goose *= np.exp(-beats / 5)

    def twitch(count, late=0.0):
        """For each bone: how lit it is and how far it's thrown."""
        bone = np.arange(count)
        lit, thrown = np.zeros(count), np.zeros(count)
        for head, power in st["shivers"]:
            age = head - late - bone
            hit = np.where(age > 0, power * np.exp(-np.maximum(age, 0) / (4.5 if chorus else 3.2)), 0)
            lit = np.maximum(lit, hit)
            thrown += hit * np.sin(age * 1.9) * np.where(bone % 2, -1, 1)
        return np.minimum(lit, 1.3), np.clip(thrown, -1, 1)

    def draw(body, late=0.0, rest=0.16, power=1.0, thin=1.0):
        on, bone, place, count = body
        lit, thrown = twitch(count, late)
        b = bone.astype(int)
        shift = 0.24 * f.knob["twitch"] * thrown[b] + 0.10 * st["jolt"] * s.drive * (1 - 2 * (b % 2))
        # A thin disc at rest, a fat bone when it's hit, and clenched they nearly touch
        half = np.minimum(thin * (0.19 + 0.19 * np.minimum(lit[b], 1) + 0.17 * st["clench"]), 0.45)
        block = np.clip((half - np.abs(place - shift)) / 0.03 + 0.5, 0, 1)
        v = np.minimum(lit[b], 1)
        cold = (rest + 0.35 * st["clench"]) * alive * (1 - v)
        paint = cold[:, None] * c["pale"] + (v * (1 - v))[:, None] * 1.6 * c["marrow"] + (v**1.3)[:, None] * c["pale"]
        paint = paint + (np.clip(v - 0.6, 0, 1) * 2)[:, None] * (c["ice"] - 0.5 * c["pale"])
        rgb[on] = np.maximum(rgb[on], power * block[:, None] * paint)
        return lit

    # Ribs answer on the posts either side, late and thin
    if chorus and s.drops != 2 and s.drops < 3:
        for rib in st["ribs"][home]:
            draw(rib, late=BONES, rest=0.2, power=0.85, thin=0.6)
    for i, body in enumerate(bodies):
        draw(body, late=i * long * 0.5, rest=0.42 if chorus else 0.26)

    # Gooseflesh: single hard points on bare rails, near where the shiver is
    late_on = s.drops >= 3 or s.drops == 2 and s.scene % 2 == 1
    if chorus and late_on and st["shivers"]:
        on, bone, _, count = bodies[0]
        for head, power in st["shivers"][-3:]:
            if head < count:
                spot = st["xyz"][on[np.abs(bone - np.floor(head)).argmin()]]
                near = np.square(st["xyz"] - spot).sum(axis=1) < 1.2
                goose[near] = np.maximum(goose[near], power)
    bump = (g.grain > 0.93) & st["rail"]
    rgb[bump] = np.maximum(rgb[bump], (0.9 * np.minimum(goose[bump], 1))[:, None] * c["pale"])

    # The globe, always at the far side, turning on its own time
    far = st["corners"][st["homes"][home] ^ (7 if s.scene % 2 == 0 or chorus else 5)]
    if chorus and s.drops >= 3:
        far = st["corners"][st["homes"][home] ^ 1]
    st["where"] = far.copy() if st["where"] is None else st["where"] + (far - st["where"]) * (1 - np.exp(-beats / 1.2))
    st["turn"] += beats * 0.35
    st["glow"] += (voice.level * voice.shine - st["glow"]) * (1 - np.exp(-beats / 0.5))
    p = turned(st["xyz"], st["turn"], 0.4, 0.0, st["where"])
    size = 0.5 + 0.3 * st["glow"] + 0.55 * st["crack"]
    seams = np.sin(6 * np.arctan2(p[:, 2], p[:, 0])) > -0.25
    orb = (ball(p, size) < 0) & seams
    light = f.knob["globe"] * alive * min(1.0, 0.2 + 0.85 * st["glow"] + 0.5 * st["crack"])
    rgb[orb] = np.maximum(rgb[orb] * 0.3, light * c["globe"])
    rgb *= s.light
