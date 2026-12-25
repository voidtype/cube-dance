"""A shiver down a spine. One backbone of separate vertebrae hangs on the black frame, and every
guitar note is a cold touch, high or low on it with the pitch: that bone flares ice white and a
twitch runs out from it both ways, each bone jerking out of line and settling back. Far away on the
opposite corner a small golden globe turns, glowing with the voice: the one being looked at, who
never looks back. It's the only warm light, and any bone it touches blushes.

Verse: one post, one spine, which moves house every eight bars: standing, hooked round two sides
of the floor, or lying round two top rails. In the bridge the bones sink low and a lone one flares only while a note
runs through it, under a swollen globe. After the first chorus a second spine answers, late.
Before a chorus the bones clench together, holding their breath, and it goes black.
First drop: an arched back freezes into one unbroken line of ice, then cracks into bones.
Second: two spines on opposite sides, frozen together, one cracking a beat before the other.
Third: a serpent round the frame, banded ice and blue, that comes apart from the neck down. Then the
globe finally travels its whole length. Cold blue sheets of air pass through the choruses, one, then
two that cross: a bone in the draught turns to ice. Gooseflesh stands up where the shiver has been.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, turned

API = 1
SONG = {"title": "Shiver", "artist": "Coldplay", "bpm": 156.51, "seconds": 299}
SWATCHES = {"marrow": "#0b2f8c", "pale": "#5fb4ff", "ice": "#dff4ff", "globe": "#ffb020",
            "draught": "#1238ff", "blush": "#ff3d7a"}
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
        "hero": Hero("lead", 330, 900), "voice": Hero("voice", 280, 1100), "score": Score(), "at": at,
        "post": [spine(cube, away(c, 2, 0)) for c in homes],
        "hook": [spine(cube, away(c, 2, 0, 1, 5)) for c in homes],
        "lying": [spine(cube, away(c, 6, 2, 3)) for c in homes],
        "arch": [spine(cube, away(c, 6, 2, 0, 1)) for c in homes],
        "serpent": [spine(cube, away(c, 2, 6, 4, 5, 7, 3, 1)) for c in homes],
        "ribs": [[spine(cube, away(c, 2 ^ w, w)) for w in (4, 1)] for c in homes],
        "homes": homes, "corners": np.asarray(cube.corner_xyz), "xyz": cube.xyz,
        "shivers": [], "wait": 9.0, "jolt": 0.0, "clench": 0.0,
        "goose": np.zeros(cube.n, np.float32),
        # Gooseflesh comes in short hard dashes, four lights long
        "bumps": np.flatnonzero((np.repeat(cube.rng.random(cube.n // 4 + 1), 4)[:cube.n] > 0.88)
                                & ~at.post & ~at.corner),
        "turn": 0.0, "glow": 0.0, "where": None, "crack": 0.0, "hit": 99.0, "ride": 0.0, "air": 0.0, "lone": 0.0,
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
        st["where"], st["hit"] = None, 99.0
    alive = min(1.0, 4 * f.energy)

    # Which body, and where it hangs
    chorus = s.storm > 0.6 and s.drops > 0
    home = (s.scene + max(s.drops - 1, 0)) % 4
    phrase = f.track.phrase if f.track else None
    bridge = not chorus and (bool(phrase and phrase.kind in ("bridge", "breakdown")) or s.calm > 10)
    st["lone"] += (bridge - st["lone"]) * (1 - np.exp(-beats / 0.8))
    if not chorus:
        bodies = [st[("post", "hook", "lying", "hook")[s.scene % 4]][home]]
        if s.drops and not bridge:
            bodies.append(st["post"][home ^ 2])
    elif s.drops == 1:
        bodies = [st["arch"][home]]
    elif s.drops == 2:
        bodies = [st["arch"][home], st["arch"][home ^ 1]]
    else:
        bodies = [st["serpent"][home]]
    long = bodies[0][3]

    # A note at the neck sets one off. The drop is one huge one.
    st["wait"] += beats
    st["hit"] += beats
    if s.drop or f.pad["shiver"].pressed:
        st["shivers"].clear()
        st["shivers"].append([0.0, 1.8, 0])
        st["crack"], st["wait"], st["hit"] = 1.0, -1.0, 0.0
        st["ride"] = st["air"] = 0.0
    elif st["wait"] > (0.95 if chorus else 0.7) and (h.note or chorus and ear.snap and st["wait"] > 1.6):
        # High notes land by the neck, low ones further down
        touch = int(np.clip(1 - h.pitch, 0, 0.99) * min(long, 2 * BONES)) if h.note else 0
        st["shivers"].append([0.0, 0.75 + 0.35 * h.level, touch])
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
        for head, power, touch in st["shivers"]:
            age = head - late - np.abs(bone - touch)
            hit = np.where(age > 0, power * np.exp(-np.maximum(age, 0) / (4.5 if chorus else 3.2)), 0)
            lit = np.maximum(lit, hit)
            thrown += hit * np.sin(age * 1.9) * np.where(bone % 2, -1, 1)
        return np.minimum(lit, 1.3), np.clip(thrown, -1, 1)

    def draw(body, late=0.0, rest=0.16, power=1.0, thin=1.0, frozen=None, blue=None):
        on, bone, place, count = body
        lit, thrown = twitch(count, late)
        b = bone.astype(int)
        shift = 0.24 * f.knob["twitch"] * thrown[b] + (0.2 if chorus else 0.1) * st["jolt"] * s.drive * (1 - 2 * (b % 2)) * (1 - np.minimum(lit[b], 1))
        # A thin disc at rest, a fat bone when it's hit, and clenched they nearly touch
        half = np.minimum(thin * (0.19 + 0.19 * np.minimum(lit[b], 1) + 0.17 * st["clench"]), 0.45)
        if frozen is not None:
            half, shift = np.where(frozen, 0.6, half), np.where(frozen, 0, shift)
        block = np.clip((half - np.abs(place - shift)) / 0.03 + 0.5, 0, 1)
        v = np.minimum(lit[b], 1)
        cold = (rest + 0.35 * st["clench"]) * alive * (1 - v)
        paint = cold[:, None] * (c["pale"] if blue is None else np.where((b % 2 == blue)[:, None], 1.9 * c["draught"], c["pale"])) + (v * (1 - v))[:, None] * 1.6 * c["marrow"] + (v**1.3)[:, None] * c["pale"]
        paint = paint + (np.clip(v - 0.6, 0, 1) * 2)[:, None] * (c["ice"] - 0.5 * c["pale"])
        if frozen is not None:
            banded = (b % 2 == 1) & (s.drops >= 3)
            paint[frozen] = np.where(banded[frozen, None], c["draught"], c["ice"])
        rgb[on] = np.maximum(rgb[on], power * block[:, None] * paint)
        return lit

    # Ribs answer on the posts either side, late and thin
    if chorus and s.drops != 2 and s.drops < 3:
        for rib in st["ribs"][home]:
            draw(rib, late=BONES, rest=0.2, power=0.85, thin=0.6)
    hit = st["hit"]
    for i, body in enumerate(bodies):
        if hit < 5 and s.drops >= 3 and chorus:  # it comes apart from the neck down
            frozen = body[1] >= (hit - 1) * body[3] / 4
        else:  # one unbroken line for a beat; a second spine holds a beat longer
            frozen = np.full(len(body[0]), hit < i + 1) if hit < 2 else None
        rest = 0.42 if chorus else 0.44 * (1 - 0.65 * st["lone"]) * (0.6 if i else 1)
        # Fat bones in a chorus: pale, then every other one deep blue, the two spines opposite
        draw(body, late=i * long * 0.5, rest=rest, frozen=frozen, thin=1.6 if chorus else 1.45,
             blue=(i if s.drops >= 2 else None) if chorus else None)

    # Sheets of cold air pass slowly through. A bone in the draught turns to ice.
    st["air"] += beats / 16
    sheets = 0 if not chorus or hit < 4 else min(2, s.drops - 1 + s.scene % 2)
    if sheets:
        cuts, yaw = [], 0.6 + home * np.pi / 2
        for k in range(sheets):
            lean = 0.75 - 1.5 * k
            facing = np.array([np.sin(lean) * np.cos(yaw), np.cos(lean), np.sin(lean) * np.sin(yaw)], np.float32)
            cuts.append(np.abs(st["xyz"] @ facing - np.float32(1.9 * np.cos(np.pi * (st["air"] + 0.5 * k)))) < (0.24 if sheets == 1 else 0.15))
        cold = np.flatnonzero(cuts[0] | cuts[-1])
        was = rgb[cold]
        ice = was.max(axis=1) > 0.12
        if sheets == 2:
            ice |= (cuts[0] & cuts[1])[cold]
        rgb[cold] = np.where(ice[:, None], c["ice"], np.maximum(was, 0.9 * c["draught"]))

    # Gooseflesh: short hard dashes on bare rails, near where the shiver is
    late_on = s.drops >= 3 or s.drops == 2 and s.scene % 2 == 1
    if chorus and late_on and st["shivers"]:
        on, bone, _, count = bodies[0]
        for head, power, touch in st["shivers"][-3:]:
            if touch + head < count:
                spot = st["xyz"][on[np.abs(bone - np.floor(touch + head)).argmin()]]
                near = np.square(st["xyz"] - spot).sum(axis=1) < 1.2
                goose[near] = np.maximum(goose[near], power)
    bump = st["bumps"][goose[st["bumps"]] > 0.02]
    rgb[bump] = np.maximum(rgb[bump], (0.9 * np.minimum(goose[bump], 1))[:, None] * c["pale"])

    # The globe, always at the far side, turning on its own time
    far = st["corners"][st["homes"][home] ^ (7 if s.scene % 2 == 0 or chorus else 5)]
    if chorus and s.drops >= 3:
        far = st["corners"][st["homes"][home] ^ 1]
        if s.scene >= 1:  # at last it goes the whole way down the back, and up again
            on, bone, _, count = bodies[0]
            st["ride"] += beats / 24
            step = (1 - abs(1 - st["ride"] % 2)) * (count - 1.01)
            here, there = (st["xyz"][on[bone == int(step) + k]].mean(axis=0) for k in (0, 1))
            far = here + (there - here) * (step % 1)
    st["where"] = far.copy() if st["where"] is None else st["where"] + (far - st["where"]) * (1 - np.exp(-beats / 1.2))
    st["turn"] += beats * 0.35
    st["glow"] += (voice.level * voice.shine - st["glow"]) * (1 - np.exp(-beats / 0.5))
    p = turned(st["xyz"], st["turn"], 0.4, 0.0, st["where"])
    size = 0.5 + 0.3 * st["glow"] + 0.55 * st["crack"] + 0.45 * st["lone"]
    seams = np.sin(6 * np.arctan2(p[:, 2], p[:, 0])) > -0.25
    orb = np.flatnonzero((ball(p, size) < 0) & seams)
    light = f.knob["globe"] * alive * min(1.0, 0.2 + 0.85 * st["glow"] + 0.5 * st["crack"] + 0.35 * st["lone"])
    seen = orb[rgb[orb].max(axis=1) > 0.15]  # bone under the golden light blushes
    rgb[orb] = light * c["globe"]
    rgb[seen] = max(light, 0.6 * alive) * c["blush"]
    rgb *= s.light
