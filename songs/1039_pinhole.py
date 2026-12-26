"""A pinhole in the dark: one star arrives as a small hard disc with faint rings round it, ice blue on black, and
the air makes it breathe. Slowly the disc grows longer, because it is really two stars too close to tell apart. The
drop pulls them clear along the frame, one ice blue and one rose, and every note sends a ring out of one of them.
Where a ring from each star crosses, the frame turns white. Later they circle each other and trade places.
The front and the back show the same sky. While the drums play every kick sends a thick ring out of both stars, the
bass opens their whole ring pattern across the frame, and a snare makes one of them glint: long hard spikes that shoot
out along the beams and mark every post at its height.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Airy Watson", "artist": "OPIUO", "bpm": 140.0, "seconds": 223}
SWATCHES = {"ice": "#6fd8ff", "deep": "#0a4dff", "rose": "#ff4f9a", "white": "#f4fbff"}
KNOBS = {"air": Knob(1.0, 0.0, 2.0), "rings": Knob(1.0, 0.3, 1.5)}
PADS = {"ripple": Pad("fire", "white"), "split": Pad("hold", "rose")}
# A closed walk of six edges round the cube. Two places three edges apart on it are always opposite each other
WALK = (5, 7, 3, 2, 0, 4)
RINGS = 8  # travelling rings each star can have at once


def setup(cube):
    return {"hero": Hero("lead", 290, 1100), "score": Score(), "at": Place(cube),
            "xyz": np.ascontiguousarray(cube.xyz.T, np.float32), "walk": np.array(cube.corner_xyz)[list(WALK)],
            "place": 0.0, "goal": 0.0, "apart": 0.0, "wobble": 0.0, "hit": 0.0, "bob": 0.0,
            "rings": np.full((2, RINGS), 99.0), "loud": np.zeros((2, RINGS)), "slot": [0, 0], "turn": 0,
            "way": 1.0, "bass": 0.0, "open": 0.0, "kick": 9.0, "snap": 9.0, "glint": 0,
            "calm": 1.0, "come": 0.0, "pulse": np.zeros(2)}


def _on_walk(walk, u):
    u = u % 6
    k = int(u)
    return walk[k] + (walk[(k + 1) % 6] - walk[k]) * (u - k)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = 0.0 if f.freeze else dt / s.span
    if f.discontinuity:
        st["rings"][:] = 99.0

    def ease(name, to, over):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / over))
        return st[name]

    alive = min(1.0, 4 * f.energy)
    go = float(s.drive) * alive
    st["kick"] += beats
    st["snap"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.15)))
    going = s.drive > 0.5 or s.calm < 8  # a gap of a bar or two is part of the groove
    chorus = s.drops > 0 and going
    act = (s.scene + 2 * max(0, s.drops - 1)) % 4 if chorus else -1
    calm = ease("calm", 0.0 if chorus else 1.0, 0.3 if chorus else 3.0)
    ease("come", 1.0, 6.0)
    if s.drop:
        st["hit"] = 1.0
        # They come apart in the middle of a post, and the next time in the middle of the beam above it
        st["place"] = st["goal"] = 0.5 if s.drops % 2 else 1.5
        for k in (0, 1):  # both send a ring, and those meet halfway
            st["rings"][k], st["loud"][k] = 99.0, 0.0
            st["rings"][k, 0], st["loud"][k, 0] = 0.0, 1.0
            st["slot"][k] = 1
    st["hit"] *= np.exp(-beats / 1.5)

    # --- how far apart they are, in edges of the walk. 3 is right across the cube
    clue = min(0.16, 0.0016 * s.opened) if not s.drops else 0.10  # the disc slowly stops being round
    want = clue if not chorus else (2.0, 3.0, 1.2 + 0.8 * np.sin(np.pi * ear.beats / 8), 3.0)[act]
    if f.pad["split"].held:
        want = 3.0
    ease("apart", want, 0.45 if chorus else 2.5)
    # Glide in the calm. In the chorus they step on the beat, half an edge at a time, and rest
    if chorus:
        if ear.beat and act != 0:
            st["goal"] += 0.5 if act in (1, 2) else -0.5
        elif ear.beat and ear.beats % 4 == 0:
            st["goal"] += 0.5
    else:
        u = st["goal"] % 6  # to and fro over the front face: its right post, then the beam above
        if u > 2:
            st["way"] = -1.0 if u < 4 else 1.0
        st["goal"] += st["way"] * beats / 24
    st["place"] += (st["goal"] - st["place"]) * (1 - np.exp(-beats / (0.22 if chorus else 1.0)))
    st["wobble"] += beats
    w = st["wobble"]
    two = [_on_walk(st["walk"], st["place"] + side * st["apart"] / 2) for side in (-1, 1)]
    far = []
    for star in two:
        x, y, z = st["xyz"]
        a, b, d = (np.float32(v) for v in star)
        z, d = np.abs(z), np.abs(d)  # the back mirrors the front, so nothing hides from the crowd
        far.append(np.sqrt(np.square(x - a) + np.square(y - b) + np.square(z - d)))

    # --- rings on the move: a note sends one from each star in turn, a kick a fainter one from both
    st["rings"] += beats * (0.85 if chorus else 0.42)
    st["pulse"] *= np.exp(-beats / 0.5)
    send = [0.0, 0.0]
    if h.note or f.pad["ripple"].pressed:
        k = st["turn"] % 2
        st["turn"] += 1
        send[k], st["pulse"][k] = 1.0, 1.0
    if ear.kick and go > 0.3 and st["kick"] > 0.7:
        st["kick"] = 0.0
        send = [max(v, 0.9 if chorus else 0.55) for v in send]
    if ear.snap and go > 0.3 and st["snap"] > 0.7:
        st["snap"] = 0.0
        st["glint"] ^= 1
    ease("open", go * (1.0 if chorus else 0.40 + 0.30 * min(1.0, s.opened / 48)), 0.15 if s.drop else 1.0)
    for k in (0, 1):
        if send[k]:
            j = st["slot"][k] % RINGS
            st["rings"][k, j], st["loud"][k, j] = 0.0, send[k]
            st["slot"][k] += 1

    tint = (c["ice"], c["ice"] * calm + c["rose"] * (1 - calm))
    air = f.knob["air"]
    wide = f.size * f.knob["rings"]
    waves = []
    if calm > 0.05:
        # Its reflection: the same star, dimmer, on the other side of the front, so the sky is never one-sided
        x, y, z = st["xyz"]
        a, b, d = (np.float32(v) for v in two[0])
        r = np.sqrt(np.square(x + a) + np.square(y - b) + np.square(np.abs(z) - np.abs(d)))
        reach = 0.62 + 0.55 * go + 0.5 * st["bass"] * go
        ghost = np.flatnonzero((r < 0.20) | (r < reach) & ((r / 0.34 - 0.20 * w) % 1.0 < 0.26 + 0.12 * st["bass"]))
        rgb[ghost] += (c["deep"] * 0.55 + c["ice"] * 0.25).astype(np.float32) * np.float32(calm * alive * st["come"])
    for k in (0, 1):
        r = far[k]
        # The disc and its still rings: brightest in the middle, each ring fainter, all of it breathing
        breath = 1 + air * calm * (0.06 * np.sin(w * 1.1) + 0.035 * np.sin(w * 2.7 + 1) + 0.05 * ear.air)
        disc = (0.25 + 0.15 * (1 - calm) + 0.10 * st["pulse"][k] + 0.30 * st["hit"]) * breath * (0.4 + 0.6 * st["come"])
        body = r < disc
        faint = np.zeros_like(r)
        for n, (at, power) in enumerate(((0.55, 0.42), (0.88, 0.26), (1.22, 0.16)) if calm > 0.03 else ()):
            shimmer = 1 + 0.35 * air * np.sin(w * (0.9 + 0.5 * n) + 2 * n)
            faint += (np.abs(r - at * breath) < 0.045 * wide) * power * max(0.2, shimmer)
        # Rings that travel: hard bands that thin out with distance
        wave = np.zeros_like(r)
        for j in range(RINGS):
            q, loud = st["rings"][k, j], st["loud"][k, j]
            if q > 4.6 or loud < 0.05:
                continue
            fade = loud * max(0.0, 1 - q / (4.6 if chorus else 2.4))
            if fade < 0.04:
                continue
            band = np.flatnonzero(np.abs(r - np.float32(q)) < (0.115 if chorus else 0.07) * wide)
            wave[band] = np.maximum(wave[band], np.float32(fade))
        waves.append(wave)
        if st["open"] > 0.05:
            # The bass opens the whole pattern: ring after ring, further out and fatter the louder it is
            reach = disc + st["open"] * (0.45 + 1.15 * st["bass"])
            ring = (r / 0.40 - 0.20 * w) % 1.0 < 0.13 + 0.23 * st["bass"]
            seen = np.flatnonzero(ring & (r > disc + 0.06) & (r < reach))
            tone = c["deep"] if k == 0 or not chorus else 0.62 * c["rose"]
            rgb[seen] += (tone * (alive * (0.38 + 0.42 * st["bass"]))).astype(np.float32)
        if k == st["glint"] and st["snap"] < 1.5 and st["open"] > 0.05:
            # A glint: spikes along the three lines through the star, and a tick on every post at its height
            gone = 1 - st["snap"] / 1.5
            long = 2.9 * st["open"] * (1 - np.exp(-st["snap"] / 0.14))
            star = two[k]
            x, y, z = st["xyz"]
            near = [np.abs(x - np.float32(star[0])) < 0.22, np.abs(y - np.float32(star[1])) < 0.22,
                    np.abs(np.abs(z) - np.float32(abs(star[2]))) < 0.22]
            spike = (near[0].astype(np.int8) + near[1] + near[2] >= 2) & (r < long)
            tick = near[1] & (r < 1.5 * long)
            rgb[spike | tick] += (0.45 * tint[k] + 0.35 * c["white"]).astype(np.float32) * (gone * alive)
        level = alive * (0.55 + 0.45 * max(h.level, 1 - calm))
        # while they are one star, their light is shared so it doesn't double up
        share = 0.5 + 0.5 * min(1.0, st["apart"] / 0.3)
        glow = faint * calm * 0.9 * alive * share + wave * (0.85 if chorus else 0.6) * alive
        lit = np.flatnonzero(glow > 0.002)
        rgb[lit] += glow[lit, None].astype(np.float32) * (tint[k] if chorus else 0.6 * c["ice"] + 0.4 * c["deep"]).astype(np.float32)
        far[k] = body * level
    # Two rings crossing make white
    cross = (waves[0] > 0.05) & (waves[1] > 0.05)
    if cross.any() and st["apart"] > 0.6:
        rgb[cross] = c["white"] * min(1.0, alive)
    rgb *= s.light

    # --- the stars themselves, always the brightest thing there is
    for k in (0, 1):
        on = np.flatnonzero(far[k] > 0)
        if len(on):
            core = 0.45 + 0.35 * st["pulse"][k]
            col = np.minimum(1.0, tint[k] * (1 - core) + c["white"] * core)
            rgb[on] = np.maximum(rgb[on] * (1 - s.hero_light), 0) + (far[k][on] * s.hero_light)[:, None].astype(np.float32) * col.astype(np.float32)
