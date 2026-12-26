"""The sieve of Eratosthenes, run on a wireframe. The twelve edges are one long number line: ten hard
square lights to an edge, 1 to 120, along the floor, up and down the posts and round the roof.

The kicks count it out, two numbers a beat, until the row stands complete in pale aqua. In the
breakdowns a red pencil hops through it: every second light out, then every third, every fifth, every
seventh, and then the row is dealt again. The arpeggio is the hero: each note jumps a white comb one
place along what's left, and the comb's spacing is itself a prime, so the rhythm doesn't come round
again. At the drop only the primes are standing, magnesium white, and the line is pulled through the
frame a number a beat. The crossed-out ones come back between them as deep blue shade, one family at a
time. Later scenes join the twin primes into bars, turn the gaps into a barcode, and from the second
drop two lines run against each other and light only where they disagree.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Pad

API = 1
SONG = {"title": "Strobe (Victor Ruiz Remix) (Radio Edit) (Clean) 1A 130", "artist": "Deadmau5", "bpm": 130.0, "seconds": 386}
SWATCHES = {"aqua": "#7ff2dc", "magnesium": "#f2f7ff", "shade": "#0a18e0", "pencil": "#ff2408"}
PADS = {"strike": Pad("fire", "pencil"), "primes": Pad("hold", "magnesium")}
PER, N = 10, 120
# The number line's way round the frame, corner to corner. Bits are x 4, y 2, z 1.
WAY = ((0, 4), (4, 5), (5, 1), (1, 0), (0, 2), (6, 4), (5, 7), (3, 1), (3, 2), (2, 6), (6, 7), (7, 3))
RULES = (2, 3, 5, 7)
COMBS = (5, 7, 3, 11)
REACH = 700


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    side = (p >= 0).astype(int)
    number = np.zeros(cube.n, int)
    frac = np.zeros(cube.n, np.float32)
    for k, (a, b) in enumerate(WAY):
        ax = {4: 0, 2: 1, 1: 2}[a ^ b]
        mine = axis == ax
        for j, bit in enumerate((4, 2, 1)):
            if j != ax:
                mine &= side[:, j] == bool(a & bit)
        along = np.clip((p[mine, ax] + 1) / 2, 0, 0.9999)
        if b < a:
            along = 0.9999 - along
        number[mine] = k * PER + (along * PER).astype(int)
        frac[mine] = np.abs(along * PER % 1 - 0.5)
    n = np.arange(REACH + N + 4)
    prime = n > 1
    for q in range(2, 30):
        prime[q * q::q] = False
    # both primes of a pair and the number between them
    pair = np.flatnonzero(prime[:-2] & prime[2:])
    only = np.zeros_like(prime)
    for d in range(3):
        only[pair + d] = True
    return {"hero": Hero("lead", 300, 900), "score": Score(), "number": number, "frac": frac,
            "n": n, "prime": prime, "twin": only, "bar": np.cumsum(prime) % 2 == 1,
            "struck": np.zeros(N, bool), "red": np.zeros(N, np.float32), "comb": np.zeros(N, np.float32),
            "count": 0, "fresh": np.zeros(N, np.float32), "rule": 0, "head": -8.0, "k": 0, "q": 0,
            "pull": 0, "half": False, "blue": np.zeros(N, np.float32)}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    line = np.arange(N)
    if f.discontinuity:
        st["struck"][:] = False
        st["red"][:] = st["comb"][:] = st["fresh"][:] = st["blue"][:] = 0
        st.update(rule=0, head=-8.0, count=0)
    alive = min(1.0, 3 * f.energy)
    storm = s.storm > 0.5 or f.pad["primes"].held
    for name, long in (("red", 0.55), ("comb", 0.5), ("fresh", 0.8), ("blue", 0.6)):
        st[name] *= np.exp(-beats / long)

    # --- counting the row out, two numbers a beat ---
    if s.drops or s.drive < 0.4 and s.calm > 2:
        st["count"] = N
    elif ear.beat and st["count"] < N:
        st["fresh"][st["count"]:st["count"] + 2] = 1
        st["count"] += 2
    there = line < st["count"]

    # --- the pencil: 16 numbers a beat, then a breath, then the next rule ---
    if f.pad["strike"].pressed:
        st["head"] = 0.0
    if not storm and st["count"] >= N:
        was = st["head"]
        st["head"] += 16 * beats
        passed = (line >= was) & (line < st["head"])
        if st["rule"] < len(RULES):
            q = RULES[st["rule"]]
            hit = passed & ((line + 1) % q == 0) & (line + 1 != q)
            st["red"][hit] = 1
            st["struck"] |= hit
        else:  # all struck: deal the row again
            st["fresh"][passed & st["struck"]] = 1
            st["struck"] &= ~passed
        if st["head"] > N + 64:
            st["head"], st["rule"] = 0.0, (st["rule"] + 1) % (len(RULES) + 1)
    if s.drop:
        st["struck"][:] = False
        st.update(rule=0, head=-8.0, pull=0, half=False)
        st["red"][:] = 0

    # --- the arpeggio: a comb with a prime number of teeth between, one place on for each note ---
    left = there & ~st["struck"] if not storm else np.ones(N, bool)
    if h.note:
        st["k"] += 1
        if st["k"] % 16 == 0:
            st["q"] += 1
        q = COMBS[st["q"] % 4]
        st["comb"] *= 0.25
        st["comb"][left & ((line * (1 if st["q"] % 2 else -1) + st["k"]) % q == 0)] = 1

    dots = np.zeros((N, 3), np.float32)
    wide = np.full(N, 0.27, np.float32)
    quiet = 1 - 0.55 * h.shine
    if not storm:
        still = left * (0.21 + 0.12 * ear.thump * s.drive) * quiet
        dots += c["aqua"] * still[:, None]
        dots += c["aqua"] * st["fresh"][:, None]
        dots += c["magnesium"] * (0.6 * st["fresh"] ** 3)[:, None]
        dots += c["pencil"] * (1.1 * st["red"])[:, None]
        wide += 0.16 * (st["red"] > 0.35) + 0.12 * (st["fresh"] > 0.4)
    else:
        # The line is pulled through by the beat, and in the barcode by the half beat
        scene = (s.scene + 3 * (s.drops >= 2)) % 4
        step = ear.beat
        if scene == 2 and st["half"] and f.audio.beat >= 0.5:
            step, st["half"] = True, False
        if ear.beat:
            st["half"] = True
        if step:
            st["pull"] = (st["pull"] + (-1 if f.reverse else 1)) % REACH
        num = 1 + line + st["pull"]
        prime = st["prime"][num]
        if ear.beat:  # one family of the crossed-out comes back as shade
            q = (3, 2, 5, 7)[ear.beats % 4]
            st["blue"][(num % q == 0) & ~prime] = 1
        hit = 0.40 + 0.60 * ear.thump
        blue = 0.55 * st["blue"]
        white = prime * hit
        if scene == 1:  # twins hold hands
            twin = st["twin"][num]
            white = np.where(twin, hit, 0.18 * prime)
            wide[twin] = 0.51
        elif scene == 2:  # the gaps between them, as a barcode
            bar = st["bar"][num]
            blue = 0.42 * bar * (0.6 + 0.4 * ear.rumble)
            wide[bar] = 0.51
        elif scene == 3:  # a second line pulled the other way
            other = st["prime"][1 + (N - 1 - line) + st["pull"]]
            white = (prime ^ other) * hit
            blue = blue * ~(prime | other)
            wide += 0.05
        land = np.clip(1 - s.since / 3, 0, 1)
        wide = np.where(prime & (scene != 2), np.maximum(wide, 0.36 + 0.15 * (land > 0)), wide)
        dots += c["shade"] * (blue * (1 - 0.4 * h.shine))[:, None]
        dots += c["magnesium"] * (white * np.maximum(quiet, land) * (0.85 + 0.35 * land))[:, None]
    rgb += (dots[st["number"]] * (st["frac"] < wide[st["number"]] * f.size)[:, None]) * alive
    rgb *= s.light
    # the hero, last
    tone = c["aqua"] if storm else c["magnesium"]
    comb = st["comb"][st["number"]] * (st["frac"] < 0.40 * f.size)
    on = comb * (0.35 + 0.65 * h.level) * alive * s.hero_light
    rgb *= (1 - 0.8 * np.minimum(on, 1))[:, None]
    rgb += tone * (1.15 * on)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
    f.light("strike", c["pencil"], 0.3 + 0.7 * float(st["red"].max()))
