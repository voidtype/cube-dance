"""The gas that barks. The posts are tall glass tubes with a match at the mouth: a blue flame falls the full
height with a whoop, pinching to a thin hot disc as it goes, and leaves grubby yellow sulphur on the glass.
Woo goes one front tube, hoo goes the one opposite, and where a flame hits the bottom the yellow is spat out
along the floor. In the quiet there is only a slow flame at a time, and before a drop only the matches shiver.
At the drop all four tubes go off out of turn with the flames bouncing back up, and the roof ring is blown
clean off its corners, hangs in the air and slams back on. Between those the flame breaks out of the glass
and races round the front face, and after the second drop there are two of them, racing each other round.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Song 2 (Tookie Tookie Remix) - Blur", "artist": "", "bpm": 172.0, "seconds": 178}
SWATCHES = {"gas": "#0a3cff", "hot": "#b4ecff", "sulphur": "#c79a00", "match": "#ff7a18"}

TUBES = ((-1, 1), (1, 1), (1, -1), (-1, -1))    # front left, front right, back right, back left
TURN = (0, 2, 1, 3, 1, 2, 0, 3)                 # who goes off when it's out of turn
SLOTS = 14


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    grain = cube.rng.random(cube.n).astype(np.float32)
    tubes = []
    for sx, sz in TUBES:
        idx = np.flatnonzero((x * sx > 0.95) & (z * sz > 0.95))
        spat = np.flatnonzero(cube.rails & (y < -0.9) & ((x * sx > 0) & (z * sz > 0.95) | (x * sx > 0.95) & (z * sz > 0)))
        far = 1 - np.minimum(x[spat] * sx, z[spat] * sz) / 1.3     # 0 at the tube's foot, 1 halfway along
        tubes.append((idx, np.clip((1.35 - y[idx]) / 2.7, 0, 1), grain[idx], spat, far))
    roof = np.flatnonzero(cube.rails & (y > 0.9))
    out = np.minimum(np.abs(x[roof]), np.abs(z[roof])) / 0.95      # 0 mid-rail, 1 where the corner piece starts
    face = np.flatnonzero(z > 0.95)
    fx, fy = x[face], y[face]
    side = np.argmin(np.stack((np.abs(fx + 1.15), np.abs(fy + 1.15), np.abs(fx - 1.15), np.abs(fy - 1.15))), axis=0)
    lap = np.choose(side, (1.35 - fy, 1.35 + fx, 1.35 + fy, 1.35 - fx)) / 2.7
    lap = (side + np.clip(lap, 0, 0.999)).astype(np.float32)       # down the left, along the floor, up, back
    return {"hero": Hero("voice", 330, 1200), "score": Score(), "tubes": tubes, "roof": roof, "out": out,
            "front": np.where(z[roof] > 0.95, 1.0, 0.5), "face": face, "lap": lap, "tick": 0, "turn": 0,
            "where": np.zeros(SLOTS, int), "age": np.full(SLOTS, 99.0), "takes": np.ones(SLOTS),
            "up": np.zeros(SLOTS, bool), "power": np.zeros(SLOTS), "bounce": np.zeros(SLOTS, int), "next": 0,
            "soot": np.zeros(4), "spit": np.full(4, 99.0), "blown": 99.0, "race": 0.0, "racing": 0.0,
            "quiet": 0.0, "flash": np.zeros(4)}


def light_tube(st, tube, takes, power, bounce=0, up=False):
    k = st["next"]
    st["next"] = (k + 1) % SLOTS
    st["where"][k], st["age"][k], st["takes"][k] = tube, 0.0, takes
    st["power"][k], st["bounce"][k], st["up"][k] = power, bounce, up


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["age"][:] = st["spit"][:] = st["blown"] = 99.0
        st["soot"][:] = st["flash"][:] = 0.0
        st.update(racing=0.0, quiet=0.0)
    alive = min(1.0, 5 * f.energy)
    was = st["age"] / st["takes"]
    st["age"] += beats
    st["spit"] += beats
    st["blown"] += beats
    st["quiet"] += beats
    st["soot"] *= np.exp(-beats / 6)
    st["flash"] *= np.exp(-beats / 0.5)

    hard = ear.drive > 0.5 and s.drive > 0.4
    wild = hard and s.storm > 0.6
    scene = s.scene % 4 if s.drops else 0
    race = wild and s.since >= 32 and scene % 2 == 1
    coming = s.togo < 8                                  # only the matches, shivering

    # --- what sets them off
    if s.drop:
        for tube in range(4):
            light_tube(st, tube, 0.5 + 0.2 * tube, 1.2, bounce=3)
        st["blown"], st["turn"] = 0.0, 0
    elif ear.beat and hard and not coming:
        st["tick"] += 1
        n = st["tick"]
        if wild:
            light_tube(st, TURN[n % 8], 0.9, 1.0, bounce=2)
            if n % 2:
                light_tube(st, n // 2 % 2, 0.9, 0.9, bounce=1)
            if n % 4 == 0:
                st["blown"] = 0.0
        else:
            light_tube(st, n % 2, 1.3, 0.85, bounce=0)
            if n % 4 == 3:
                light_tube(st, 2 + n // 4 % 2, 1.3, 0.8, bounce=1)
        st["quiet"] = 0.0
    if h.note and alive > 0.3:                           # woo on one side, hoo on the other
        st["turn"] ^= 1
        st["flash"][st["turn"]] = 1.0
        if not hard and (not coming or s.togo > 4) and st["quiet"] > 0.9:
            light_tube(st, st["turn"], 2.6, 1.0)
            st["quiet"] = 0.0

    # --- flames that reach the end spit along the floor, and some come back up
    now = st["age"] / st["takes"]
    for k in np.flatnonzero((was < 1) & (now >= 1)):
        tube = st["where"][k]
        if not st["up"][k]:
            st["spit"][tube] = 0.0
            st["soot"][tube] = min(1.0, st["soot"][tube] + 0.45)
        if st["bounce"][k] > 0:
            light_tube(st, tube, st["takes"][k], st["power"][k] * 0.8, st["bounce"][k] - 1, not st["up"][k])

    # --- the tubes
    flicker = 0.75 + 0.25 * np.sin(f.t * 31)
    for tube, (idx, down, grain, spat, far) in enumerate(st["tubes"]):
        blue = np.zeros(len(idx), np.float32)
        white = np.zeros(len(idx), np.float32)
        for k in np.flatnonzero((st["where"] == tube) & (now < 1.8)):
            u, power = now[k], st["power"][k]
            way = 1 - down if st["up"][k] else down
            behind = u ** 1.5 - way
            thick = 0.05 + 0.33 * (1 - min(u, 1.0))      # it pinches as it goes
            passed = behind >= 0
            blue += passed * (power * 0.62 * np.exp(-np.maximum(behind, 0) / 0.5) * min(1.0, (1.8 - u) / 0.7))
            white += (passed & (behind < thick)) * power
        glass = 0.9 * st["flash"][tube] if hard else 0.0  # the voice lights the whole tube, in rings
        if glass > 0.03:
            white += glass * 0.8 * (np.floor(down * 9 + 0.5) % 2 < 1)
        mouth = (down < 0.10) * (0.10 + (0.75 * flicker + 0.4 * h.level) * (coming or not hard)) * (tube < 2)
        soot = (1.0 if tube < 2 else 0.4) * st["soot"][tube] * (0.10 + 0.24 * ear.rumble) * (0.5 + 0.5 * (grain > 0.4))
        rgb[idx] += (c["gas"] * np.minimum(blue, 1.0)[:, None] + c["hot"] * np.minimum(white, 1.1)[:, None]
                     + c["match"] * mouth[:, None] + c["sulphur"] * soot[:, None]) * alive
        age = st["spit"][tube]
        if age < 3:
            edge = 1 - np.exp(-age / 0.45)
            lit = (far < edge) * (0.30 + 0.9 * (far > edge - 0.3)) * np.exp(-age / 0.7)
            rgb[spat] += c["sulphur"] * (1.2 * lit * alive)[:, None]

    # --- the roof, blown off its corners. It hangs, then falls back on
    age = st["blown"]
    if age < 4:
        size = 0.30 + 0.68 * abs(1 - min(age / 1.9, 2.0)) ** 1.6
        bar = st["out"] < size
        ends = bar & (st["out"] > size - 0.16)
        glow = 0.22 + 0.9 * np.exp(-age / 0.5) + 0.35 * ear.crack
        rgb[st["roof"]] += (c["hot"] * (bar * glow * 0.75 * st["front"])[:, None]
                            + c["match"] * (ends * 0.8 * st["front"])[:, None]) * alive

    # --- the flame that got out, going round the front
    st["racing"] += (race - st["racing"]) * (1 - np.exp(-beats / 0.4))
    st["race"] = (st["race"] + beats) % 4
    if st["racing"] > 0.03:
        face, lap = st["face"], st["lap"]
        rgb[face] *= 1 - 0.55 * st["racing"]
        for back in range(2 if s.drops > 1 else 1):
            behind = (st["race"] + lap - 1) % 4 if back else (st["race"] - lap) % 4
            tail = np.clip(1 - behind / 2.2, 0, 1) ** 1.5
            rgb[face] += ((c["sulphur"] if back else c["gas"]) * (1.1 * tail)[:, None]
                          + c["hot"] * ((behind < 0.42) * 1.0)[:, None]) * (st["racing"] * alive)
    rgb *= min(s.light, s.hero_light) if not coming else max(s.light, 0.75 * s.hero_light)
