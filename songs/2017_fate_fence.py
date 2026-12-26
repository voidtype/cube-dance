"""Fate as a fencing gang. Three short oak stakes are thumped into the floor at three corners, then one
long one that shakes the ground: short, short, short, long, over and over, with the long one on the next
side each time. Cream wood, a grey sledge that lands on each and lifts away, nothing else lit.
While the beat is running every kick is a blow. In the quiet it's the orchestra's own notes that swing the
sledge, and a long swell raises all four sledges to the top, where they wait.
At the drop the four stakes stand full height, the wire is strung round their tops, and the four-note rap runs
round it as violet current: three short sparks, corner to corner, then one long one that chases the whole way
round and spits down each stake as it passes. The second drop has a wire at the foot too, running backwards.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "3731735_Wolfgang_s_5th_Symphony_Original_Mix", "artist": "", "bpm": 128.0, "seconds": 450}
SWATCHES = {"oak": "#ffd9a0", "end": "#fff3dc", "sledge": "#8fa3b8", "volt": "#7a1cff", "arc": "#d9b8ff"}

ROUND = (7, 3, 2, 6)            # the four corners going round, by the number of the top one
SHORT, LONG = -0.50, 0.95       # how high a stake stands once it's in, metres


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    posts, quake = [], []
    for top in ROUND:
        cx, _, cz = cube.corner_xyz[top]
        idx = np.flatnonzero((np.abs(x - cx) < 0.4) & (np.abs(z - cz) < 0.4))
        posts.append((idx, y[idx].copy(), cube.rng.random(len(idx)).astype(np.float32)))
    # How far round each light of a level ring is, 0 to 4, with a whole number at each corner
    ring = np.zeros(cube.n, np.float32)
    best = np.full(cube.n, 9.0, np.float32)
    for k in range(4):
        a, b = cube.corner_xyz[ROUND[k]][[0, 2]], cube.corner_xyz[ROUND[(k + 1) % 4]][[0, 2]]
        way = (b - a) / 2.6
        u = ((x - a[0]) * way[0] + (z - a[1]) * way[1]) / 2.6
        off = np.abs((x - a[0]) * way[1] - (z - a[1]) * way[0])
        here = off < best - 0.02
        ring[here], best[here] = (k + np.clip(u, 0, 0.999))[here], off[here]
    top, foot = np.flatnonzero(y > 0.98), np.flatnonzero(y < -0.98)
    jag = cube.rng.random((3, cube.n)).astype(np.float32)
    return {"hero": Hero("stab", 150, 1200), "score": Score(), "posts": posts, "ring": ring, "top": top,
            "foot": foot, "wire": (y[top] > 1.24) | (y[top] < 1.06), "jag": jag,
            "step": -1, "side": 0, "hit": np.full(4, 99.0), "tall": np.zeros(4, bool), "up": np.zeros(4),
            "shake": 99.0, "from": 0, "gap": 99.0, "live": False, "clock": 0.0, "runs": 0, "lasted": 0.0,
            "raise": 0.0, "zap": np.zeros(4), "head": 0.0, "volt": 0.0, "rest": 0.0}


def strike(st):
    """The next blow of short, short, short, long."""
    st["step"] = (st["step"] + 1) % 4
    if st["step"] == 0:
        st["side"] = (st["side"] + 1) % 4
        st["up"][:] = 0.0
    k = (st["side"] + st["step"] + 1) % 4
    st["hit"][k], st["tall"][k], st["up"][k] = 0.0, st["step"] == 3, 1.0
    if st["step"] == 3:
        st["shake"], st["from"] = 0.0, k
    st["gap"] = 0.0


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(step=-1, live=False, runs=0, shake=99.0, lasted=0.0, clock=0.0)
        st["up"][:] = 0.0
        st["hit"][:] = 99.0
    alive = min(1.0, 5 * f.energy)
    st["clock"] += beats
    st["gap"] += beats
    st["hit"] += beats
    st["shake"] += beats
    st["zap"] *= np.exp(-beats / 0.45)
    st["volt"] = max(h.level, st["volt"] * np.exp(-beats / 0.4))
    if ear.beat:
        st["clock"] += 0.4 * (round(st["clock"]) - st["clock"])

    # The wire is live from the drop until the weight goes away. A lone chord only makes it spit.
    st["rest"] = st["rest"] + beats if ear.drive < 0.4 else 0.0
    go = s.drop or not st["live"] and ear.beat and ear.drive > 0.6 and (s.drops > 0 or s.opened > 256)
    if go and not (st["live"] and st["clock"] < 8):
        st.update(live=True, clock=0.0, lasted=0.0)
        st["zap"][:] = 1.0
    if st["live"]:
        was, st["lasted"] = st["lasted"], st["lasted"] + beats
        if was < 12 <= st["lasted"]:
            st["runs"] += 1
        if st["rest"] > 1 and st["lasted"] > 3.5:
            st["live"], st["step"] = False, -1
            st["up"][:] = 0.0
    live, t = st["live"], max(0.0, st["clock"])
    second = st["runs"] >= 2 or st["runs"] == 1 and st["lasted"] < 12
    scene = int(t // 32) % 4 if live else 0
    work = not live or scene == 2                       # the gang is back at it in the third part

    # --- the blows
    if work and ear.drive > 0.5:
        if ear.beat:
            strike(st)
    elif work and h.note and alive > 0.3:
        if st["gap"] > 1.6:                             # after a rest the phrase starts again
            st["step"] = -1
        strike(st)
    swell = (1.0 if st["gap"] > 2 and f.energy > 0.2 else 0.0) * (not live) * (ear.drive < 0.5)
    st["raise"] += (swell - st["raise"]) * (1 - np.exp(-beats / (3.0 if swell else 0.3)))

    # --- stakes and sledges
    for k, (idx, y, grain) in enumerate(st["posts"]):
        if work and st["up"][k] > 0:
            age, tall = st["hit"][k], st["tall"][k]
            top = (LONG if tall else SHORT) + 0.40 * np.exp(-age / 0.10)
            wood = y < top
            fresh = np.exp(-age / 0.5)
            tone = (0.26 + 0.75 * fresh) * (0.70 + 0.30 * (grain > 0.35))
            out = c["oak"] * (wood * tone)[:, None]
            out += c["end"] * ((np.abs(y - top + 0.05) < 0.05) * (0.35 + 0.8 * fresh))[:, None]
            lift = top + 0.02 + 1.3 * max(0.0, age - 0.25) ** 1.5          # the sledge comes away again
            block = (y > lift) & (y < lift + (0.42 if tall else 0.30))
            out += c["sledge"] * (block * (0.45 + 0.8 * fresh))[:, None]
            rgb[idx] += out * alive
        elif live:
            post = np.floor((y + 1.4) * 5).astype(int) % 4 < 2             # standing, with the ties showing
            rgb[idx] += c["oak"] * (post * (y < 1.0) * (0.11 + 0.45 * ear.thump))[:, None] * alive
        if st["raise"] > 0.02:
            at = -0.9 + 1.95 * st["raise"]
            tremble = 0.03 * np.sin(f.t * 40 + k) * st["raise"]
            rgb[idx] += c["sledge"] * ((np.abs(y - at - tremble) < 0.20) * (0.5 + 0.8 * h.level) * alive)[:, None]
        z = st["zap"][k]
        if z > 0.03:                                    # current spitting down a stake
            crack = np.abs(grain - (f.t * 9 + y * 0.8) % 1.0) < 0.16
            rgb[idx] += (c["volt"] * 1.2 + c["arc"] * (0.9 * crack)[:, None]) * ((y > 1.1 - 2.5 * (1 - z)) * z * alive)[:, None]

    # --- the ground shaking under the long one
    if st["shake"] < 3 and work:
        foot, age = st["foot"], st["shake"]
        far = np.abs((st["ring"][foot] - st["from"] + 2) % 4 - 2)
        front = age * 1.5
        crest = np.clip(1.5 - np.abs(far - front) / 0.16, 0, 1) + 0.6 * np.clip(1.5 - np.abs(far - front + 0.5) / 0.10, 0, 1)
        rgb[foot] += c["sledge"] * (np.minimum(crest, 1.2) * np.exp(-age / 1.4) * 1.3 * alive)[:, None]

    # --- the wire
    if live:
        bar, first = t % 4, int(t // 4) % 4
        jag = st["jag"][int(f.t * 24) % 3]
        power = 0.75 + 0.45 * st["volt"]
        lines = [(st["top"], 1)]
        if second or scene in (1, 3):
            lines.append((st["foot"], -1))
        for idx, way in lines:
            ring = st["ring"][idx]
            hot = np.zeros(len(idx), np.float32)
            white = np.zeros(len(idx), np.float32)
            for k in range(3):                          # three short
                age = bar - 0.5 * k
                if 0 <= age < 1.2:
                    d = np.abs((ring - way * (first + k) + 2) % 4 - 2)
                    on = d < 0.30
                    hot += on * np.exp(-age / 0.45)
                    white += on * (jag[idx] > 0.55) * np.exp(-age / 0.18)
            if bar >= 1.5:                              # and one long, all the way round
                head = first + 3 + 4.0 * (bar - 1.5) / 2.2
                behind = (head - ring * way) % 4 if way > 0 else (head + ring) % 4
                gone = 4.0 * (bar - 1.5) / 2.2
                tail = np.clip(1 - behind / 1.7, 0, 1) * (behind < gone)
                fade = np.clip((4.0 - bar) / 0.3, 0, 1)
                hot += tail * fade
                white += ((behind < 0.16) * 1.0 + (behind < 0.9) * (jag[idx] > 0.86) * 0.8) * (behind < gone) * fade
                if way > 0:
                    now = int(np.floor(head))
                    if now != st["head"]:
                        st["zap"][now % 4] = 1.0
                    st["head"] = now
            thin = st["wire"] if way > 0 else True
            rgb[idx] += c["sledge"] * (0.16 * thin * np.ones(len(idx)))[:, None] * alive
            rgb[idx] += (c["volt"] * (1.35 * power * np.minimum(hot, 1))[:, None]
                         + c["arc"] * (power * np.minimum(white, 1.2))[:, None]) * alive
        if h.note:                                      # each stab earths itself down a stake
            st["zap"][(first + int(bar)) % 4] = 1.0
    rgb *= min(s.light, s.hero_light)
