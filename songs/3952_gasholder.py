"""The last gasholder in town being let down. The frame is its iron guide cage, left black, and inside
it hangs a drum in three nested tiers: plum at the bottom, brass, and a dusty rose one on top. They
only show where they pass the four guide posts, as plates that screw round as the drum rises or
sinks. On top of it all lies the crown, a bright rose lid, and it rides the disco strings: each
stab tips it towards another post, so its line stands at four different heights.

In the intro the cage is dark and the lid climbs out of the floor a notch at a time. Breakdowns let
the gas back in: the drum fills to the roof and the lid lights the top square. The drop opens the
valve. A whole tier is swallowed by the one beneath, lands with a bounce, and the bump runs out along
the floor. Every eight bars another goes, until only the lid is left, rose on the floor. From the
second drop it dances its own fall, down, down, down and up again, a tier to each beat.

Under pressure, just before a drop, the full drum goes dark and only its rims and the corners of the lid
glow. Once the valve is open the gas burns: brass bars rush up the posts over the drum and rose waves cross
the roof from the front, a jump on every kick, while the snare lights the guide wheels.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Pad

API = 1
SONG = {"title": "Bring It Down (Da BMR's Club Rework)", "artist": "Simpson Tune", "bpm": 124.97, "seconds": 502}
SWATCHES = {"rose": "#ff5a78", "brass": "#e08a18", "plum": "#6a1290", "lid": "#ff9aa8", "wheel": "#ffe9c4"}
PADS = {"valve": Pad("fire", "rose"), "fill": Pad("hold", "brass")}
TIER = 0.31  # how tall one tier stands, of the frame's height
FLOOR = 0.03


def paint(rgb, k, tone, amount):
    """Add a colour to these lights where there is any, and leave the dark alone."""
    lit = np.flatnonzero(amount > 0.004)
    rgb[k[lit]] += tone * amount[lit].astype(np.float32)[:, None]


def setup(cube):
    at = Place(cube)
    rail = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1) != 1
    legs, base, roof = np.flatnonzero(~rail), np.flatnonzero(rail & (at.up < 0.5)), np.flatnonzero(rail & (at.up > 0.5))

    def small(v, k):
        return np.asarray(v[k], np.float32)

    return {"hero": Hero("stab", 450, 2000), "score": Score(), "legs": legs, "base": base, "roof": roof,
            "up": small(at.up, legs), "x": small(at.x, legs), "z": small(at.z, legs), "arm": small(at.arm, roof),
            "thread": small(4 * at.around + 3.2 * at.up, legs), "rivet": small(at.up, legs) * 34 % 1 < 0.72,
            "over": small(at.x * 0.7 - at.z * 1.5, roof), "gas": 0.0, "rush": 0.0, "press": 0.0, "burn": 0.0,
            "corner": small(at.gaps[:, [0, 1, 4, 5]].min(axis=1), base), "ripple": small((at.x + at.z) * 2.2, base),
            "tall": np.zeros(3), "speed": np.zeros(3), "want": np.zeros(3), "turn": 0.0,
            "tip": np.zeros(2), "tipped": np.zeros(2), "lean": 0, "bumps": [], "down": [True] * 3,
            "swallowed": 0, "scene": -1, "wheels": 0.0, "flash": 0.0, "kick": 9.0}


def render(f, rgb):
    st, c = f.state, f.colour
    legs, base, roof, up = st["legs"], st["base"], st["roof"], st["up"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["bumps"].clear()
        st["speed"][:] = 0
        st.update(swallowed=0, scene=-1)
    storm = s.storm > 0.5
    dance = False

    # --- how many tiers are standing (bottom, middle, top), each 0 to 1 ---
    want = st["want"]
    if s.drop:
        st.update(swallowed=1, scene=s.scene)
        st["tall"][:], st["speed"][:], st["down"] = 1.0, 0.0, [True] * 3  # full to the roof, then let go
    if storm:
        if s.scene != st["scene"] and s.since > 8:  # the valve again
            st["scene"] = s.scene
            st["swallowed"] = st["swallowed"] % 4 + 1
        dance = s.drops >= 2 and s.scene % 2 == 1
        gone = min(3, ear.beats % 4 + 1) if dance and ear.beats % 4 < 3 else 0 if dance else st["swallowed"] % 4
        want[:] = [gone < 3, gone < 2, gone < 1]
    elif not s.drops and s.drive > 0.4:  # the intro: out of the floor, a notch every two bars
        notch = min(3.0, (s.opened // 8 + 1) * 3 / 8)
        want[:] = np.clip(notch - np.arange(3), 0, 1)
    else:  # gas coming back in
        fill = 3 * np.clip(0.25 + s.calm / 40, 0, 1) if s.drive < 0.5 else 3.0
        if s.togo < 32:  # full by the time the valve opens
            fill = max(fill, 3 * (1 - max(0.0, s.togo - 6) / 26))
        want[:] = np.clip(fill - np.arange(3), 0, 1)
    if f.pad["valve"].held or f.pad["valve"].pressed:
        want[:] = 0
        st["speed"][:] = -2
    if f.pad["fill"].held:
        want[:] = 1

    # Falling is heavy and quick and lands with a bounce. Filling is slow, except in the dance.
    dt = min(beats, 0.25)
    before = st["tall"].sum()
    for i in range(3):
        gap = want[i] - st["tall"][i]
        if gap < -0.01 or st["speed"][i] < 0 or st["speed"][i] > 0 and not st["down"][i]:
            st["speed"][i] -= 5.0 * dt
            st["tall"][i] += st["speed"][i] * dt
            if st["tall"][i] <= want[i]:
                st["tall"][i] = want[i]
                hard = -st["speed"][i]
                st["speed"][i] = 0.34 * hard if hard > 0.8 else 0.0
                if st["down"][i]:
                    st["down"][i] = False
                    st["bumps"] = st["bumps"][-3:] + [[0.0, FLOOR + TIER * float(st["tall"].sum())]]
        else:
            st["speed"][i] = 0.0
            st["down"][i] = True
            st["tall"][i] += gap * (1 - np.exp(-dt / (0.22 if dance else 1.6)))
    np.clip(st["tall"], 0, 1.05, out=st["tall"])
    moved = float(st["tall"].sum() - before)
    st["turn"] += 0.30 * moved + (0.045 if storm else 0.02) * beats * (-1 if storm else 1) * (-1 if f.reverse else 1)

    # --- the strings tip the lid towards a post, then another ---
    if h.note:
        st["lean"] += 1
        a = np.pi / 4 + np.pi / 2 * (st["lean"] * 3 % 4 if not storm else st["lean"] * 2 % 4 + st["lean"] // 8 % 2)
        st["tip"][:] = np.cos(a), np.sin(a)
        st["flash"] = 1.0
    st["flash"] *= np.exp(-beats / 0.5)
    st["tipped"] += (st["tip"] * (0.02 + 0.055 * h.level) - st["tipped"]) * (1 - np.exp(-beats / 0.16))
    slope = float(st["tipped"][0]) * st["x"] + float(st["tipped"][1]) * st["z"]

    # Pressure: the last bars before the valve. Burning: from then on, hardest at first
    press = float(np.clip((18 - s.togo) / 10, 0, 1)) if not storm else 0.0
    st["press"] += (press - st["press"]) * (1 - np.exp(-beats / (0.8 if press > st["press"] else 0.1)))
    press = st["press"]
    st["burn"] += (float(storm) * (0.72 + 0.28 * np.exp(-s.since / 24)) - st["burn"]) * (1 - np.exp(-beats / 0.4))
    st["gas"] += 0.10 * beats + 0.22 * ear.kick
    st["rush"] += (st["gas"] - st["rush"]) * (1 - np.exp(-beats / 0.15))

    foot = FLOOR + 0.02 * ear.thump * s.drive
    tops = [float(v) for v in foot + TIER * np.cumsum(st["tall"])]
    crown = tops[2]
    rim = [tops[0] + slope * 0.3, tops[1] + slope * 0.65, tops[2] + slope]
    # --- the drum: riveted plates that screw round the frame ---
    plate = np.where((st["thread"] - 4 * st["turn"]) % 1.0 < 0.55, 1.0, 0.10) * st["rivet"]
    dim = (0.34 + 0.34 * storm + 0.42 * ear.thump * s.drive) * (1 - 0.35 * h.shine) * alive * (1 - 0.8 * press)
    under = foot - 0.1
    for i, name in enumerate(("plum", "brass", "rose")):
        if st["tall"][i] > 0.03:
            on = (up > under + 0.012) & (up < rim[i] - 0.012)
            paint(rgb, legs, c[name], on * plate * (dim * (1.25 if i == 0 else 1.0)))
        under = rim[i]
    # guide wheels on each rim, running on the posts, brighter while they roll
    st["wheels"] += (min(1.0, 14 * abs(moved) / max(dt, 1e-3) / 10) - st["wheels"]) * (1 - np.exp(-dt / 0.3))
    for i in range(2):
        if st["tall"][i + 1] > 0.05:
            wheel = (np.abs(up - rim[i]) < 0.013 * f.size)
            paint(rgb, legs, c["wheel"], wheel * (0.35 + 0.65 * max(st["wheels"], ear.crack * s.drive)) * alive)

    if storm and ear.beat:
        st["kick"] = 0.0
    st["kick"] += beats
    # --- the bump: it runs up the cage from the landing and out along the floor ---
    corner = st["corner"]
    for b in st["bumps"]:
        b[0] += beats
        fade = np.exp(-b[0] / 0.9)
        ring = np.abs(np.abs(up - b[1]) - 0.42 * b[0]) < 0.022
        paint(rgb, legs, c["wheel"], ring * fade * 0.8 * alive)
        slosh = np.abs(corner - 0.5 * b[0]) < 0.07
        paint(rgb, base, c["brass"], slosh * np.exp(-b[0] / 1.6) * alive)
    st["bumps"] = [b for b in st["bumps"] if b[0] < 3]
    # the water the drum stands in, only in the drop, between the kicks
    if storm:
        ripple = st["ripple"] + 3 * st["turn"]
        paint(rgb, base, c["plum"], (ripple % 1 < 0.4) * (0.75 * (1 - ear.thump) + 0.25) * alive)
        # every kick rocks it, and a small wave leaves each corner
        paint(rgb, base, c["brass"], (np.abs(corner - 0.5 * st["kick"]) < 0.045) * 0.9 * alive)
    if st["burn"] > 0.03:
        burn = st["burn"] * (0.55 + 0.45 * ear.thump) * alive
        bars = np.clip((0.34 + 0.12 * ear.rumble - (up * 4.5 + 0.35 * st["x"] - 1.5 * st["rush"]) % 1.0) * 14, 0, 1)
        paint(rgb, legs, c["brass"], bars * (up > crown + 0.05) * burn)
        waves = np.clip((0.40 + 0.15 * ear.rumble - (st["over"] + 1.2 * st["rush"]) % 1.0) * 10, 0, 1)
        paint(rgb, roof, c["rose"], waves * burn * 0.9)
    rgb *= s.light

    # --- the lid, last. At the roof it's the top square, at the bottom it's all there is ---
    line = np.abs(up - rim[2]) < (0.024 + 0.022 * st["flash"]) * f.size
    top = np.clip((crown - 0.86) / 0.06, 0, 1)
    low = np.clip((0.12 - crown) / 0.06, 0, 1)
    shine = (0.40 + 0.60 * h.level) * alive * s.hero_light * (1 - 0.45 * press)
    hot = 0.45 * st["flash"]
    tone = 1.25 * (c["rose"] * (1 - hot) + c["lid"] * hot)
    for k, on in ((legs, line), (roof, top * (st["arm"] > 0.75 - 0.75 * h.level) * (1 - press) + top * press * (st["arm"] < 0.3)), (base, np.full(len(base), low))):
        lit = np.flatnonzero(on)
        lid = (on[lit] * shine).astype(np.float32)[:, None]
        rgb[k[lit]] = rgb[k[lit]] * (1 - 0.9 * lid) + tone * lid
    np.clip(rgb, 0, 1, out=rgb)
    f.light("valve", c["rose"], 0.3 + 0.7 * st["flash"])
