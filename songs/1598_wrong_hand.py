"""Two molecules that are mirror images try to shake hands. A coral one turns on the left face of the cube and a
turquoise one on the right: four stubby arms each, a different length for each arm, lit where the frame cuts them, and
wound opposite ways. Whenever the voice calls, both reach out along the rails between them, and it is always the wrong
hand: two arms on two different rails that slide past each other, stop, and go home. Later they get close enough to
bump elbows, with a white tick.

At the drop the turquoise one turns inside out like a glove, a hard edge running through it that flips its winding and
its colour, both hands meet on the one top rail and clasp in a white knot. Then the pair spins round the join like a
two-coloured propeller. Every eight bars the handshake changes: hand over hand down the four rails, both turning as one
shaft, the propeller again. In the second drop they shake with two hands at once and swap sides."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hello", "artist": "Yue", "bpm": 174.0, "seconds": 194}
SWATCHES = {"coral": "#ff4a30", "turquoise": "#00d2b4", "knot": "#fff2e0", "lining": "#ffb000"}
RAILS = ((1, 1), (1, -1), (-1, -1), (-1, 1))   # the four rails that join left to right, as signs of y and z
ARMS = np.array([0.36, 0.17, 0.27, 0.11]) / 2  # half widths of the arms in quarter turns: this is what makes a left and a right


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    x, y, z = xyz.T
    rails = [np.flatnonzero((np.abs(y - 1.18 * a) < 0.26) & (np.abs(z - 1.18 * b) < 0.26)) for a, b in RAILS]
    faces = [np.flatnonzero(x < -1.0), np.flatnonzero(x > 1.0)]
    turn = (np.arctan2(y, z) / (2 * np.pi) % 1.0).astype(np.float32)
    join = np.arctan2(x, 1.45 - y) / np.pi  # -0.5 to 0.5: the bearing below the middle of the top edge
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "at": Place(cube), "x": x / 1.33, "rails": rails,
            "faces": faces, "turn": [turn[k] for k in faces], "depth": [y[k] / 1.33 for k in faces],
            "join": join.astype(np.float32), "reach": np.hypot(x, y - 1.3) / 2.6, "y": y / 1.33, "z": z / 1.33,
            "clock": 0.0, "wind": 0.0, "spin": 0.0, "try": 99.0, "turns": 0, "bump": 0.0, "grip": 0.0}


def ramp(v):
    return np.clip(v, 0, 1)


def ease(v):
    v = min(max(v, 0.0), 1.0)
    return v * v * (3 - 2 * v)


def molecule(turn, wind, hand):
    """Four arms of four sizes round a face. ``hand`` 1 or -1 is which way round they are in order."""
    t = (hand * turn * 4 - wind) % 4.0
    k = np.floor(t).astype(int) % 4
    return ramp((ARMS[k] - np.abs(t % 1.0 - 0.5)) * 24), k


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x = s.ear, st["x"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["try"], st["bump"] = 99.0, 0.0
    st["clock"] += beats
    st["try"] += beats
    st["bump"] *= np.exp(-beats / 0.5)
    raging = s.drops > 0 and s.storm > 0.45
    second = s.drops > 0 and s.drops % 2 == 0
    scene = (s.scene + (1 if second else 0)) % 3 if raging else -1
    st["grip"] = 1.0 if ear.beat else st["grip"] * np.exp(-beats / 0.4)
    two = (c["coral"], c["turquoise"])

    # --- the two bodies. They turn a notch at a time while they think, and freely once they hold hands
    kick = 0.25 * np.exp(-(st["clock"] % 4.0) / 0.5)
    st["wind"] += beats * ((0.25 if scene == 1 else 0.125) if raging else 0.02 + 0.10 * kick * 4)
    body_light = 0.34 + 0.22 * ear.thump if raging and scene != 1 else 0.55 + 0.35 * ear.thump
    for i in (0, 1):
        k = st["faces"][i]
        hand = 1 if i == 0 else -1
        paint = two[i ^ (1 if second and raging else 0)]
        if raging and i == 1:
            # the glove: a line runs down it, and behind the line it is the other way round
            line = 1.15 - 1.5 * s.since
            before, _ = molecule(st["turn"][i], st["wind"], -1)
            after, _ = molecule(st["turn"][i], st["wind"], 1)
            done = st["depth"][i] > line
            arms = np.where(done, after, before)
            if line > -1.2:
                seam = ramp((0.16 - np.abs(st["depth"][i] - line)) * 14)
                rgb[k] += seam[:, None] * c["lining"]
        else:
            arms, _ = molecule(st["turn"][i], st["wind"], hand)
        rgb[k] += (arms * body_light)[:, None] * paint

    # --- the drop: holding hands, whatever is not the hands themselves
    if scene == 0:
        # a propeller round the middle of the top edge: one blade coral, one turquoise
        st["spin"] += beats * (0.25 + 0.10 * st["grip"])
        for i in (0, 1):
            bearing = (st["join"] - st["spin"] - i + 1.0) % 2.0 - 1.0      # half turns
            blade = ramp((0.14 - np.abs(bearing)) * 22) * (st["reach"] > 0.10)
            rib = 0.45 + 0.55 * ((st["reach"] * 6 - st["clock"]) % 1.0 < 0.6)
            rgb *= 1 - blade[:, None]
            rgb += (blade * rib * (0.75 + 0.4 * st["grip"]))[:, None] * two[i]
    elif scene == 2:
        # a slow cartwheel: the line between the two leans right over, so each has the other's place
        a = st["clock"] * np.pi / 16
        lean = x * np.cos(a) + st["y"] * np.sin(a)
        for i, sign in ((0, -1), (1, 1)):
            cap = ramp((sign * lean - 0.93 + 0.10 * st["grip"]) * 16)
            rgb += (cap * (0.6 + 0.35 * st["grip"]))[:, None] * two[i]
    rgb *= s.light

    # --- the hero: the voice, and the hands it sends out
    loud = s.hero_light
    if raging:
        step = int(s.since // (4 if scene == 1 else 32 if scene == 0 else 8)) if scene else 0
        holds = [step % 4] + ([(step + 2) % 4] if second or scene == 1 else [])
        shut = ease(s.since / 0.9) if s.since < 32 and s.scene == 0 else 1.0
        for n in holds:
            k = st["rails"][n]
            shake = 0.09 * np.sin(s.since * np.pi) if shut >= 1 else 0.0
            for i, sign in ((0, -1), (1, 1)):
                mine = sign * (x[k] - shake)
                arm = ramp((mine - 1.0 + shut) * 30)
                fingers = 0.35 + 0.65 * ((mine * 5 - 0.5 * s.since) % 1.0 < 0.65)
                rgb[k] *= 1 - arm[:, None]
                rgb[k] += (arm * fingers * loud * (0.55 + 0.6 * h.level))[:, None] * two[i ^ int(second)]
            if shut >= 1:
                knot = ramp((0.13 + 0.12 * h.level + 0.05 * st["grip"] - np.abs(x[k] - shake)) * 26) * loud
                rgb[k] = rgb[k] * (1 - knot[:, None]) + (knot * 1.2)[:, None] * c["knot"]
        return
    if h.note and st["try"] > 3.5:
        st["try"] = 0.0
        st["turns"] += 1
    age = st["try"]
    if age < 4.5:
        close = 0.78 + 0.34 * ((st["turns"] % 4) / 3)    # each try comes nearer, and the last goes past the middle
        out = ease(age / 0.9) * (1 - ease((age - 2.6) / 1.4)) * close
        if close > 1.05 and 0.9 <= age < 0.9 + 2 * beats + 1e-6:
            st["bump"] = 1.0
        left = st["turns"] % 4
        for i, sign in ((0, -1), (1, 1)):
            n = left if i == 0 else (left + 1 + st["turns"] // 4 % 3) % 4  # never the same rail
            k = st["rails"][n]
            wag = 0.05 * np.sin(age * 9) * (0.9 < age < 2.6)
            mine = sign * x[k]
            arm = ramp((mine - 1.0 + out + wag) * 30)
            tip = ramp((0.16 - np.abs(mine - 1.08 + out + wag)) * 30) * (out > 0.1)
            rgb[k] += (arm * loud * (0.45 + 0.55 * h.level))[:, None] * two[i]
            rgb[k] += (tip * loud * (0.45 + 0.6 * h.level + st["bump"]))[:, None] * (c["knot"] * 0.7 + two[i] * 0.3)
