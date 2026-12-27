"""Everything You Have Done. The printer remembers the actual strikes.
Its carriage hammers out a green record, one pitched mark at a time.
Kick by kick the lines feed down two tractor belts. The drop ejects the
page, tears it sideways and hits the red ribbon. On the return two copies
print from opposite ends and an old page runs backwards between them."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Everything You Have Done", "artist": "MEDUZA/GENESI", "bpm": 125.0, "seconds": 156}
SWATCHES = {
    "ink": "#08e998",
    "carbon": "#009b66",
    "red": "#ff1328",
    "dark": "#c00216",
    "pin": "#defff0",
    "hot": "#ffd3c9",
}
KNOBS = {"carriage": Knob(1, 0.5, 2.0), "type": Knob(1, 0.6, 1.38)}
PADS = {"eject": Pad("fire", "hot"), "duplicate": Pad("toggle", "ink")}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    across = abs(x) < abs(z)
    p = np.flatnonzero(cube.posts)
    lane = (abs(x[p]) > 1.14).astype(int) + 2 * (abs(z[p]) > 1.14)
    return dict(
        score=Score(),
        hero=Hero("lead", 303, 963),
        x=x,
        z=z,
        top=np.flatnonzero(cube.rails & across & (y > 0) & (z > 0)),
        belt=np.flatnonzero(cube.rails & ~across & (y > 0)),
        out=np.flatnonzero(cube.rails & (y < 0)),
        line=np.where(across, x, z),
        pins=np.flatnonzero(cube.corners),
        lace=cube.diagonals,
        up=y > 0,
        p=p,
        lane=lane,
        down=(1 - y[p]) * 5,
        near=z > 0,
        records=np.zeros((16, 4), np.float32),
        history=np.zeros(12, np.float32),
        count=0,
        paper=0.0,
        wanted=0.0,
        head=0.0,
        strike=9.0,
        kick=9.0,
        snap=9.0,
        cut=9.0,
        pitch=0.5,
        slot=-1,
        impulse=0.0,
        flip=1,
        stamp=0,
        red=False,
        start=0,
        side=1,
        bass=0.0,
        blink=0.0,
    )


def print_on(rgb, i, tone, a):
    k = np.flatnonzero(a > 0.015)
    rgb[i[k]] += tone * a[k, None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(
            hero=Hero("lead", 303, 963),
            count=0,
            paper=0.0,
            wanted=0.0,
            head=0.0,
            strike=9.0,
            kick=9.0,
            snap=9.0,
            cut=9.0,
            pitch=0.5,
            slot=-1,
            impulse=0.0,
            flip=1,
            stamp=0,
            red=False,
            start=0,
            side=1,
            bass=0.0,
            blink=0.0,
        )
        v["records"].fill(0)
        v["history"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt / s.span
    if s.drop or f.pad["eject"].pressed:
        v.update(cut=0.0, red=True, head=0.0, side=1, start=e.beats)
    if (s.calm > 6 or s.togo < 16) and s.since > 20 and v["cut"] > 8:
        v["red"] = False
    n = e.beats - v["start"]
    mirror = n // 8 % 2
    reverse = n // 16 % 2
    second = s.drops >= 2
    act = (s.scene + int(second)) % 4
    twin = f.pad["duplicate"].active or (v["red"] and (second or act == 2))
    v["cut"] += b
    cut = v["cut"]
    blast = min(1.0, max(0.0, (10 - cut) * 0.5))
    go = max(s.drive, blast)
    ink, shade, pin = (c["red"], c["dark"], c["hot"]) if v["red"] else (c["ink"], c["carbon"], c["pin"])
    v["kick"] += b
    v["snap"] += b
    v["strike"] += b
    v["history"] *= np.exp(-b / 2.4)
    v["blink"] *= np.exp(-b / 0.32)
    low = float(max(e.rumble, f.audio.bass))
    v["bass"] += (low - v["bass"]) * (1 - np.exp(-b / 0.14))
    bass = float(v["bass"])
    if e.snap:
        v["flip"] *= -1
        v["snap"] = 0.0
    if e.kick or s.drop:
        v["kick"] = 0.0
        v["wanted"] += 1 + int(act == 3 and mirror)
        v["count"] += 1
        v["records"][v["count"] % 16] = 0
        v["records"][v["count"] % 16, (n + mirror) % 4] = 0.68
    k, clap = v["kick"], v["snap"]
    phase = f.audio.beat if getattr(f.audio, "beat_confidence", 0.0) > 0.4 else k % 1
    sub = int(phase * 4)
    # The bass hammers individual pins between kicks. Silence leaves a hole.
    if sub != v["slot"]:
        v["slot"] = sub
        if sub and low > 0.19:
            v["records"][v["count"] % 16, (sub + mirror) % 4] = min(1.0, 0.28 + low)
            v["impulse"] += 0.055 * low
    new = h.note or (h.on and abs(h.pitch - v["pitch"]) > 0.185 and v["strike"] > 0.25)
    if new:
        v.update(strike=0.0, pitch=float(h.pitch), blink=1.0)
        v["impulse"] += 0.12 + 0.17 * float(h.pitch)
        v["stamp"] = int(round(11 * v["head"]))
        v["history"][v["stamp"]] = 1.0
        v["records"][v["count"] % 16, int(3.99 * v["pitch"])] = 1.0
    step = v["impulse"] * (1 - np.exp(-b / 0.075))
    v["impulse"] -= step
    if not f.freeze:
        v["head"] += v["side"] * (step + b * (0.048 + 0.105 * go)) * f.knob["carriage"] * (-1 if f.reverse else 1)
        if not 0 <= v["head"] <= 1:
            v["head"] = 1 - abs(v["head"] % 2 - 1)
            v["side"] *= -1
    v["paper"] += (v["wanted"] - v["paper"]) * (1 - np.exp(-b / 0.095))
    slip = float(v["wanted"] - v["paper"])
    # The teeth catch the paper on the kick. On ejection the last green
    # lines shoot off the bottom ahead of a solid red margin.
    i = v["p"]
    front = v["near"][i]
    right = v["x"][i] > 0
    row = v["down"]
    if reverse or second:
        row = np.where(right, 10 - row, row)
    if act == 3:
        row = abs(row - 5) * 2
    pos = row + slip
    ix = np.floor(pos).astype(int)
    frac = pos - ix
    lane = (v["lane"] + right * 2 + mirror) % 4
    strength = v["records"][(v["count"] - ix) % 16, lane]
    if twin:
        strength = np.maximum(strength, v["records"][(v["count"] - ix) % 16, 3 - lane])
    inside = frac < (0.34 + 0.145 * bass) * f.knob["type"]
    sprocket = (frac < 0.25) & (v["lane"] >= 2)
    old = (row > cut * 6) if cut < 2 else np.zeros_like(front)
    paper = np.maximum(strength * inside, 0.59 * sprocket) * np.where(front, 1.0, 0.08 + 0.38 * go)
    print_on(rgb, i, ink, paper * (~old) * (0.62 + 0.44 * go))
    print_on(rgb, i, c["ink"], paper * old)
    print_on(rgb, i, pin, (abs(row - cut * 6) < 1.08) * blast)
    # The signature bass rips a moving block out of each margin.
    teeth = abs(row - (1 + 7 * bass if mirror else 9 - 7 * bass))
    print_on(rgb, i, ink, (teeth < 0.51 + 0.37 * bass) * front * (0.41 + 0.58 * go))

    i = v["out"]
    r = abs(v["line"][i])
    wheel = abs(r - (0.91 - 1.24 * min(0.72, k)))
    dots = (r * 6 + 0.25 * sub) % 1 < 0.3
    print_on(rgb, i, shade, dots * (0.32 + 0.45 * bass) * (v["z"][i] > -0.6))
    print_on(rgb, i, ink, (wheel < 0.17) * max(0.0, 1 - k) * (0.63 + 0.5 * go))
    # Clap slashes across the paper. The offbeat hat catches the holes
    # in the feed rails, swapping between long and short perforations.
    i = v["belt"]
    gap = v["z"][i] * v["flip"] + 1 - 3 * clap
    hat = min(1.0, e.air * 3.2) * max(0.0, 1 - abs(phase - 0.52) * 5.4)
    print_on(rgb, i, pin, ((v["z"][i] * (5 if mirror else 3)) % 1 < 0.43) * hat)
    print_on(rgb, i, ink, (abs(gap) < 0.27) * (0.46 + 0.64 * go))
    i = v["pins"]
    high = v["up"][i]
    face = v["near"][i]
    diagonal = v["lace"][i]
    latch = (v["x"][i] > 0) == bool((n // 2 + mirror) % 2)
    print_on(rgb, i, shade, face * diagonal * (high ^ latch) * (0.37 + 0.5 * bass))
    print_on(rgb, i, ink, (~high) * face * (~diagonal) * (latch | (blast > 0.1)) * max(0.0, 1 - k * 1.75) * go)
    print_on(rgb, i, pin, high * face * diagonal * (~latch) * max(0.0, 1 - clap * 2.5))
    if blast:
        print_on(rgb, i, ink, (~diagonal) * latch * (face | (~high)) * blast * 0.73)
        i = v["out"]
        edge = abs(v["line"][i] - v["flip"] * (1 - 2 * (cut % 1)))
        print_on(rgb, i, pin, (edge < 0.28) * blast)
    rgb *= s.light * (0.21 + 0.79 * min(1.0, max(0.0, s.togo / 9)))

    i = v["top"]
    x = (v["x"][i] + 1) * 0.5
    slot = np.minimum(11, np.maximum(0, (x * 12).astype(int)))
    mark = abs(x * 12 - slot - 0.5) < 0.31
    print_on(rgb, i, ink, mark * v["history"][slot] * s.hero_light)
    dot = abs(x - v["head"])
    if twin:
        dot = np.minimum(dot, abs(x + v["head"] - 1))
    # The struck character stays behind as the carriage springs onward.
    print_on(rgb, i, pin, (dot < 0.074 * f.knob["type"]) * (0.7 + 0.46 * h.level) * s.hero_light)
    print_on(rgb, i, pin, (slot == v["stamp"]) * v["blink"] * 1.36 * s.hero_light)
    rgb *= min(1.0, 0.23 + f.energy * 3)
