"""Dragon Of The Darkness Flame. Linen binds the left forearm. A violet bruise
climbs under it with each growl and the snare shakes loose a length of cloth.
The last strip flies off at the drop. A black dragon edged in purple fire
bites its way round the front, leaving scallops of flame where its spine was.
It comes home in smoke, then breaks out with two heads pulling apart."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Dragon Of The Darkness Flame", "artist": "Tsuruda", "bpm": 176.0, "seconds": 245}
SWATCHES = {"linen": "#ffdfb4", "bruise": "#6004df", "fire": "#b21bff", "eye": "#f5baff"}
KNOBS = {"fang": Knob(1, 0.45, 1.8), "twist": Knob(1, 0.4, 1.9)}
PADS = {"shed": Pad("fire", "linen"), "unleash": Pad("hold", "fire")}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32) / 1.3
    # Unroll the front and rear squares from the left wrist, clockwise.
    u = np.where(
        np.abs(x) > np.abs(y),
        np.where(x < 0, 0.5 + 0.5 * y, 2.5 - 0.5 * y),
        np.where(y > 0, 1.5 + 0.5 * x, 3.5 - 0.5 * x),
    )
    bridge = cube.rails & (np.abs(z) < np.abs(x))
    # Parallel rods share many identical cross-sections. Shade each only
    # once. The four braces keep individual pixels for the smoke texture.
    ridge = (np.maximum(abs(x), abs(y)) + abs(z)) > 1.84
    flags = (z > 0).astype(int) + 2 * (y > 0) + 4 * (x > 0) + 8 * ridge + 16 * cube.diagonals
    key = np.where(bridge, -1 - np.arange(cube.n), 32 * np.rint(u * 100000).astype(int) + flags)
    _, keep, index = np.unique(key, return_index=True, return_inverse=True)
    return dict(
        score=Score(),
        hero=Hero("bass", 52, 230),
        index=index.reshape(-1),
        palette=np.zeros((len(keep), 3), np.float32),
        u=u[keep],
        depth=(1 - z[keep]) * 0.5,
        face=(~bridge & (z > 0))[keep],
        back=(~bridge & (z < 0))[keep],
        bridge=bridge[keep],
        up=y[keep] > 0,
        side=x[keep] > 0,
        grain=cube.rng.random(cube.n).astype(np.float32)[keep],
        ridge=ridge[keep],
        cross=cube.diagonals[keep],
        clock=0.0,
        head=0.8,
        jump=0.0,
        beat=0,
        hot=0.0,
        low=0.0,
        kick=9.0,
        rip=9.0,
        loose=[],
        coils=0.0,
        wound=0,
        releases=0,
    )


def add(rgb, tone, amount):
    amount = amount.astype(np.float32, copy=False)
    for k in range(3):
        rgb[:, k] += amount * tone[k]


def render(f, rgb):
    v, c = f.state, f.colour
    output, rgb = rgb, v["palette"]
    rgb.fill(0)
    if f.discontinuity:
        v.update(
            hero=Hero("bass", 52, 230),
            clock=0.0,
            head=0.8,
            jump=0.0,
            beat=0,
            hot=0.0,
            low=0.0,
            kick=9.0,
            rip=9.0,
            loose=[],
            coils=0.0,
            wound=0,
            releases=0,
        )
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt / s.span
    v["clock"] += b
    # The sub returns during the build. Keep winding until the chorus
    # if there is a phrase map. With no map follow the heard drop.
    phrase = f.track.phrase if f.track else None
    release = s.drop and (not phrase or phrase.kind == "chorus" or s.togo < 0.45)
    if release:
        v["releases"] += 1
        v.update(head=0.94, beat=e.beats, coils=1.0, jump=0.32, hot=1.0, wound=0, loose=[])
    n = e.beats - v["beat"]
    twin = v["releases"] % 2 == 0 and v["releases"] > 0
    roar = min(1.0, max(0.0, (11 - s.since) / 3)) if v["releases"] else 0.0
    go = max(s.drive, roar)
    build = min(1.0, max(0.0, 1 - s.togo / 12))
    hunting = f.pad["unleash"].held or (v["releases"] and (roar or (s.calm < 5 and build < 0.7)))
    v["coils"] += (float(bool(hunting)) - v["coils"]) * (1 - np.exp(-b / (0.23 if hunting else 1.4)))
    fire = float(v["coils"])
    v["kick"] = 0.0 if e.kick or s.drop else v["kick"] + b
    v["rip"] = 0.0 if e.snap else v["rip"] + b
    v["low"] += (e.rumble - v["low"]) * (1 - np.exp(-b / 0.18))
    v["hot"] *= np.exp(-b / 0.48)
    if h.note:
        v["jump"] += 0.16 + 0.21 * h.pitch
        v["hot"] = 1.0
    if (e.snap and fire < 0.6) or f.pad["shed"].pressed:
        v["wound"] = (v["wound"] + 1) % 7
        v["loose"] = v["loose"][-2:] + [[0.0, 0.97 - 0.073 * v["wound"]]]
    way = (-1 if (n // 16 + twin) % 2 else 1) * (-1 if f.reverse else 1)
    bite = v["jump"] * (1 - np.exp(-b / 0.14))
    v["jump"] -= bite
    if not f.freeze:
        v["head"] = (
            float(v["head"] + way * (bite + b * (0.09 + 0.17 * go + 0.24 * v["low"]) * f.knob["twist"])) % 4
        )
    t, u = v["clock"], v["u"]
    front, back, bridge = v["face"], v["back"], v["bridge"]
    low, hot = float(v["low"]), float(v["hot"])
    # A kick punches out along the two bottom braces, the snare tears
    # the top ones from the far end. The holes in the smoke follow hats.
    d = v["depth"]
    punch = np.clip((0.26 - abs(d - 1.32 * v["kick"])) * 14, 0, 1)
    rip = np.clip((0.23 - abs(d - 1 + 1.65 * v["rip"])) * 14, 0, 1)
    dupe = v["side"] == (n // 8 % 2)
    ash = np.sin(15 * d - 2 * t + dupe * np.float32(2.2))
    haze = (ash > 0.66 - 0.20 * low) * (v["grain"] < 0.65 + 0.3 * e.air)
    add(rgb, c["bruise"], bridge * dupe * haze * (0.25 + 0.58 * go + 0.28 * roar))
    add(rgb, c["fire"], bridge * ~v["up"] * punch * (0.5 + 0.62 * go))
    add(rgb, c["linen"], bridge * v["up"] * rip * (0.4 + 0.55 * go))
    # Unwrapping the forearm, each turn slipped by a fraction of a strip.
    cuff = 1 - fire
    if cuff > 0.01:
        reach = 1.13 - 0.061 * v["wound"] - 0.26 * build
        phase = 7 * u + np.float32(0.28) * v["ridge"] + 0.19 * np.sin(7 * u + t) + 0.26 * low
        phase -= np.floor(phase)
        cloth = (phase < 0.44) & front & (u < reach)
        nerve = 0.52 + 0.32 * np.sin(1.08 * t) + 0.19 * h.pitch
        pulse = np.clip((0.34 - abs(u - float(nerve))) * 6, 0, 1)
        add(rgb, c["linen"], cloth * cuff * (0.48 + 0.28 * pulse))
        add(rgb, c["fire"], front * (phase > 0.73) * (u < 1.1) * (0.17 + 0.87 * pulse + 0.4 * hot) * cuff)
        # The shadow on the far arm swells into the shape of the captive.
        mark = abs(u - float(2.4 + 0.4 * np.sin(0.54 * t)))
        mark = np.minimum(mark, 4 - mark)
        add(
            rgb,
            c["bruise"],
            (front | (back & v["ridge"]))
            * (mark < 0.32 + 0.36 * low)
            * (np.sin(25 * mark - 3 * t) > 0.15)
            * (0.48 + 0.44 * go)
            * cuff,
        )
        add(rgb, c["fire"], front * (abs(mark - 0.21 - 0.34 * low) < 0.063) * cuff * (0.6 + 0.35 * hot))
    for strip in v["loose"]:
        strip[0] += b
        a, start = strip
        tail = (start - u - 0.27 * a * a) % 4
        add(rgb, c["linen"], front * (tail < 0.36 + 0.16 * a) * (1 - tail * 0.9) * max(0.0, 1 - a / 2.7))
    v["loose"] = [q for q in v["loose"] if q[0] < 2.7]

    # A real dark bite between a pair of fangs and the first vertebra.
    # The belly and the dorsal spines slide on separate rods of the truss.
    if fire > 0.01:
        heads = 2 if twin != (s.scene % 3 == 1) else 1
        lag = way * (v["head"] - u)
        lag += np.float32(4) * (lag < 0)
        if heads == 2:
            other = -way * ((2 - v["head"]) % 4 - u)
            other += np.float32(4) * (other < 0)
            lag = np.minimum(lag, other)
        scale = lag * (4.5 if n // 8 % 2 else 3.4) + 0.38 * np.sin(5 * lag - 2 * t)
        throat = 0.24 + 0.12 * low + 0.11 * hot
        spine = (lag > throat) & (lag < 1.22 + 0.64 * go + 0.43 * roar)
        scale -= np.floor(scale)
        ribs = scale < 0.37 + 0.14 * low
        rim = spine & (ribs ^ v["ridge"]) & (scale < 0.76)
        add(rgb, c["bruise"], (front | (back & v["ridge"])) * spine * ribs * fire * (0.62 + 0.28 * go))
        add(rgb, c["fire"], front * rim * fire * (0.69 + 0.43 * low + 0.32 * roar))
        add(rgb, c["fire"], back * (lag < 0.16 + 0.43 * low) * fire * 0.62)
        if s.since < 8 and roar:
            peel = (u - 0.84 - (-1 if twin else 1) * s.since * 0.83) % 4
            add(rgb, c["linen"], front * (peel < 0.59) * roar * (1 - peel) * 0.9)
        jaws = (lag < 0.105 * f.knob["fang"]) | (abs(lag - throat) < 0.048 * f.knob["fang"])
        rgb[front & (lag < throat)] *= 0.06
        add(rgb, c["eye"], front * jaws * (0.78 + 0.54 * hot) * fire)
        # The eye and the mouth read even when the head crosses the fist.
        add(rgb, c["eye"], front * (abs(lag - 0.06) < 0.032) * fire)
    # The knuckles strike together. A crack splinters the upper corners.
    add(
        rgb,
        c["fire"],
        front * (abs(u - 3.5 - 0.26 * float(np.sin(t))) < 0.08 + 0.24 * e.thump) * (0.34 + 0.72 * e.thump) * go,
    )
    add(rgb, c["eye"], front * v["up"] * v["cross"] * dupe * e.crack * go)
    rgb *= (0.82 + 0.36 * roar) * (1 - 0.67 * build) * s.light * min(1.0, 0.19 + 3 * f.energy)
    np.take(rgb, v["index"], axis=0, out=output, mode="clip")
