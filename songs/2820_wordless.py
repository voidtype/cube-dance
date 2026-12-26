"""Two speech bubbles with nothing in them. A cream outline swells out from the front left post, waits
and shrinks away blank; then a slate-blue one does the same from the right. Three dots tick inside,
stop, and tick again. Everything else is dead black. At the drop they stop trying: both balloons are
open at once, drifting into each other, and the one place they share fills with solid garnet, beating.
It slides from post to post across the front. In the second half they lean, circle and nearly part,
and the garnet itself does the talking: it splits into three dots.
Whatever they don't say echoes: empty outlines spread from the balloons over the rest of the cube, a jump
on every kick and thicker with the bass, and on the snare three dots tick on both front posts at once."""
import numpy as np
from cube_dance.songkit import Hero, Score, TAU

API = 1
SONG = {"title": "Wordless (with Halogenix)", "artist": "Noisia", "bpm": 172, "seconds": 351}
SWATCHES = {"cream": "#ffe9c4", "slate": "#3f6fd0", "garnet": "#d1001c", "ember": "#ff3a30"}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    front = z > 1.0
    idx = np.flatnonzero(front)
    fx, fy = x[idx], y[idx]
    # Along the front frame from the middle of a post, up or down it and then in along the beam
    edge = np.where(np.abs(fx) > 1.0, np.abs(fy), 1.3 + 1.3 - np.abs(fx)).astype(np.float32)
    return {"hero": Hero("stab", 150, 900), "score": Score(), "x": x, "y": y, "z": z,
            "idx": idx, "fx": fx, "fy": fy, "edge": edge, "left": fx < 0, "post": np.abs(fx) > 1.0,
            "beam": (np.abs(fx) < 0.95) & (fy > 1.0),
            "size": np.zeros(2), "turn": 0, "held": 0.0, "count": 0, "tick": np.zeros(3), "beat": 0.0,
            "drift": 0.0, "pulse": 0.0, "dots": 0.0, "push": 0.0, "spread": 0.0,
            "away": [np.sqrt((x - 1.3 * k) ** 2 + (0.8 * y) ** 2 + (z - 1.3) ** 2) for k in (-1, 1)],
            "behind": np.flatnonzero(~front), "spots": np.flatnonzero((z > 1.0) & (np.abs(x) > 1.0)
                                                                    & (np.abs((np.abs(y) - 0.2) % 0.4 - 0.2) < 0.1) & (np.abs(y) < 0.6))}


def echo(gap, push, wide):
    """Outlines, one behind another, spreading outward."""
    return np.clip((wide - np.abs((gap / 0.46 - push) % 1.0 - 0.5) * 2) * 9, 0, 1)


def render(f, rgb):
    v, c, h = f.state, f.colour, f.state["hero"]
    s = v["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        v["size"][:] = 0
        v["tick"][:] = 0
        v["held"] = v["beat"] = 0.0
    alive = min(1.0, 6 * f.energy)
    storm = float(np.clip((s.storm - 0.42) / 0.35, 0, 1))  # no garnet until they stop trying
    ear = s.ear
    v["beat"] += beats
    v["pulse"] = 1.0 if ear.kick else v["pulse"] * np.exp(-beats / 0.55)

    v["push"] += 0.5 * ear.kick + 0.06 * beats
    v["spread"] += (v["push"] - v["spread"]) * (1 - np.exp(-beats / 0.15))
    hush = float(np.clip((s.togo - 1) / 9, 0.1, 1))  # they hold their breath before a drop

    # --- taking turns to say nothing --------------------------------------------------
    talk = float(np.clip(1.25 - 1.7 * storm, 0, 1)) * alive
    turn = v["beat"] % 32  # sixteen beats each
    who, into = int(turn // 16), turn % 16
    goal = np.zeros(2)
    goal[who] = 1.0 if into < 12 else 0.0
    goal[1 - who] = 0.0 if into < 12 else 0.5  # the other one draws breath as this one gives up
    if s.drops and s.calm < 1:  # between two drops they talk over each other
        goal[:] = 1.0 if into < 13 else 0.3
    for i in range(2):
        pace = 1.6 if goal[i] > v["size"][i] else 1.0
        v["size"][i] += (goal[i] - v["size"][i]) * (1 - np.exp(-beats / pace))
    speaking = 3 < into < 11.5
    if (ear.beat or h.note) and v["held"] <= 0 and speaking:
        v["count"] += 1
        if v["count"] % 6 < 3:  # tick, tick, tick, then think about it for as long again
            v["tick"][v["count"] % 6] = 1.0
        v["held"] = 0.8
    v["held"] -= beats
    v["tick"] *= np.exp(-beats / 0.9)
    if talk > 0.01:
        part = np.zeros((len(v["idx"]), 3), np.float32)
        for i, name in enumerate(("cream", "slate")):
            half = v["left"] if i == 0 else ~v["left"]
            reach = 2.42 * v["size"][i]
            if reach < 0.03:
                continue
            within = np.clip((reach - v["edge"]) * 30, 0, 1) * half
            lip = np.clip(1.5 - np.abs(v["edge"] - reach) / 0.09, 0, 1) * half
            # a hollow line: faint where it has been, sharp where it is going
            blank = np.abs(v["fy"]) < 0.62
            line = within * np.where(v["post"] & blank, 0.0, 0.34 + 0.12 * h.level) + lip * (0.9 * min(1.0, 3 * v["size"][i]))
            part += c[name] * line[:, None]
            if i == who or s.drops and s.calm < 1:
                for k in range(3):
                    dot = np.clip(1.5 - np.abs(v["fy"] - 0.4 * (k - 1)) / 0.085, 0, 1) * v["post"] * half
                    part += c[name] * (dot * (0.10 + 1.2 * v["tick"][k]) * min(1.0, v["size"][i] * 1.4))[:, None]
        rgb[v["idx"]] += part * talk
        back = v["behind"]
        for i, name in enumerate(("cream", "slate")):  # what wasn't said goes on down the sides
            if v["size"][i] > 0.05:
                far = v["away"][i][back]
                ring = echo(far, v["spread"], 0.16 + 0.22 * ear.rumble) * (far < 0.4 + 2.2 * v["size"][i]) * np.clip(1.25 - 0.3 * far, 0, 1)
                on = np.flatnonzero(ring > 0.02)
                rgb[back[on]] += c[name] * (ring[on] * (0.35 + 0.25 * v["pulse"]) * talk * hush)[:, None]

    # --- both at once -------------------------------------------------------------------
    if storm > 0.02:
        x, y, z = v["x"], v["y"], v["z"]
        v["drift"] += beats / 16
        a = TAU * v["drift"]
        open_ = min(1.0, 0.72 + s.since * 1.2)
        late = s.drops % 2 == 0
        mode = (s.scene + 2 * late) % 4
        slide = 1.05 * np.sin(a)
        if mode == 1:    # they lean on each other, one high and one low
            off = np.array([0.52, 0.55 * np.cos(a * 0.5), 0.0])
        elif mode == 2:  # they circle, and what they share turns with them
            off = np.array([0.72 * np.cos(a), 0.25, 0.72 * np.sin(a)])
            slide *= 0.4
        else:
            off = np.array([0.66 + 0.12 * np.cos(2 * a), 0.0, 0.0])
        mid = np.array([slide, 0.15 * np.sin(0.5 * a), 0.95 if mode != 2 else 0.6])
        r = (1.62 + 0.10 * v["pulse"]) * open_
        gaps = []
        for sign in (-1, 1):
            p = mid + sign * off
            gaps.append(np.sqrt((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) - r)
        one, two = gaps
        both = np.maximum(one, two)
        shared = np.clip(-both * 40, 0, 1)
        rim = np.clip(1.5 - np.abs(both) / 0.045, 0, 1)
        if mode == 3:  # the garnet comes apart into three dots, and still says nothing
            v["dots"] += (1.0 - v["dots"]) * (1 - np.exp(-beats / 2))
        else:
            v["dots"] *= np.exp(-beats / 0.7)
        if v["dots"] > 0.02:
            third = np.abs(((np.where(np.abs(x) > 1.0, y, x) + 1.3) / 0.8667) % 1.0 - 0.5)
            shared = shared * np.where(third < 0.5 - 0.22 * v["dots"], 1.0, 1 - v["dots"])
        beat = 0.62 + 0.38 * v["pulse"]
        rgb += c["garnet"] * (shared * beat * storm)[:, None] + c["ember"] * (rim * shared * 0.9 * storm * v["pulse"])[:, None]
        near = np.minimum(one, two)
        ring = echo(near, v["spread"], 0.22 + 0.24 * ear.rumble + 0.10 * v["pulse"]) * (near > 0.08) * np.clip(1.1 - 0.22 * near, 0.3, 1)
        ring *= (0.42 + 0.38 * v["pulse"]) * storm
        for name, mine in (("cream", one <= two), ("slate", one > two)):
            on = np.flatnonzero((ring > 0.02) & mine)
            rgb[on] += c[name] * ring[on][:, None]
        rgb[v["spots"]] += c["cream"] * (0.9 * ear.crack * storm)
        for gap, other, name in ((one, two, "cream"), (two, one, "slate")):
            line = np.clip(1.5 - np.abs(gap + 0.05) / 0.075, 0, 1) * (other > 0)
            hollow = np.clip(-gap * 40, 0, 1) * (other > 0) * (0.05 + 0.05 * h.level)
            rgb += c[name] * ((line * (0.85 + 0.3 * h.level) + hollow) * storm)[:, None]
    rgb *= s.light
