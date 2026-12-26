"""The chalk outline of a dog on a black floor, drawn in one thick line across the front of the cube. It plays dead on its
back: a dim line along the bottom, four stubby legs in the air, two ears, while a yellow tail thumps the floor on the
off-beat and a police-blue beacon swings past on one side. When the big kick lands it's up, all at once: the two front
posts are its legs, solid white, its back is the whole top rail, and the tail is an entire yellow post that wags from
one back corner to the other. It rakes blue claw marks across the floor, one leg scratching, chalk dust coming down,
then chases its own tail round the front, then scratches with both paws. When the kick goes it drops dead again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Last Night A DJ Killed My Dog", "artist": "Mr. Oizo", "bpm": 125.03, "seconds": 268}
SWATCHES = {"chalk": "#FFFDF0", "dust": "#B8B4A4", "police": "#0A28FF", "claw": "#2A6CFF", "marker": "#FFC814"}
WAKES = (30.0, 184.0)  # about where the song steps up a gear, for when the deck says where we are


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    front, low, high = z > 0.7, y < -0.7, y > 0.7
    left, right = x < -0.7, x > 0.7
    # walk goes round the front face: up the left post, along the top, down the right post, back along the floor
    rail = np.abs(y) >= np.abs(x)
    walk = np.where(rail, np.where(y > 0, 1 + (x + 1) / 2, 3 + (1 - x) / 2),
                    np.where(x < 0, (y + 1) / 2, 2 + (1 - y) / 2)).astype(np.float32)
    n = np.flatnonzero
    return {"hero": Hero("bass", 50, 420), "score": Score(fade=False), "x": x, "y": y, "z": z, "count": len(x),
            "legs": (n(front & left), n(front & right)), "back": n(high & (z > 0.9)), "ground": n(front & low),
            "ears": n(high & (z > 0.9) & (np.abs(np.abs(x + 0.55) - 0.33) < 0.11)),
            "tails": (n(~front & (z < -0.7) & left), n(~front & (z < -0.7) & right)),
            "rakes": n(low & (z > -0.3) & ~(front & (left | right))), "face": n(front), "walk": walk[front],
            "beacon": n(left & ~low & ~front), "lane": at.lane.astype(np.float32),
            "thump": (n(low & right & (z > -0.35)), n(low & front & (x > 0.15))),
            "age": 0.0, "weight": 0.0, "most": 1e-4, "light": 99.0, "up": False, "since": 0.0, "rise": 0.0,
            "now": 0.0, "side": 0, "wagged": True, "jump": 0.0, "dust": 0.0, "fall": 0.0, "run": 0.0, "lamp": 0.0,
            "leap": 0.0, "stroke": [9.0, 9.0], "clock": 0.0, "acts": 0, "hits": 0}


def wake(v, f, s, beats):
    """The dog gets up when the big kick lands. Judged by the very low end alone. True as it happens."""
    a = f.audio
    v["age"] += f.dt
    v["since"] += beats
    v["light"] += beats
    low = float(a.bass)
    if a.wave is not None and len(a.wave) >= 64:
        mono = np.asarray(a.wave).mean(axis=1)
        low = float(np.sqrt(np.square(np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)[7:32])).sum())) / len(mono)
    v["most"] = max(low, v["most"] * np.exp(-f.dt / 200), 1e-4)
    climbing = low > 1.15 * v["weight"]
    v["weight"] = low
    heavy = low > 0.42 * v["most"]
    gap = v["light"]
    if heavy:
        v["light"] = 0.0
    where = f.track.elapsed if f.track and f.track.elapsed is not None else None
    due = where is not None and any(-0.2 < where - t < 2.6 for t in WAKES)
    fresh = heavy and climbing and gap > 0.4
    v["hits"] = v["hits"] + 1 if fresh and gap < 2.5 else 1 if fresh else v["hits"]
    ready = v["age"] > 10 or where is not None and where > WAKES[0] + 3 and v["age"] > 1  # a song's first bumps aren't it
    lands = fresh and ready and (gap > 2.5 or due or v["hits"] > 7)
    if lands and not v["up"]:
        v.update(up=True, since=0.0, leap=1.0, dust=1.0, acts=0)
        return where
    if lands and gap > 2.5 and v["since"] > 12:  # the kick went and came back: it jumps again and does something else
        v.update(leap=1.0, dust=1.0, acts=v["acts"] + 1)
    if v["up"] and v["light"] > 2.2 and v["since"] > 3:
        v.update(up=False, since=0.0)
    # four beats before it's due, it lies down to be ready
    if where is not None and any(0 < t - where < 4 * s.span for t in WAKES) and v["up"]:
        v.update(up=False, since=0.0)
    return where


def render(f, rgb):
    v, c = f.state, f.colour
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z = v["x"], v["y"], v["z"]
    if f.discontinuity:
        v.update(age=0.0, weight=0.0, most=1e-4, light=99.0, up=False, since=0.0, rise=0.0, dust=0.0, leap=0.0, stroke=[9.0, 9.0], acts=0, hits=0)
    where = wake(v, f, s, beats)
    alive = min(1.0, 4 * f.energy)
    act = (int(v["since"] // 32) + v["acts"]) % 4
    doing = ("scratch", "chase", "both", "chase")[act] if v["up"] else "lie"
    up = v["up"]
    v["rise"] += (float(up) - v["rise"]) * (1 - np.exp(-beats / (0.10 if up else 0.35)))
    rise = float(v["rise"])
    v["leap"] *= float(np.exp(-beats / 1.5))
    if h.note:
        v["jump"] = 1.0
    v["jump"] = float(v["jump"] * np.exp(-beats / 0.35))

    # --- the off-beat, for the tail
    v["now"] += beats
    if ear.beat:
        v["now"], v["wagged"] = 0.0, False
    if v["now"] > 0.5 and not v["wagged"]:
        v["side"], v["wagged"] = 1 - v["side"], True

    # --- the beacon on the left, swinging past once every two beats
    v["lamp"] = (v["lamp"] + beats / 2) % 1
    if not up or doing == "chase":
        idx = v["beacon"]
        sweep = 1.5 * np.sin(2 * np.pi * v["lamp"])
        if np.cos(2 * np.pi * v["lamp"]) > 0:  # it only shows on the way round, not on the way back
            lit = idx[np.abs(z[idx] - sweep) < 0.42]
            rgb[lit] = c["police"] * float(0.9 * alive)

    chalk = c["chalk"]
    if doing == "lie":
        # flat on its back: a dim line along the floor, stubby legs in the air, two ears
        soon = where is not None and any(0 < t - where < 4 * s.span for t in WAKES)
        quiet = 0.30 if soon or v["light"] > 3 and s.opened > 8 else 0.42 + 0.30 * max(v["jump"], 0.6 * h.level)
        body = quiet * (0.3 + 0.7 * alive)
        rgb[v["ground"]] = chalk * float(body)
        for k, idx in enumerate(v["legs"]):
            kick = 0.22 * v["jump"] * (1 if k == v["side"] else 0.2)
            rgb[idx[y[idx] < -0.38 + kick]] = chalk * float(body)
        for idx in v["tails"]:
            rgb[idx[y[idx] < -0.45]] = chalk * float(0.6 * body)
        if rise < 0.5:  # the tail thumps the floor, this way and that
            rgb[v["thump"][v["side"]]] = c["marker"] * float((0.55 if soon else 0.95) * (0.3 + 0.7 * alive))
    elif doing == "chase":
        # round and round the front, its nose always just behind its own tail
        v["run"] = (v["run"] + 0.5 * beats) % 4
        idx = v["face"]
        back = (v["run"] - v["walk"]) % 4  # how far behind the nose, in edges
        gait = 0.10 * np.sin(4 * np.pi * v["run"])
        gone = np.zeros(len(idx), bool)
        for a in (0.42, 1.30 + gait, 1.75 - gait):  # the gaps that make it a head, a chest and a rump
            gone |= np.abs(back - a) < 0.05
        dog = (back < 2.5) & ~gone
        rgb[idx[dog]] = chalk * float((0.62 + 0.25 * v["jump"]) * alive)
        rgb[idx[back < 0.37]] = chalk * float(alive)
        rgb[idx[np.abs(back - 3.1) < 0.40]] = c["marker"] * float(alive)
    else:
        full = (0.50 + 0.50 * max(np.exp(-v["light"] / 0.9), v["leap"])) * alive  # each kick jolts it
        top = -1.05 + 2.2 * rise
        rgb[v["back"]] = chalk * float(full * min(1.0, rise * 1.3) * (0.9 if doing == "both" else 1.0))
        for k, idx in enumerate(v["legs"]):
            # the leg that scratches is off the ground on the beat
            lift = 0.75 * np.exp(-v["stroke"][k] / 0.35) if v["stroke"][k] < 1.5 else 0.0
            rgb[idx[(y[idx] < top) & (y[idx] > -1.05 + lift)]] = chalk * float(full)
        ears = v["ears"]
        rgb[v["back"]] *= 0.75
        rgb[ears] = chalk * float(alive)
        rgb[v["tails"][v["side"]]] = c["marker"] * float(alive)  # the whole post is its tail
        if v["leap"] > 0.3:  # both ways at once as it lands
            rgb[v["tails"][1 - v["side"]]] = c["marker"] * float(v["leap"] * alive)

    # --- claws. A paw rakes the floor every half beat, or both do on the beat
    v["stroke"] = [min(9.0, t + beats) for t in v["stroke"]]
    v["clock"] += beats
    paws = doing in ("scratch", "both")
    if ear.beat:
        v["clock"] = 0.0
        if paws and rise > 0.4:
            v["stroke"][0] = 0.0
            if doing == "both":
                v["stroke"][1] = 0.0
            v["dust"] = min(1.0, v["dust"] + 0.35)
    elif doing == "scratch" and rise > 0.4 and v["clock"] >= 0.5 > v["clock"] - beats:
        v["stroke"][1] = 0.0
    if paws:
        idx = v["rakes"]
        across = x[idx] if doing == "scratch" else -np.abs(x[idx])
        for paw, t in enumerate(v["stroke"]):
            if t < 1.6:
                way = 1.0 if paw == 0 else -1.0
                u = across * way if doing == "scratch" else across
                reach = 1.05 - 2.2 * min(1.0, t / 0.30)
                claw = (0.55 * u + 0.16 * z[idx] + 0.25 * paw + v["lane"][idx] * 0.06) % 0.38 < 0.15  # three thick gouges
                lit = idx[(u > reach) & claw]
                rgb[lit] = np.maximum(rgb[lit], c["claw"] * float(np.exp(-max(0.0, t - 0.35) / 0.4) * alive))

    # --- dust, falling down every tube after a scratch
    v["dust"] = float(v["dust"] * np.exp(-beats / 3))
    if v["dust"] > 0.03:
        v["fall"] = (v["fall"] + 0.42 * beats) % 1
        speck = (v["lane"] * 7 + 1.1 * y + 0.4 * x + v["fall"]) % 1 < 0.05 * v["dust"] + 0.10 * v["leap"]
        rgb[speck] = np.maximum(rgb[speck], c["dust"] * float(0.6 * v["dust"] + 0.1))
    np.clip(rgb, 0, 1, out=rgb)
