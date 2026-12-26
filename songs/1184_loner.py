"""The gas that won't react. One pale lilac dot drifts along the edges, always at the same slow pace and the same
brightness, whatever the song does. It is the only thing here that never changes.

Hero: with each note two grubby orange atoms lunge down two edges at the corner nearest the dot, miss it, clip together
with each other and drop to the floor, where they go out. In a breakdown nobody comes and the dot is alone in the dark.
Drop: a current goes through the room. The couples are only smoke now, rising dimly up the far posts, and the loner's
whole edge lights from corner to corner in one hard violet line. The line goes with it: when it drifts on to the next
edge, the old one snaps off and the next one strikes. Later the glow breaks into the bands of a gas tube, which crawl
with the bass, and from the second drop the current also jumps on through the edge behind it and the one ahead."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Independent (Skeptical Remix)", "artist": "Halogenix", "bpm": 172, "seconds": 254}
SWATCHES = {"lilac": "#e2c4ff", "violet": "#7414ff", "rust": "#d2500c", "smoke": "#6a3014", "arc": "#b79bff"}
PACE = 0.22  # edges a beat, for ever


def fresh():
    # On the front post nearest the crowd, going up
    return {"at": 5, "to": 7, "next": 3, "was": 4, "along": 0.0, "couples": [], "puffs": [], "strike": 9.0,
            "live": 0.0, "band": 0.0, "post": 0}


def setup(cube):
    st = {"hero": Hero("lead", 350, 1100), "bass": Hero("bass", 45, 220), "score": Score(),
          "rng": np.random.default_rng(1184), "xyz": cube.xyz.astype(np.float32)}
    st.update(fresh())
    # All the ways along an edge, ready before the show starts
    for a in range(8):
        for d in (1, 2, 4):
            cube.route(a, a ^ d)
    return st


def onward(rng, came, at):
    """The next corner: never straight back, and a post whenever it can."""
    ways = [at ^ d for d in (1, 2, 4) if at ^ d != came]
    post = at ^ 2
    if post in ways and rng.random() < 0.7:
        return post
    return ways[int(rng.integers(len(ways)))]


def render(f, rgb):
    st, c = f.state, f.colour
    h, b = st["hero"], st["bass"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    b.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st.update(fresh())
    alive = min(1.0, 3 * f.energy)
    route = f.cube.route

    # --- the loner ---
    if s.drop:  # in the dark it has reached the foot of a front post
        foot = 5 if s.drops % 2 else 1
        st.update(at=foot, to=foot ^ 2, was=foot ^ 4, next=foot ^ 3, along=0.12, strike=0.0, live=1.0)
        st["couples"].clear()
    st["along"] += beats * PACE
    st["strike"] += beats
    if st["along"] >= 1:
        st.update(was=st["at"], at=st["to"], to=st["next"], along=st["along"] - 1, strike=0.0)
        st["next"] = onward(st["rng"], st["at"], st["to"])
    goal = 1.0 if s.storm > 0.3 and s.drops or s.opened > 72 and s.drive > 0.7 and s.drops else 0.0
    st["live"] += (goal - st["live"]) * (1 - np.exp(-beats / 1.0))
    live = st["live"]

    # --- couples: only for as long as there's no current ---
    corner = st["at"] if st["along"] < 0.5 else st["to"]
    busy = min((one["age"] for one in st["couples"]), default=9.0)
    if (h.note or ear.snap and s.drive > 0.7) and busy > 0.8:
        if live < 0.5:
            edge = st["at"] ^ st["to"]
            st["couples"] = st["couples"][-3:] + [{"age": 0.0, "meet": corner, "from": [corner ^ d for d in (1, 2, 4) if d != edge]}]
    if live > 0.5 and (ear.snap or h.note) and (not st["puffs"] or st["puffs"][-1][0] > 0.9):
        feet = [k for k in (0, 1, 4, 5) if k not in (st["at"] & 5, st["to"] & 5)] or [0, 4]
        st["puffs"] = st["puffs"][-4:] + [[0.0, feet[int(st["rng"].integers(len(feet)))], float(0.3 + 0.2 * st["rng"].random())]]
    for one in st["couples"]:
        one["age"] += beats
        age, meet = one["age"], one["meet"]
        if age < 0.7:  # the lunge, quicker as it goes
            head = (age / 0.7) ** 1.7
            for start in one["from"]:
                idx, q = route(start, meet)
                atom = np.abs(q - head) < 0.065
                tail = (q < head) & (q > head - 0.30 * head) & ~atom
                rgb[idx] += c["rust"] * ((atom * 1.1 + tail * 0.22) * np.float32(alive))[:, None]
        else:
            clip = float(np.exp(-(age - 0.7) / 0.2))
            if meet & 2:  # clipped together at the top: down the post they go
                idx, q = route(meet, meet ^ 2)
                fall = min(0.96, 0.55 * max(0.0, age - 0.95) ** 2)
            else:
                idx, q = route(meet, meet ^ 2)
                fall = 0.04
            fade = alive * (1.0 if fall < 0.9 else 0.0) if meet & 2 else alive * float(np.exp(-(age - 0.7) / 0.5))
            if meet & 2 and fall >= 0.9:
                fade = alive * float(np.exp(-(age - 2.25) / 0.4))
            pair = (np.abs(q - fall - 0.045) < 0.035) | (np.abs(q - fall + 0.045) < 0.035)
            rgb[idx] += c["rust"] * (pair * np.float32(fade * (0.85 + 0.6 * clip)))[:, None]
            if clip > 0.05:
                rgb[f.cube.corner[meet]] += c["rust"] * float(0.8 * clip * alive)
    st["couples"] = [one for one in st["couples"] if one["age"] < 3.6]

    # --- smoke: hard to see, and never near the line ---
    for puff in st["puffs"]:
        puff[0] += beats
        age, foot, size = puff
        idx, q = route(foot, foot ^ 2)
        head = 1.15 * (1 - np.exp(-age / 1.7))
        wide = size * (0.35 + 0.3 * age)
        curl = 0.5 + 0.5 * np.sin(21 * q - 5 * age + 3 * st["xyz"][idx, 0])
        body = np.clip(1 - np.abs(q - head) / wide, 0, 1) * (0.4 + 0.6 * curl)
        rgb[idx] += c["smoke"] * (body * np.float32(1.3 * live * np.exp(-age / 1.8)))[:, None]
    st["puffs"] = [x for x in st["puffs"] if x[0] < 5]
    rgb *= float(s.light)

    # --- the current ---
    edge, q = route(st["at"], st["to"])
    if live > 0.02:
        st["band"] += beats * (0.15 + 0.9 * b.level)
        reach = min(1.2, 0.05 + st["strike"] / 0.28)  # it strikes from the dot towards both ends
        hum = 0.62 + 0.45 * b.level + 0.25 * ear.thump
        banded = s.scene % 2 == 1

        def tube(idx, q, lit, power):
            if banded:
                lit = lit & ((q * 7 - st["band"]) % 1.0 < 0.34 + 0.40 * b.level)
            on = np.flatnonzero(lit)
            rgb[idx[on]] += c["violet"] * float(1.25 * power) + c["arc"] * float(0.30 * power * b.level + 0.7 * power * np.exp(-st["strike"] / 0.25))

        tube(edge, q, np.abs(q - st["along"]) < reach, hum * live * s.hero_light)
        if s.drops >= 2:
            old, r = route(st["was"], st["at"])
            tube(old, r, (1 - r) < 1.0 - st["along"], 0.55 * hum * live * s.hero_light)
            new, r = route(st["to"], st["next"])
            tube(new, r, r < st["along"], 0.55 * hum * live * s.hero_light)
        # Each kick arcs across the lacing at both ends of the line
        for k in (st["at"], st["to"]):
            rgb[f.cube.corner[k]] += c["arc"] * float(0.8 * ear.thump * live * s.hero_light)

    # --- the same dot as ever, with a little dark around it ---
    gap = np.abs(q - st["along"])
    dark = gap < (0.085 if live > 0.3 else 0.06)
    rgb[edge[dark]] *= 0.05
    rgb[edge] += c["lilac"] * ((gap < 0.05) * np.float32(1.15 * alive * s.hero_light))[:, None]
