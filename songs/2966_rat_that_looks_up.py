"""A rat in a maze. Slate walls fill the lower half of the frame under one cold, humming strip lamp, and a quick
white dot tears through them on the drums: left, left, right, wall, back, the same mistakes every time, while the
snare shuffles the walls. At the drop it runs straight up a post, stands on top and sees the whole silly thing in
warm apricot. Then it sprints over the lot, corner to corner with a long tail, and on every kick a wall that was
standing topples and lands flat along the floor. The second time two rats run as mirror images and meet."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Free Your Mind (Break Remix)", "artist": "Break, Singing Fats", "bpm": 170.0, "seconds": 273}
SWATCHES = {"slate": "#3f6f9c", "lamp": "#c6ecff", "rat": "#ffffff", "apricot": "#ff8a3c", "dusk": "#d8401c"}
# Where it turns, along the left post, the floor and the right post (0 to 4). It never learns.
ERRORS = (1.0, 1.7, 2.6, 2.1, 3.0, 3.8, 3.1, 2.2, 2.7, 1.3, 0.2, 0.9, 1.6, 1.1, 2.4, 3.5)
SPRINT = (5, 7, 3, 1, 5, 7, 6, 2, 3, 7)  # corner to corner, always coming back across the front


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    front, floor, top = z > 0.6, y < -0.68, y > 0.68
    post = ~floor & ~top
    # The maze is made of cells: which one each light belongs to
    along = np.where(front | (z < -0.6), x, z)
    side = np.where(front, 0, np.where(z < -0.6, 1, np.where(x > 0, 2, 3)))
    cell = np.where(floor, np.floor((along + 1) * 4.5).astype(int) + 9 * side,
                    36 + np.floor((y + 1) * 5).astype(int) + 10 * at.quarter)
    trail = np.where(floor, 2 + x, np.where(x < 0, -y, 4 + y))  # the rat's way, 0 to 4
    legs, mirror = [], np.array([4, 5, 6, 7, 0, 1, 2, 3])
    for flip in (False, True):
        for i, a in enumerate(SPRINT):
            b = SPRINT[(i + 1) % len(SPRINT)]
            a, b = (int(mirror[a]), int(mirror[b])) if flip else (a, b)
            legs.append(cube.route(a, b))
    right = x > 0
    return {"hero": Hero("bass", 45, 260), "score": Score(), "x": x, "y": y, "cell": np.clip(cell, 0, 75),
            "rng": cube.rng, "walls": cube.rng.random(76) < 0.45, "maze": floor | post, "way": trail.astype(np.float32),
            "run": front & ~top, "lamp": front & (y > 0.86) & (np.abs(x) < 0.7), "rim": top,
            "post": post, "floor": floor & (front | (z < -0.6)), "right": right, "front": front,
            "turn": np.where(front, 0, 1), "edge": 1 - np.abs(x), "legs": legs,
            "at": 1.0, "tail": 1.0, "step": 0, "dash": 0.0, "fall": [9.0, 9.0], "which": 0, "above": 0.0, "wait": 0.0, "weight": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, beats, y = s.ear, f.dt / s.span, st["y"]
    if f.discontinuity:
        st.update(above=0.0, fall=[9.0, 9.0], dash=0.0)
    alive = min(1.0, 4 * f.energy)
    st["weight"] += (h.on - st["weight"]) * (1 - np.exp(-beats / 3))  # a heavy bass counts, whatever the kick does
    power = max(s.drive, s.storm, st["weight"])
    build = float(np.clip(s.togo / 8, 0.0, 1))
    up = s.drops > 0 and s.storm > 0.36
    st["above"] += (up - st["above"]) * (1 - np.exp(-beats / (0.05 if up else 1.0)))
    above, below = st["above"], 1 - st["above"]
    again = s.drops > 0 and s.drops % 2 == 0

    # --- in the maze ----------------------------------------------------------------------
    if ear.snap or s.drop:
        a, b = st["rng"].integers(0, 76, (2, 14 if power > 0.6 else 6))
        st["walls"][a], st["walls"][b] = st["walls"][b], st["walls"][a].copy()
    st["wait"] += beats
    if ear.kick or ear.snap or ear.beat and st["wait"] > 0.4 or st["wait"] > 2:
        st["step"] += 1
        st["wait"] = 0.0
    if below > 0.02:
        high = (-0.05 + 0.60 * power) * build - 0.8 * (1 - build)  # in a build the walls sink, and the lamp is left
        wall = st["walls"][st["cell"]] & st["maze"] & (y < high)
        rgb += c["slate"] * (wall * (0.36 + (0.25 * ear.thump + 0.30 * h.level) * power) * below)[:, None]
        hum = 0.62 + 0.10 * np.sin(38 * f.t) * (0.3 + 0.7 * ear.air) + 0.25 * ear.crack * power
        rgb += c["lamp"] * (st["lamp"] * hum * below * (0.35 + 0.65 * build))[:, None]

    # --- on top of it -----------------------------------------------------------------------
    st["fall"] = [v + beats for v in st["fall"]]
    if up and (ear.beat or s.drop):
        st["which"] ^= 1
        st["fall"][st["which"]] = 0.0
        if again or s.drop:
            st["fall"] = [0.0, 0.0]
    if above > 0.02:
        for k, gone in enumerate(st["fall"]):
            if gone > 2:
                continue
            mine = (st["right"] == bool(k)) ^ (st["turn"] == 1)  # the back does it the other way round
            tilt = min(1.0, (gone / 0.55) ** 2)  # slow to go over, then it drops
            stands = mine & st["post"] & (y < 0.66 - 1.5 * tilt)
            rgb += c["slate"] * (stands * 0.9 * above)[:, None]
            if tilt > 0.6:
                reach = 1.75 if not again else 1.0
                flat = st["floor"] & (np.where(mine, st["edge"], 2 - st["edge"]) < reach * tilt)
                glow = 0.95 * np.exp(-max(0.0, gone - 0.55) / 0.55)
                rgb += c["dusk"] * (flat * glow * above)[:, None]
        # The bass is the warm light up here. It opens along the front of the roof.
        burst = float(np.exp(-s.since / 6))  # the whole roof as it first looks up
        wide = np.where(st["front"], np.abs(st["x"]) < 0.15 + 0.85 * max(h.level, burst), burst > 0.62) & st["rim"]
        rgb += c["apricot"] * (wide * (0.40 + 0.25 * ear.thump + 0.3 * burst) * above * build)[:, None]
        if s.scene % 2:  # the maze again, seen from above and very small: a pattern round the roof
            small = st["rim"] & ~st["front"] & st["walls"][(st["cell"] * 7 + 3) % 76]
            rgb += c["apricot"] * (small * (0.25 + 0.6 * ear.crack) * above)[:, None]

    rgb *= alive * s.light

    # --- the rat, always on top ---------------------------------------------------------------
    white = alive * s.hero_light
    if below > 0.02:
        goal = ERRORS[st["step"] % len(ERRORS)]
        st["at"] += (goal - st["at"]) * (1 - np.exp(-beats / 0.13))
        st["tail"] += (st["at"] - st["tail"]) * (1 - np.exp(-beats / 0.30))
        lo, hi = sorted((st["at"], st["tail"]))
        way, run = st["way"], st["run"]
        streak = run & (way > lo) & (way < hi)
        head = run & (np.abs(way - st["at"]) < 0.15)
        rgb *= (1 - 0.9 * (run & (np.abs(way - st["at"]) < 0.30)) * below)[:, None]
        rgb += c["lamp"] * (streak * 0.55 * below * white)[:, None]
        rgb += c["rat"] * (head * below * white)[:, None]
    if s.drop:
        st["dash"] = 0.0
    if above > 0.02:
        # An edge a beat, faster while the bass is open
        st["dash"] += beats * (0.8 + 0.35 * h.level) * (1.0 if s.scene % 4 != 3 else 1.4)
        count, long = len(SPRINT), 1.5 + 0.5 * (s.scene % 4 == 2)
        for flip in ((0, 1) if again or s.scene % 4 == 1 else (0,)):
            now = st["dash"]
            for back in range(3):
                leg = int(now) - back
                if leg < 0:
                    break
                idx, along = st["legs"][leg % count + count * flip]
                behind = now - leg - along
                tail = np.where((behind > 0) & (behind < long), 1 - 0.75 * behind / long, 0)
                head = np.abs(behind - 0.05) < 0.07
                rgb[idx] = np.maximum(rgb[idx] * (1 - 0.8 * (tail > 0))[:, None], c["apricot"] * (tail * above * white)[:, None])
                rgb[idx] += c["rat"] * (head * above * white)[:, None]
