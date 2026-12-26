"""Somebody hangs from a ledge. One top edge holds two warm handprints, eight fingers and two thumbs, and
nothing else is lit but a cold shape swinging below them, along the floor and a little way up the posts.
The voice warms the fingers, a syllable squeezes one, and every couple of bars another slips off and falls.
Before the drop they go one by one to the last finger. At the drop a second pair of arms reaches over the
lip, catches hold, and heave by heave pulls a sheet of amber up the wall and over onto the roof. From the
second drop both walls have a ledge, and the two sheets meet in the middle of the roof."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Hold On A While (feat. Jono McCLeery) (Original)", "artist": "Technimatic", "bpm": 174, "seconds": 270}
SWATCHES = {"skin": "#ff6a2a", "warm": "#ffd6a0", "amber": "#ff9410", "navy": "#0b2cb8"}
FINGERS = np.array([-1.03, -0.82, -0.61, -0.40, -0.14, 0.14, 0.40, 0.61, 0.82, 1.03], np.float32)
WIDE = np.array([0.065, 0.07, 0.07, 0.065, 0.085, 0.085, 0.065, 0.07, 0.07, 0.065], np.float32)
SLIPS = (3, 8, 0, 6, 1, 9, 5, 7, 2, 4)  # the order they let go in, the last thumb at the end


def setup(cube):
    x, y, z = np.ascontiguousarray(np.asarray(cube.xyz, np.float32).T)
    walls = []
    for way in (1, -1):
        side = x * way > 1.08
        lip = np.flatnonzero(side & (y > 1.08) & (np.abs(z) < 1.14))
        finger = np.abs(z[lip, None] - FINGERS) - WIDE
        which = finger.argmin(axis=1)
        which[finger.min(axis=1) > 0] = 10  # the gaps between them
        under = np.flatnonzero(side & (y < 1.0))
        # Where the swinging shape can be: 0 under the hands, on along the floor, then up a post
        path = np.where(y[under] < -1.08, z[under], np.sign(z[under]) * (1.3 + y[under] + 1.3))
        # The way up the wall and over the lip, in metres from the floor
        sheet = np.flatnonzero((side & (y < 1.08)) | (y >= 1.08) & (x * way > -0.02))
        climb = np.where(y[sheet] >= 1.08, 2.6 + 1.3 - x[sheet] * way, y[sheet] + 1.3)
        whole = np.flatnonzero((side & (y < 1.08)) | (y >= 1.08))
        far = np.where(y[whole] >= 1.08, 2.6 + 1.3 - x[whole] * way, y[whole] + 1.3)
        arms = np.flatnonzero((y > 1.08) & (np.abs(z) > 1.08) & (x * way > 0))
        walls.append({"lip": lip, "which": which, "under": under, "path": path, "sheet": sheet, "climb": climb,
                      "whole": whole, "far": far, "arms": arms, "reach": 1.3 - x[arms] * way,
                      "zu": z[under], "yu": y[under], "floor": y[under] < -1.08})
    return {"hero": Hero("voice", 220, 1100), "score": Score(), "walls": walls, "clock": 0.0,
            "grip": np.ones(10), "held": np.ones(10, bool), "warm": np.zeros(10), "next": 0, "slip": 0, "wait": 0.0,
            "falls": [], "swing": 0.3, "pull": 0.0, "goal": 0.0, "step": -1}


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    h = s["hero"]
    m = s["score"].follow(f, h)
    ear = m.ear
    if f.discontinuity:
        s["falls"].clear()
        s["held"][:] = True
        s["slip"], s["wait"] = 0, 0.0
    beats = dt / m.span
    s["clock"] += beats
    if f.audio.bpm:
        s["clock"] += ((f.audio.beat - s["clock"] + 0.5) % 1 - 0.5) * min(1.0, 8 * dt)
    alive = min(1.0, 5 * f.energy)
    caught = m.since < 900 and m.storm > 0.25
    first = s["walls"][0]
    walls = s["walls"] if caught and (m.drops >= 2 or m.scene % 4 == 1) else [first]

    # --- holding on -------------------------------------------------------------------------------
    held = s["held"]
    s["wait"] += beats * (alive > 0.2)
    if caught:
        held[:] = True
        s["slip"], s["wait"] = 0, 0.0
    elif m.togo < 20:  # nearly gone: down to one
        want = int(np.ceil(np.clip((m.togo - 1) / 18, 0, 1) * 9)) + 1
        slips = [k for k in SLIPS if held[k]]
        if len(slips) > want:
            held[slips[0]] = False
            s["falls"].append([0.0, slips[0]])
    elif s["wait"] >= 8:
        s["wait"] = 0.0
        if held.sum() > 4:
            k = next(k for k in SLIPS if held[k])
            held[k] = False
            s["falls"].append([0.0, k])
        else:
            held[:] = True  # one big effort and the whole hand is back
            s["warm"][:] = 1.0
    if h.note:
        there = np.flatnonzero(held)
        s["next"] = (s["next"] + 3) % len(there)
        s["warm"][there[s["next"]]] = 1.0
    s["warm"] *= np.exp(-beats / 1.6)
    s["grip"] += (held - s["grip"]) * (1 - np.exp(-beats / 0.35))

    # --- the shape that hangs there ---------------------------------------------------------------
    far = 0.35 + 1.75 * m.drive * (m.opened >= 8) + 0.25 * ear.thump
    if caught:
        far = 0.5 if m.scene % 2 == 0 else 2.7
    s["swing"] += (far - s["swing"]) * (1 - np.exp(-beats / 4))
    at = s["swing"] * np.sin(np.pi * s["clock"] / 4)
    cold = alive * (0.60 + 0.40 * ear.rumble)
    big = 1.0 + 0.6 * max(m.drive * (m.opened >= 8), m.storm)
    for w in walls:
        gap = np.abs(w["path"] - at)
        body = np.clip((0.30 * big - gap) / 0.03, 0, 1) + 0.30 * np.clip((0.68 * big - gap) / 0.03, 0, 1)
        i = np.flatnonzero(body > 0)
        tone = c["navy"] if not caught else c["skin"]
        rgb[w["under"][i]] += (body[i] * cold)[:, None] * tone

    # The cold wall behind it: the sharp drums catch the stone, one side then the other
    stone = 0.55 * ear.crack * m.drive * (1 - 0.8 * m.storm) * (m.opened >= 8)
    if stone > 0.02:
        w = first
        face = ~w["floor"] & (w["zu"] * (1 if ear.beats // 2 % 2 else -1) > 0) & (np.abs(w["yu"] - 0.35) < 0.62)
        rgb[w["under"][face]] += c["navy"] * stone

    # --- the pull ---------------------------------------------------------------------------------
    if m.drop:
        s["pull"], s["step"] = 0.55, -1
        s["falls"].clear()
    if caught:
        since = m.since % 32 if m.scene % 2 == 0 else 32.0
        step = int(since // 2)
        if step < s["step"]:
            s["pull"] = 0.35
        s["step"] = step
        top = 3.9 if m.drops >= 2 else 5.2
        goal = min(top, 1.15 + 0.36 * step)
        s["pull"] += (goal - s["pull"]) * (1 - np.exp(-beats / 0.28))  # a heave, then a hold
        pull = s["pull"]
        heave = np.exp(-(since % 2) / 0.6) if since < 32 else 0.0
        full = m.storm * (1.0 if m.scene % 2 == 0 else 0.0)
        for w in walls:
            idx, u = (w["sheet"], w["climb"]) if m.drops >= 2 else (w["whole"], w["far"])
            back = pull - u
            glow = (back > 0) * (0.24 + 0.66 * np.exp(-np.maximum(back, 0) / 0.8)) * (back < 2.7)
            i = np.flatnonzero(glow > 0)
            rgb[idx[i]] += (glow[i] * full * (0.8 + 0.2 * ear.thump))[:, None] * c["amber"]
            edge = np.flatnonzero(np.abs(back - 0.07) < 0.07)
            rgb[idx[edge]] += c["warm"] * (full * (0.6 + 0.4 * heave))
            # Two arms over the lip, drawn back a little with each heave
            long = 1.15 - 0.45 * heave if m.scene % 2 == 0 else 0.55
            arm = np.clip((long - w["reach"]) / 0.03, 0, 1) * m.storm * (0.7 + 0.3 * ear.crack)
            rgb[w["arms"]] = np.maximum(rgb[w["arms"]], arm[:, None] * c["warm"])
    rgb *= (1 - 0.35 * h.shine) * m.light

    # --- the hands, always on top -----------------------------------------------------------------
    level = alive * (0.50 + 0.35 * h.level)
    shade = np.zeros((11, 3), np.float32)
    shade[:10] = s["grip"][:, None] * (c["skin"] * level + (c["warm"] - 0.4 * c["skin"]) * (0.75 * s["warm"] * alive)[:, None])
    if caught:  # the other hands fill the gaps between these fingers
        shade[10] = c["warm"] * (0.42 + 0.35 * np.exp(-m.since / 2)) * m.storm
    for w in walls:
        rgb[w["lip"]] = shade[w["which"]] * m.hero_light
        for age, k in s["falls"]:
            z = FINGERS[k]
            drop = 1.2 - 0.62 * age * age
            if drop > -1.2:  # seen going down the nearest post
                on = (np.abs(w["yu"] - drop) < 0.09) & (w["zu"] * z > 0) & ~w["floor"]
                fade = 0.8
            else:
                on = w["floor"] & (np.abs(w["zu"] - z) < 0.12)
                fade = np.exp(-(age - 1.97) / 1.2)
            rgb[w["under"][on]] += c["skin"] * (fade * alive * m.hero_light)
    for p in s["falls"]:
        p[0] += beats
    s["falls"] = [p for p in s["falls"] if p[0] < 7]
