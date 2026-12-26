"""Somebody hangs from a ledge. The front top edge holds two warm handprints, eight fingers and two thumbs, and
nothing else is lit but a cold blue body swinging below them, along the floor and up the front posts. The voice
warms the fingers, a syllable squeezes one, and every couple of bars another slips off and falls. Before the drop
they go one by one to the last finger. At the drop a second pair of arms reaches over the lip, catches hold, and
heave by heave pulls a sheet of amber up the whole front and over the roof. From the second drop the back has a
ledge too, and the two sheets meet in the middle of the roof. At the last drop the grip fails: every finger falls,
the light hits the floor, and then the amber climbs all four sides at once.
While the drums play it's a struggle: each kick is a foot finding its next hold up the posts, left then right, each
snare shakes chalk loose from the whole roof, and the bass is the cold drop opening under them."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 0  # the ledge is on the front already
SONG = {"title": "Hold On A While (feat. Jono McCLeery) (Original)", "artist": "Technimatic", "bpm": 174, "seconds": 270}
SWATCHES = {"skin": "#ff6a2a", "warm": "#ffd6a0", "amber": "#ff8a08", "cold": "#2358ff"}
FINGERS = np.array([-1.03, -0.82, -0.61, -0.40, -0.14, 0.14, 0.40, 0.61, 0.82, 1.03], np.float32)
WIDE = np.array([0.075, 0.08, 0.08, 0.075, 0.095, 0.095, 0.075, 0.08, 0.08, 0.075], np.float32)
SLIPS = (3, 8, 0, 6, 1, 9, 5, 7, 2, 4)  # the order they let go in, the last thumb at the end


def add(rgb, tone, much, where=None):
    """Add a colour where there's any of it. ``where`` says which lights ``much`` is about."""
    lit = np.flatnonzero(much > 0.004)
    if lit.size:
        spot, much = lit if where is None else where[lit], much[lit].astype(np.float32)
        for k in range(3):
            rgb[spot, k] += tone[k] * much


def setup(cube):
    x, y, z = np.ascontiguousarray(np.asarray(cube.xyz, np.float32).T)
    walls = []
    for way in (1, -1):  # the front, then the back
        side = z * way > 1.0
        lip = np.flatnonzero(side & (y > 1.0) & (np.abs(x) < 1.16))
        finger = np.abs(x[lip, None] - FINGERS) - WIDE
        which = finger.argmin(axis=1)
        which[finger.min(axis=1) > 0] = 10  # the gaps between them
        under = np.flatnonzero(side & (y < 1.0))
        # Where the swinging body can be: 0 under the hands, on along the floor, then up a post
        path = np.where(y[under] < -1.0, x[under], np.sign(x[under]) * (1.3 + y[under] + 1.3))
        # The way up the wall and over the lip, in metres from the floor
        sheet = np.flatnonzero((side & (y < 1.0)) | (y >= 1.0) & (z * way > -0.02))
        climb = np.where(y[sheet] >= 1.0, 2.6 + 1.3 - z[sheet] * way, y[sheet] + 1.3)
        whole = np.flatnonzero((side & (y < 1.0)) | (y >= 1.0))
        far = np.where(y[whole] >= 1.0, 2.6 + 1.3 - z[whole] * way, y[whole] + 1.3)
        arms = np.flatnonzero((y > 1.0) & (np.abs(x) > 1.0) & (z * way > 0))
        walls.append({"lip": lip, "which": which, "under": under, "path": path, "sheet": sheet, "climb": climb,
                      "whole": whole, "far": far, "arms": arms, "reach": 1.3 - z[arms] * way,
                      "xu": x[under], "yu": y[under], "floor": y[under] < -1.0})
    tall = np.flatnonzero((np.abs(x) > 1.0) & (np.abs(z) > 1.0))
    floor = np.flatnonzero(y < -1.0)
    return {"tall": tall, "rise": (y[tall] + 1.3) / 2.6, "foot": ((x[tall] > 0) == (z[tall] > 0)).astype(int),
            "deep": floor, "out": np.minimum(np.abs(x[floor]), np.abs(z[floor])) / 1.3, "roof": np.flatnonzero(y > 1.0),
            "grain": Place(cube).grain, "steps": np.array([0.2, 0.45]), "since": np.full(2, 9.0), "which": 0, "chalk": 9.0, "bass": 0.0,
            "hero": Hero("voice", 220, 1100), "score": Score(), "walls": walls, "clock": 0.0, "y": y,
            "sides": np.flatnonzero((y > 1.0) & (np.abs(x) > 1.0) & (np.abs(z) < 1.0)), "ground": np.flatnonzero(y < -1.0), "grip": np.ones(10), "held": np.ones(10, bool), "warm": np.zeros(10),
            "next": 0, "wait": 0.0, "falls": [], "swing": 0.3, "pull": 0.0, "step": -1, "level": -1.3, "last": False}


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    h = s["hero"]
    m = s["score"].follow(f, h)
    ear = m.ear
    if f.discontinuity:
        s["falls"].clear()
        s["held"][:] = True
        s["wait"] = 0.0
    beats = min(dt / m.span, 0.5)
    s["clock"] += beats
    if f.audio.bpm:
        s["clock"] += ((f.audio.beat - s["clock"] + 0.5) % 1 - 0.5) * min(1.0, 8 * dt)
    alive = min(1.0, 5 * f.energy)
    caught = m.since < 900 and m.storm > 0.25
    if m.drop:  # the last time, the hands don't hold
        s["last"] = m.drops >= 4 or bool(f.track and f.track.duration and f.track.elapsed > 0.85 * f.track.duration)
    failing = caught and s["last"] and m.since < 64
    first = s["walls"][0]
    walls = s["walls"] if caught and not failing and m.drops >= 2 else [first]

    # --- holding on -------------------------------------------------------------------------------
    held = s["held"]
    s["wait"] += beats * (alive > 0.2)
    if failing:
        if m.drop:
            s["falls"] = [[-0.12 * n, k] for n, k in enumerate(SLIPS)]
        held[:] = False
    elif caught:
        held[:] = True
        s["wait"] = 0.0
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
    if h.note and held.any():
        there = np.flatnonzero(held)
        s["next"] = (s["next"] + 3) % len(there)
        s["warm"][there[s["next"]]] = 1.0
    s["warm"] *= np.exp(-beats / 1.6)
    s["grip"] += (held - s["grip"]) * (1 - np.exp(-beats / (0.08 if failing else 0.35)))

    # --- the body that hangs there ----------------------------------------------------------------
    even = m.scene % 2 == 0
    far = 1.0 + 1.3 * m.drive * (m.opened >= 8) + 0.25 * ear.thump
    if caught:
        far = 0.6 if even else 2.7
    s["swing"] += (far - s["swing"]) * (1 - np.exp(-beats / 4))
    at = s["swing"] * np.sin(np.pi * s["clock"] / 4)
    if not failing:
        big = 1.0 + 0.4 * max(m.drive * (m.opened >= 8), m.storm)
        for w in walls:
            gap = np.abs(w["path"] - at)
            body = np.where(gap < 0.42 * big, 1.0, 0.34) * (gap < 0.62 * big)
            i = np.flatnonzero(body)
            rgb[w["under"][i]] += (body[i] * alive * (0.80 + 0.20 * ear.rumble))[:, None] * (c["skin"] if caught else c["cold"])
        # The cold wall behind it: the sharp drums catch the stone, one post then the other
        loud = m.drive * (m.opened >= 8) * alive
        stone = 0.9 * ear.thump * loud
        if stone > 0.05:
            face = ~first["floor"] & (first["xu"] * (1 if ear.beats // 2 % 2 else -1) > 0)
            rgb[first["under"][face]] += (c["skin"] if caught else c["cold"]) * (stone * (0.45 if caught else 1.0))
        if ear.crack * loud > 0.05:  # and a snare runs back along both sides of the roof
            rgb[s["sides"]] += (c["warm"] if caught else c["cold"]) * (0.8 * ear.crack * loud)

    # --- the struggle, as strong as the drums -----------------------------------------------------
    go = m.drive * alive * (m.opened >= 8) * (0.70 + 0.30 * m.storm) * (not failing or m.since > 2)
    s["bass"] += (ear.rumble - s["bass"]) * (1 - np.exp(-dt / (0.03 if ear.rumble > s["bass"] else 0.15)))
    s["since"] += beats
    s["chalk"] += beats
    if ear.kick:  # a foot goes up to the next hold, and slips to the floor when there's none left
        k = s["which"] = 1 - s["which"]
        s["steps"][k] = s["steps"][k] + 0.25 if s["steps"][k] < 0.72 else 0.12
        s["since"][k] = 0.0
    if ear.snap:
        s["chalk"] = 0.0
    if go > 0.05:
        hold = s["steps"] - 0.25 * np.exp(-s["since"] / 0.09)
        gap = s["rise"] - hold[s["foot"]].astype(np.float32)
        push = np.exp(-s["since"] / 0.6)[s["foot"]]
        add(rgb, c["cold"], ((gap < -0.10) & (gap > -0.28)) * (0.30 + 0.60 * push) * go * (1 - 0.7 * m.storm), s["tall"])
        add(rgb, c["skin"], np.clip((0.10 - np.abs(gap)) * 40, 0, 1) * go, s["tall"])
        add(rgb, c["cold"], np.clip((0.45 * s["bass"] - s["out"]) * 20, 0, 1) * 0.8 * go * (1 - 0.6 * m.storm), s["deep"])
        if s["chalk"] < 1.5:  # chalk: off the roof, then down every post
            t = s["chalk"]
            behind = s["rise"] - 1.05 + 0.85 * t
            fall = np.clip(behind * 14, 0, 1) * np.clip(1 - behind / 0.30, 0, 1) * (s["grain"][s["tall"]] > 0.6)
            add(rgb, c["warm"], fall * go * 0.8 * min(1.0, 3 - 2 * t), s["tall"])
            add(rgb, c["warm"], (s["grain"][s["roof"]] > 0.75) * np.exp(-t / 0.35) * go * 0.6, s["roof"])

    # --- the pull ---------------------------------------------------------------------------------
    if m.drop:
        s["pull"], s["step"], s["level"] = 1.0, -1, -1.3
    if failing:  # it all comes down, bursts on the floor, and climbs every side at once
        if m.since <= 2:  # the whole ledge comes away and drops down all four posts, slowly at first
            edge = 1.3 - 0.65 * m.since * m.since
            i = np.flatnonzero(np.abs(s["y"] - edge + 0.18) < 0.24)
            rgb[i] = c["warm"]
            i = np.flatnonzero((s["y"] > edge) & (s["y"] < edge + 0.9))
            rgb[i] = np.maximum(rgb[i], c["skin"] * (0.6 * (1 - (s["y"][i] - edge) / 0.9))[:, None])
        else:
            step = int((m.since - 2) % 32 // 2)
            goal = min(1.6, -0.95 + 0.29 * step)
            s["level"] += (goal - s["level"]) * (1 - np.exp(-beats / (0.28 if goal > s["level"] else 0.8)))
            back = s["level"] - s["y"]
            i = np.flatnonzero(back > 0)
            rgb[i] = c["amber"] * ((0.42 + 0.50 * np.exp(-back[i] / 0.7)) * (0.85 + 0.15 * ear.thump))[:, None]
            i = np.flatnonzero(np.abs(back - 0.07) < 0.08)
            rgb[i] = c["warm"] * (0.75 + 0.25 * ear.thump)
            hit = float(np.exp(-(m.since - 2) / 1.2))
            rgb[s["ground"]] = np.maximum(rgb[s["ground"]], c["warm"] * hit)
    elif caught:
        since = m.since % 32 if even else 32.0
        step = int(since // 2)
        if step < s["step"]:
            s["pull"] = 0.35
        s["step"] = step
        top = 3.9 if m.drops >= 2 else 5.2
        goal = min(top, 1.5 + 0.40 * step)
        s["pull"] += (goal - s["pull"]) * (1 - np.exp(-beats / 0.28))  # a heave, then a hold
        pull = s["pull"]
        heave = np.exp(-(since % 2) / 0.6) if since < 32 else 0.0
        full = m.storm * even
        for w in walls:
            idx, u = (w["sheet"], w["climb"]) if m.drops >= 2 else (w["whole"], w["far"])
            back = pull - u
            i = np.flatnonzero((back > 0) & (back < 3.0))
            glow = 0.45 + 0.50 * np.exp(-back[i] / 0.9)
            rgb[idx[i]] += (glow * full * (0.8 + 0.2 * ear.thump))[:, None] * c["amber"]
            edge = np.flatnonzero(np.abs(back - 0.09) < 0.09)
            rgb[idx[edge]] += c["warm"] * (full * (0.6 + 0.4 * heave))
            # Two arms over the lip, drawn back a little with each heave
            long = 1.15 - 0.45 * heave if even else 0.55
            arm = np.clip((long - w["reach"]) / 0.03, 0, 1) * m.storm * (0.7 + 0.3 * ear.crack)
            rgb[w["arms"]] = np.maximum(rgb[w["arms"]], arm[:, None] * c["warm"])
    rgb *= (1 - 0.25 * h.shine) * m.light

    # --- the hands, always on top -----------------------------------------------------------------
    level = alive * (0.65 + 0.35 * h.level)
    shade = np.zeros((11, 3), np.float32)
    shade[:10] = s["grip"][:, None] * (c["skin"] * level + (c["warm"] - 0.4 * c["skin"]) * (0.75 * s["warm"] * alive)[:, None])
    if caught and not failing:  # the other hands fill the gaps between these fingers
        shade[10] = c["warm"] * (0.42 + 0.35 * np.exp(-m.since / 2)) * m.storm
    for w in walls:
        lit = shade[w["which"]] * m.hero_light
        rgb[w["lip"]] = np.maximum(rgb[w["lip"]], lit) if failing else lit
    w = first
    for age, k in s["falls"]:
        if age < 0:
            continue
        x = FINGERS[k]
        drop = 1.2 - 0.62 * age * age
        if drop > -1.1:  # seen going down the nearest front post
            on = (np.abs(w["yu"] - drop) < 0.13) & (w["xu"] * x > 0) & ~w["floor"]
            fade = 1.0
        else:
            on = w["floor"] & (np.abs(w["xu"] - x) < 0.14)
            fade = np.exp(-(age - 1.93) / 1.2)
        rgb[w["under"][on]] += c["skin"] * (fade * alive * m.hero_light)
    for p in s["falls"]:
        p[0] += beats
    s["falls"] = [p for p in s["falls"] if p[0] < 7]
    np.clip(rgb, 0, 1, out=rgb)
