"""Morning inspection, one man short. Twelve brass dots stand to attention along the top front edge and a hard
white torch goes down the row, stopping at each. The seventh is a dent of dark, so the torch goes back, and back
again, while something green wobbles about on the floor having a lovely time.

When the beat lands the others notice. The row breaks and the dots tumble down the front posts after him in
slippery hops, one hop a kick. The squelching bass is the hero: every note throws the green slime up one side of
the cube and lets the other side sink. Each snare flings the torch somewhere new, always too late. Every eight
bars they try another trick: tumbling, ranks sliding down the posts, a conga line, then two torches crossing.
After a breakdown inspection has more gaps in it, and in the second party the brass turns green man by man."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "AWOL - 11A - Energy 6", "artist": "Opiuo", "bpm": 110.0, "seconds": 305}
SWATCHES = {"brass": "#ffae2e", "torch": "#f4f7ff", "slime": "#2bff4a", "deep": "#00702c", "acid": "#d6ff1f"}

R = 1.3                       # half a side, in metres
LAP = 8 * R                   # once round the front face
ROW = np.linspace(-1.12, 1.12, 12)
SIDE = np.where(ROW < 0, -1.0, 1.0)
RANK = np.array([5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5], float)
PATROL = (0, 1, 2, 3, 4, 5, 6, 5, 6, 5, 6, 7, 8, 9, 10, 11)  # back, and back again
SWING = (-0.62, 0.50, -0.22, 0.66, -0.45, 0.24)
GONE = (6, 2, 9, 4)           # who is missing, first to last


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    x, y, front = xyz[:, 0], xyz[:, 1], xyz[:, 2] > 0
    # Metres along the front face to every light. 0 is the middle of the top, and it runs both ways.
    # The back copies the front, dimmer.
    way = np.where(x < 0, -1.0, 1.0)
    path = np.where(np.abs(x) >= np.abs(y), way * (2 * R - y), np.where(y > 0, x, way * (4 * R - np.abs(x))))
    path = path.astype(np.float32)
    rim = np.flatnonzero(np.abs(xyz[:, 2]) > 1.0)
    g = Place(cube)
    return {"hero": Hero("bass", 50, 300), "score": Score(), "at": g, "x": x, "rim": rim, "along": path[rim],
            "near": np.where(front, 1.0, 0.45).astype(np.float32), "front": front, "flip": np.where(front, 1.1, -1.1).astype(np.float32),
            "aim": np.arctan2(xyz[:, 0], xyz[:, 1] + 2.9),
            "bubble": cube.rng.random(cube.n).astype(np.float32),
            "a": ROW.copy(), "to": ROW.copy(), "party": 0.0, "on": False, "step": 0, "wait": 0.0, "torch": -1.1,
            "theta": 0.0, "snaps": 0, "march": 0.0, "lead": 0.0, "slosh": np.zeros(2), "want": np.zeros(2),
            "turn": 0, "clock": 0.0,
            "loud": 0.0, "vigour": 0.0, "began": 0, "parties": 0, "tumble": 0.0}


def dots(s, spots, r):
    """Hard-edged blocks of light on the front and back faces, shape (rim lights, dots)."""
    spots = (spots + LAP / 2) % LAP - LAP / 2
    gap = np.abs(np.subtract.outer(s["along"], spots.astype(np.float32)))
    np.minimum(gap, np.float32(LAP) - gap, out=gap)
    gap *= np.float32(-4 / r)
    gap += 4
    return np.clip(gap, 0, 1, out=gap)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st.update(party=0.0, on=False, a=ROW.copy(), to=ROW.copy(), parties=0)
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    st["wait"] += beats
    if ear.beat or st["wait"] > 1.6:
        st["step"] += 1
        st["wait"] = 0.0

    # The party is on whenever the drums are at full weight, chorus or not. A light beat is still inspection.
    if f.audio.wave is not None and len(f.audio.wave):
        now = float(np.sqrt(np.square(np.asarray(f.audio.wave).mean(axis=1)).mean()))
        st["loud"] += (now - st["loud"]) * (1 - np.exp(-beats / (0.25 if now > st["loud"] else 0.9)))
        st["vigour"] = st["loud"] / max(0.9 * h.loudest, 0.29 * np.exp(-s.opened / 300))
    else:
        st["vigour"] = 1.0
    was = st["on"]
    st["on"] = s.drive > (0.4 if was else 0.6) and st["vigour"] > (0.58 if was else 0.74)
    if st["on"] and not was:
        st["parties"] += 1
        st["began"] = ear.beats
        st["tumble"] = 0.0
    st["party"] += (st["on"] - st["party"]) * (1 - np.exp(-beats / (0.12 if st["on"] else 1.2)))
    party, calm = st["party"], 1 - st["party"]
    trick = (ear.beats - st["began"]) // 32 % 4
    stir = max(party, 0.3 * s.drive)      # how much slime there is

    # --- the slime: each bass note throws it up one side, front left with back right -------------------------
    if h.note:
        st["turn"] ^= 1
        st["want"][st["turn"]] = 1.0
    st["want"] *= np.exp(-beats / 0.8)
    st["slosh"] += (st["want"] - st["slosh"]) * (1 - np.exp(-beats / 0.09))
    left, right = st["slosh"]
    side = 0.5 + 0.5 * np.clip(g.x * st["flip"], -1, 1)
    throw = left * (1 - side) + right * side
    wobble = 0.07 * np.sin(4.1 * g.x + 5 * st["clock"]) + 0.05 * np.sin(6.3 * g.z - 3.7 * st["clock"])
    level = stir * (0.16 + 0.66 * throw * (0.55 + 0.45 * h.level) + wobble)
    depth = level - g.up
    body = np.clip(depth * 14, 0, 1)
    lip = np.clip(1.5 - np.abs(depth) / 0.03, 0, 1) * (level > 0.03)
    pop = 0.5 + 0.5 * (np.sin(6.283 * (st["bubble"] + 0.5 * st["clock"])) > 0.1)
    shade = c["deep"] + (c["slime"] - c["deep"]) * min(1.0, 0.25 + 0.75 * h.level)
    glow = st["near"] * alive * stir
    rgb += shade * (body * pop * glow * (0.45 + 0.4 * h.level))[:, None]
    rgb += (c["slime"] + (c["acid"] - c["slime"]) * h.pitch) * (lip * glow)[:, None]
    # On its own, it's one glimmer wobbling along the floor
    if calm > 0.02:
        for k in (0.0, 2.4):
            there = 0.95 * np.sin(0.42 * st["clock"] + k) + 0.18 * np.sin(2.9 * st["clock"] + k)
            blob = np.clip(1.5 - np.hypot((g.x - there) / (0.24 + 0.16 * h.level), (g.y + 0.9) / 0.4) * 1.4, 0, 1)
            blob = blob * (st["near"] if k == 0 else 1.2 - st["near"])
            rgb += c["slime"] * (blob * calm * alive * (0.45 + 0.5 * h.level))[:, None]

    # --- the torch ---------------------------------------------------------------------------------------------
    if ear.snap:
        st["snaps"] += 1
    stop = ROW[PATROL[st["step"] % 16]]
    st["torch"] += (stop - st["torch"]) * (1 - np.exp(-beats / 0.10))
    aim = SWING[st["snaps"] % 6]
    st["theta"] += (aim - st["theta"]) * (1 - np.exp(-beats / 0.07))
    if calm > 0.02:
        ray = np.clip(1.6 - np.abs(st["x"] - st["torch"]) / 0.13 * 1.2, 0, 1) * st["front"]
        rgb += c["torch"] * (ray * calm * alive * np.where(g.y > 0, 0.55, 0.8))[:, None]
    if party > 0.02:
        ray = np.clip((0.085 - np.abs(st["aim"] - st["theta"])) * 40, 0, 1)
        if trick == 3:
            ray = np.maximum(ray, np.clip((0.085 - np.abs(st["aim"] + st["theta"])) * 40, 0, 1))
        rgb += c["torch"] * (ray * st["near"] * party * alive * (0.30 + 0.75 * ear.crack))[:, None]
    rgb *= s.light

    # --- the men -------------------------------------------------------------------------------------------------
    hop = beats * (0.25 + 2.3 * ear.thump)
    st["march"] += hop * 0.42
    st["lead"] += hop * 1.5
    if party < 0.5:
        st["to"] = ROW.copy()
    elif trick == 1:
        st["to"] = SIDE * (R + (RANK * 0.43 + st["march"]) % 2.58)
    elif trick == 2:
        st["to"] = st["lead"] + np.arange(12) * 0.44
    else:
        st["tumble"] += hop          # out of the row one behind another, further apart as they go
        st["to"] = SIDE * (0.1 + 0.8 * st["tumble"] + RANK * min(0.84, 0.2 + 0.08 * st["tumble"]))
    off = (st["to"] - st["a"] + LAP / 2) % LAP - LAP / 2
    st["a"] = (st["a"] + off * (1 - np.exp(-beats / (0.12 if party > 0.5 else 0.7)))) % LAP
    here = np.ones(12)
    here[list(GONE[:1 + min(3, st["parties"])])] = party   # nobody stands in a gap till the party
    spots = st["a"]
    size = 0.068 + 0.02 * ear.thump + party * (0.05 + 0.05 * ear.thump)
    rim = st["rim"]
    men = dots(st, spots, size) * here
    dyed = np.arange(12) < ((ear.beats - st["began"]) // 8 if st["parties"] >= 2 else 0)
    green, brass = np.clip(men[:, dyed].sum(1), 0, 1), np.clip(men[:, ~dyed].sum(1), 0, 1)
    near = st["near"][rim]
    if party > 0.05:   # the slippery smear each one leaves
        way = np.ones(12) if trick == 2 else SIDE
        smear = dots(st, st["a"] - way * 0.24, size).max(1)
        rgb[rim] += c["deep"] * (smear * near * party * alive * s.hero_light)[:, None]
    # Whoever the torch is on snaps to attention
    seen = np.clip(1.6 - np.abs(st["x"][rim] - st["torch"]) / 0.12, 0, 1) * calm
    rgb[rim] *= (1 - 0.9 * np.maximum(green, brass))[:, None]
    light = near * alive * s.hero_light * (0.6 + 0.4 * max(ear.thump, party))
    rgb[rim] += c["brass"] * (brass * light)[:, None] + c["acid"] * (green * light)[:, None]
    rgb[rim] += c["torch"] * (brass * seen * light)[:, None]
