"""An airport baggage scanner. See-through suitcases ride a belt through the cube as thin, dim outlines: grey ghosts
until they pass the beam, then X-ray orange, green or blue. The belt jolts on every kick and each stab of the synth
turns one packed object white-hot. When the weight lands the belt stops dead and one huge solid orange case fills the
whole near face, floor, both posts and lid, with something yellow running round inside it. Then the belt jerks it back
and forward for another look. At the second drop they have got out: a whole pack of them tears up the front posts and
along the top rail over cold X-ray blue. After that the cases are solid, and the looks take turns: orange, loose, green, loose.
"""
import numpy as np
from collections import deque
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "10019246_X_Ray_Metrik_Remix", "artist": "", "bpm": 174, "seconds": 230}
SWATCHES = {"orange": "#ff7a12", "green": "#25c653", "blue": "#1f58ff", "steel": "#5d6b78", "white": "#f4fbff",
            "alive": "#e6ff3a", "beam": "#b6fff0"}

APART = 3.1  # metres between cases
# material, half its length, how high its lid is, and what's packed: (along, up, size) of round things
# lying right across the case. Heights are where the frame is: near the floor, up the posts, by the roof.
CASES = (
    ("orange", 0.62, 0.35, ((-0.34, -1.25, 0.17), (0.18, -1.3, 0.24), (0.0, -0.45, 0.30), (0.3, 0.05, 0.16))),
    ("green", 0.42, -0.45, ((-0.2, -1.3, 0.13), (0.14, -1.3, 0.17), (0.0, -0.8, 0.18), (0.25, -0.7, 0.1))),
    ("blue", 0.70, 1.55, ((-0.4, -1.3, 0.2), (0.3, 1.3, 0.26), (-0.2, 1.3, 0.15), (0.1, 0.1, 0.42))),
    ("green", 0.80, 0.0, ((-0.5, -1.3, 0.14), (-0.1, -1.3, 0.14), (0.35, -1.3, 0.25), (0.0, -0.5, 0.26))),
    ("orange", 0.98, 1.55, ()),  # the one that's alive
    ("blue", 0.50, -0.2, ((-0.2, -1.3, 0.22), (0.27, -1.3, 0.1), (0.0, -0.7, 0.2), (0.2, -0.4, 0.12))),
)
ALIVE = 4


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    # The near face, and the way round it: 0-1 up the left post, 1-2 along the lid, 2-3 down the right post, 3-4 the floor
    front = np.flatnonzero(z > 0.93)
    fx, fy = x[front] / 1.3, y[front] / 1.3
    way = np.select([(-fx >= np.abs(fy)), (fy >= np.abs(fx)), (fx >= np.abs(fy))],
                    [(fy + 1) / 2, 1 + (fx + 1) / 2, 2 + (1 - fy) / 2], 3 + (1 - fx) / 2) % 4
    rim = np.maximum(np.abs(x[front]), np.abs(y[front])) > 1.17
    return {"hero": Hero("stab", 300, 1900), "score": Score(), "x": x, "y": y, "z": z,
            "front": front, "way": way.astype(np.float32), "bars": np.where(rim, 1.0, 0.62).astype(np.float32),
            "belt": 0.0, "speed": 0.0, "hot": np.zeros(4), "slot": 0, "stopped": 99.0, "beam": 0.0,
            "run": 0.0, "now": 0.0, "most": 1e-3, "past": deque(), "clock": 0.0, "loud": False,
            "act": 0, "acted": 999.0}


def weigh(st, f, s, beats):
    """The weight landing all at once: a low hit far over anything in the last bar, as heavy as this song gets."""
    wave = f.audio.wave
    if wave is None or len(wave) < 64 or beats <= 0:
        st["loud"] = s.storm > 0.5
        return False
    total = np.cumsum(np.asarray(wave).mean(axis=1), dtype=np.float64)
    low = float(np.sqrt(np.mean(np.square((total[12:] - total[:-12]) / 12))))
    st["clock"] += beats
    now, past = st["clock"], st["past"]
    while past and past[0][0] < now - 4:
        past.popleft()
    before = max((v for at, v in past if at < now - 0.25), default=9.0)
    past.append((now, low))
    st["most"] = max(low, st["most"] * np.exp(-f.dt / 300))
    st["now"] += (low - st["now"]) * (1 - np.exp(-beats / 4))
    full = st["now"] / st["most"]
    st["loud"] = now > 3 and full > (0.45 if st["loud"] else 0.66)
    return bool(now > 6 and low > 0.7 * st["most"] and low > 1.45 * before and low > 0.05 and st["stopped"] > 12)


def draw(st, c, rgb, belt, flip, beam, shell, rim, jump, hot):
    """Every case in sight on one belt. Returns where the living one is, or None."""
    x, y = st["x"], -st["y"] if flip else st["y"]
    alive = None
    for k in range(int(np.floor((belt - 2.5) / APART)), int(np.ceil((belt + 2.5) / APART)) + 1):
        name, half, lid, packed = CASES[k % len(CASES)]
        at = k * APART - belt
        if abs(at) > 1.45 + half:
            continue
        if flip:
            lid = min(lid, -0.1)
        along = x - at
        idx = np.flatnonzero((np.abs(along) < half) & (y < lid))
        if not len(idx):
            continue
        a, up = along[idx], y[idx]
        edge = (np.abs(a) > half - 0.075) | (up > lid - 0.10)
        seen = (x[idx] < beam) if not flip else np.ones(len(idx), bool)  # already through the beam
        light = np.where(edge, rim, shell)[:, None] * c[name]
        for j, (px, py, r) in enumerate(packed):
            if flip and py > 0:
                continue
            d = np.hypot(a - px, up - py - jump * (0.5 + 0.5 * (j % 2))) - r
            into = d < 0
            light[into] = c["blue"] * 0.10 if name != "blue" else c["orange"] * 0.10
            light[np.abs(d) < 0.028] = c[name] * rim * 0.75
            if hot[j] > 0.02:
                light[into] += c["white"] * (1.25 * hot[j])
        ghost = np.where(edge, 0.5, 0.0)[:, None] * c["steel"]
        rgb[idx] += np.where(seen[:, None], light, ghost)
        if k % len(CASES) == ALIVE and not flip:
            alive = (at, half, lid)
    return alive


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(stopped=99.0, speed=0.0, act=0, acted=999.0, now=0.0, clock=0.0, loud=False)
        st["past"].clear()
        st["hot"][:] = 0
    way = -1 if f.reverse else 1

    # --- the belt: a slow feed, jolts with the kick, and somebody on the stop button
    st["stopped"] += beats
    st["acted"] = min(999.0, st["acted"] + beats)
    landed = weigh(st, f, s, beats)
    drop = landed or s.drop and f.track is not None and f.track.phrase is not None and st["stopped"] > 16
    if drop:
        if st["acted"] > 40:  # every time the weight comes back somebody else has the next case
            st["act"] += 1
            st["acted"] = 0.0
        k = np.round((st["belt"] / APART - ALIVE) / len(CASES)) * len(CASES) + ALIVE
        st["belt"], st["speed"], st["stopped"] = float(k * APART), 0.0, 0.0
        st["hot"][:] = 1.0
    t = st["stopped"]
    loud = st["loud"] or t < 12
    if t < 16:
        want = 0.0
    elif t < 64:  # on, back for another look, on
        want = (0.55, 0.55, -0.55, 0.55)[int(t // 8) % 4]
    else:
        want = 0.42 if loud else 0.17
        if loud and ear.beats // 16 % 4 == 3:
            want = -0.6
    st["speed"] += (want - st["speed"]) * (1 - np.exp(-beats / 0.35))
    st["belt"] += way * beats * st["speed"] * (0.55 + 1.3 * ear.thump * s.drive)

    # --- the synth lights up what's packed, one object a note
    st["hot"] *= np.exp(-beats / 0.8)
    if h.note:
        st["slot"] = (st["slot"] + 1) % 4
        st["hot"][st["slot"]] = 1.0
    st["hot"][st["slot"]] = max(st["hot"][st["slot"]], 0.75 * h.level * h.on)

    # In the quiet the beam stands in the middle and has to find them. In the loud it's wide open.
    st["beam"] += ((1.6 if loud else 0.55) - st["beam"]) * (1 - np.exp(-beats / 2.0))
    if drop:
        st["beam"] = 1.6

    awake = 0.35 + 0.65 * min(1.0, 3 * f.energy)
    held = t < 16  # the one that stopped the belt
    escaped = st["act"] > 0 and st["act"] % 2 == 0
    alive = None
    if not held:
        shell, rim = (0.42 + 0.25 * ear.thump, 1.0) if loud else (0.0, 0.34)
        jump = 0.13 * ear.crack * s.drive
        alive = draw(st, c, rgb, st["belt"], False, st["beam"], shell * awake, rim * awake, jump,
                     st["hot"] * s.hero_light * (1.0 if loud else 0.42))
        if not loud:  # the beam itself, a hard thin cut through the rails
            cut = np.abs(st["x"] - st["beam"]) < 0.035
            rgb[cut] = c["beam"] * (0.35 + 0.4 * ear.thump) * awake

    # --- something alive, always on the near face: first inside its case, then out and all over it
    front, along = st["front"], st["way"]
    st["run"] += beats * ((0.40 + 0.35 * ear.thump) if loud else 0.10)
    out = loud and escaped
    if held:
        punch = 0.62 + 0.38 * np.exp(-t / 2) + 0.12 * ear.thump
        if escaped:  # what's left of the case: cold blue bars, and slots torn in them
            torn = ((along * 6 + 0.5 * np.floor(t)) % 1.0) < 0.55
            glow = c["blue"] * (np.where(torn, 0.95, 0.25) * st["bars"] * punch)[:, None]
        else:
            nudge = 0.0 if t < 8 else (0.42, -0.42)[int(t // 2) % 2] * min(1.0, 4 * (t % 2))
            solid = np.abs(st["x"][front] - nudge) < (1.6 if t < 8 else 1.12)
            tone = c["orange"] if st["act"] % 4 != 3 else c["green"]
            glow = tone * (solid * st["bars"] * min(1.0, punch))[:, None]
        rgb[front] += glow.astype(np.float32)
    if held or out or alive:
        blob = np.zeros(len(front), np.float32)
        count = 7 if escaped else 1 if st["act"] < 3 else 2
        for i in range(count):
            turn = 1 if i % 2 == 0 else -1
            behind = ((st["run"] * (1 + 0.23 * i) + i * 4 / count) * 1 - along * turn) % 4  # how far it has passed each light
            size = 0.42 if escaped else 0.60
            nose = np.minimum(1.0, (4 - behind) / 0.05) * (behind > 3.96)
            blob = np.maximum(blob, np.maximum(np.clip(1.25 * (1 - behind / size), 0, 1), nose))
        if alive and not held and not out:
            at, half, lid = alive
            blob *= (np.abs(st["x"][front] - at) < half - 0.09) & (st["y"][front] < lid) & (st["x"][front] < st["beam"])
        if escaped:  # they stay up on the posts and the rail, the floor is for the belt
            blob *= np.where(along > 3.0, 0.45, 1.0)
        blob *= 1.0 if loud else 0.4
        rgb[front] = rgb[front] * (1 - np.minimum(1.0, 1.6 * blob))[:, None] + c["alive"] * blob[:, None]
    rgb *= s.light if not h.on else max(s.light, 0.6 * s.hero_light)
