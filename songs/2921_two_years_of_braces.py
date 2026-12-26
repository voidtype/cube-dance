"""Two years of braces in one song. Big ivory teeth hang round the front of the frame, all at odds: twisted, hiding behind
their neighbours, with a gap you could post a letter through. A silver wire threads across them with a turquoise bead on
each, a click tighter all the time. The drop snips it: the wire pings off round the frame, the beads fly, and there's the whole
mouth, dead level and blazing, chattering to the break with pink gums pumping behind it."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "02_Smile", "artist": "", "bpm": 175, "seconds": 330}
SWATCHES = {"ivory": "#ffd9a0", "white": "#fff6e6", "steel": "#8fa8c8", "bead": "#00e0c0", "gum": "#ff2f4a"}
PER = 4  # teeth to an edge, and a molar in every corner


def setup(cube):
    g, rng = Place(cube), cube.rng
    x, y, z = cube.xyz.T
    axis = np.abs(cube.xyz).argmin(axis=1)
    line = np.select([axis == 0, axis == 1], [x, y], z)
    slot = np.clip((line + 0.97) / 1.94 * PER, 0, PER - 1e-3)
    tooth = g.edge * PER + slot.astype(int)
    tooth[g.corner] = 48 + g.near[g.corner]
    local = np.where(g.corner, 0.0, slot % 1 - 0.5)
    deep = np.select([axis == 0, axis == 1], [np.abs(y), np.abs(x)], np.abs(y))
    deep = np.where(g.corner, 0.0, (deep - 1.15) / 0.36)  # -0.5 on the inside of the frame, 0.5 outside
    # The front mouth in order: along the top, down the right, back along the bottom, up the left
    corner = {tuple(np.sign(p).astype(int)): 48 + i for i, p in enumerate(cube.corner_xyz)}
    mouth = ([corner[-1, 1, 1]] + [40, 41, 42, 43] + [corner[1, 1, 1]] + [3, 2, 1, 0] + [corner[1, -1, 1]]
             + [7, 6, 5, 4] + [corner[-1, -1, 1]] + [8, 9, 10, 11])
    front = np.zeros(56, bool)
    front[mouth] = True
    place = np.full(56, 99)
    place[mouth] = np.arange(20)
    mid = np.array([cube.xyz[tooth == i].mean(axis=0) for i in range(56)])
    # The same path measured light by light, 0 to 4
    a, b = (x + 1.35) / 2.7, (y + 1.35) / 2.7
    lap = np.select([(b >= a) & (b >= 1 - a), a >= b, a >= 1 - b], [a, 2 - b, 2 - b], 3 + b)
    lap = np.where((b < a) & (b < 1 - a), 3 - a, lap) % 4
    tilt, off = rng.uniform(0.35, 0.9, 56) * rng.choice([-1, 1], 56), rng.uniform(-0.2, 0.2, 56)
    size = rng.uniform(0.22, 0.44, 56)
    size[42] = -1.0  # the gap
    return {"hero": Hero("bass", 60, 300), "score": Score(), "at": g, "tooth": tooth, "local": local, "deep": deep,
            "mouth": np.array(mouth), "front": front, "here": front[tooth] & (z > 0.9), "place": place, "mid": mid, "lap": lap,
            "tilt": tilt, "off": off, "size": size, "bad": np.ones(56), "hit": np.zeros(56), "wave": 9.0, "step": 0,
            "wire": np.abs(np.abs(deep) - 0.36) < 0.05, "side": (axis == 2) & ~g.corner, "back": (1.35 - z) / 2.7,
            "snip": 9.0, "spin": 0.0, "kicks": 0, "tight": 0.0, "one": 0, "creak": 0, "weight": False, "low": 0.0, "held": 0.0, "most": 1e-4, "near_by": 0.0, "away": 0.0,
            "on": 0.0, "jaw": 0.5, "deep": 0.5, "soft": 0.0, "rock": 0.0, "row": np.abs(mid[:, 1]) > 0.9}


def weigh(m, f, s, beats):
    """The low end as it comes off the desk. True on the frame it lands after a stretch without."""
    wave, was = f.audio.wave, m["weight"]
    if f.discontinuity:
        m.update(low=0.0, held=0.0, away=0.0, near_by=0.0)
    if wave is None or len(wave) < 64:
        m["weight"] = s.drive > 0.5
    else:
        mono = np.asarray(wave).mean(axis=1, dtype=np.float64)
        total, n = np.cumsum(mono), len(mono) // 16
        low = float(np.sqrt(np.square((total[n:] - total[:-n]) / n).mean()))
        now = float(np.sqrt(np.square(mono).mean()))
        m["low"] += (low - m["low"]) * (1 - np.exp(-f.dt / 0.12))
        m["held"] = max(m["low"], m["held"] * np.exp(-f.dt / 1.5))
        m["most"] = max(m["held"], m["most"] * np.exp(-f.dt / 600), 1e-4)
        m["near_by"] += (now - m["near_by"]) * (1 - np.exp(-f.dt / (0.1 if now > m["near_by"] else 0.5)))
        big, part = (0.25, 0.3) if was else (0.4, 0.6)
        m["weight"] = m["held"] > big * m["most"] and m["held"] > part * m["near_by"] and f.energy > 0.05
    lands = m["weight"] and not was and m["away"] > 12
    m["away"] = 0.0 if m["weight"] else m["away"] + beats
    return lands


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    mid, front, mouth = m["mid"], m["front"], m["mouth"]
    # The braces stay on until the low end really lands, and the jaw opens as far as the bass is heavy
    snip = weigh(m, f, s, beats)
    heavy = m["held"] / m["most"]
    snip = snip or m["snip"] > 24 and m["weight"] and (s.drop or heavy > 0.8 and m["deep"] < 0.64)
    m["deep"] += (heavy - m["deep"]) * (1 - np.exp(-beats / 6))
    m["jaw"] += (np.clip((heavy - 0.5) / 0.3, 0, 1) - m["jaw"]) * (1 - np.exp(-beats / (0.3 if heavy > 0.75 else 2)))
    m["on"] += (m["weight"] - m["on"]) * (1 - np.exp(-beats / (0.1 if m["weight"] else 0.8)))
    drive = m["on"]
    playing = drive > 0.45
    # Without the beat, the wire and the teeth shine only as much as the tune does, and sag when it draws breath
    m["soft"] = 0.0 if m["weight"] or 0 < m["away"] < 4 else max(m["near_by"], m["soft"] * np.exp(-f.dt / 40), 1e-3)
    sing = 0.15 + 0.85 * min(1.0, m["near_by"] / m["soft"]) ** 2 if m["soft"] else 0.6
    if f.discontinuity:
        m["hit"][:] = 0
        m["snip"] = 9.0
    m["snip"] += beats
    m["rock"] += beats * 0.8
    m["wave"] += beats
    m["hit"] *= np.exp(-beats / 0.55)

    # How badly the teeth sit: awful at first and in a breakdown, level from the drop on
    if snip:
        m["snip"], m["tight"], m["jaw"] = 0.0, 0.0, 1.0
        m["bad"][:] = 0.0
        m["hit"][front] = 1.0
    elif not playing:
        m["tight"] = min(1.0, m["tight"] + beats / 72)
        m["bad"] += (1 - 0.55 * m["tight"] - m["bad"]) * (1 - np.exp(-beats / 3))
    else:
        m["bad"] *= np.exp(-beats / 1.5)
    if ear.snap or ear.beat and not playing:  # one of them creaks and sulks
        m["creak"] = (m["creak"] + 7) % 20
        m["bad"][mouth[m["creak"]]] = 1.0 if not playing else 0.7

    # Who bites when. A new way every eight bars.
    act = s.scene % 4
    if playing and (ear.kick or ear.snap):
        m["kicks"] += ear.kick
        which = np.zeros(56, bool)
        if act == 0:  # the jaws chatter: top on the kick, bottom on the snare
            which = mid[:, 1] > 0.9 if ear.kick else mid[:, 1] < -0.9
        elif act == 1:  # every third tooth, running round
            which = (m["place"] % 4 == m["kicks"] % 4) | (ear.snap and not ear.kick) & (np.abs(mid[:, 1]) < 0.9)
        elif act == 2:  # from the middle outwards
            m["wave"] = 0.0
        else:  # left cheek, right cheek
            which = mid[:, 0] * (1 if ear.kick else -1) > 0.3
        m["hit"][which & (front | (ear.kick and act != 1))] = 1.0
    if m["wave"] < 2 and act == 2:
        reach = np.abs(mid[:, 0]) + 0.6 * (1.3 - np.abs(mid[:, 1]))
        m["hit"][front & (np.abs(reach - 2.4 * m["wave"]) < 0.3)] = 1.0

    # --- the teeth --------------------------------------------------------------------------------
    t, bad = m["tooth"], m["bad"]
    half = 0.36 + (m["size"] - 0.36) * bad
    lean = m["local"] + (m["tilt"] * bad * (1 + 0.8 * np.sin(m["rock"] + 2.1 * np.arange(56))))[t] * m["deep"] + (m["off"] * bad)[t]
    tooth = (np.abs(lean) < half[t] - 0.25 * np.square(m["deep"]) * 0.4)
    rest = front * np.where(m["row"], 0.42, 0.5 * np.clip(1.5 - m["snip"] / 16, 0, 1)) * (0.7 + 0.3 * h.level) * (0.45 + 0.55 * m["jaw"])
    rest = rest + ~front * 0.55 * np.clip(1.6 - m["snip"] / 12, 0, 1)  # the grin goes all the way to the back teeth
    if not playing:  # only the top row, breathing, and one tooth that aches
        rest = front * (mid[:, 1] > 0.9) * (0.3 + 0.55 * sing)
        rest[mouth[m["creak"]]] += 0.3
    glow = rest + 0.85 * m["hit"] * (0.3 + 0.7 * drive * (0.4 + 0.6 * m["jaw"]))
    hot = np.clip(m["hit"], 0, 1)[:, None]
    tone = (c["ivory"] * (1 - hot) + c["white"] * hot) * glow[:, None]
    rgb += tone[t] * (tooth * alive)[:, None]

    # --- gums: the bass pumps back from the front along the sides ------------------------------------
    pump = drive * alive * (0.25 + 0.75 * max(ear.rumble, ear.thump))
    gum = m["side"] * (m["back"] < 0.15 + 0.75 * pump) * pump * 0.7
    rgb += c["gum"] * gum[:, None]
    rgb *= s.light

    # --- wire and beads ---------------------------------------------------------------------------------
    m["spin"] += beats * (0.25 + 0.35 * ear.air) * drive
    if not playing or m["snip"] > 90:
        drawn = m["lap"] < 4 * min(1.0, 0.35 + m["tight"])
        shine = 0.45 + 0.55 * (np.abs((m["lap"] * 2 - m["rock"] * 0.6) % 1 - 0.5) < 0.08)
        fade = (1 - drive) * alive * s.light * sing
        rgb += c["steel"] * (m["here"] * m["wire"] * (m["at"].y > 0.7 - 1.7 * m["tight"]) * drawn * shine * fade * 0.85)[:, None]
        bead = m["here"] * drawn * (np.abs(m["local"]) < 0.10) * (m["at"].y > 0.7) * ~m["at"].corner * fade
        rgb *= (1 - bead)[:, None]
        rgb += c["bead"] * (bead * 0.85)[:, None]
    if playing:  # the beads never do come down
        count = 4 if act == 3 else 3
        gap = np.abs((m["lap"] * count / 4 - m["spin"] * (1 if act % 2 else -1)) % 1 - 0.5) * 4 / count
        bead = m["here"] * (gap < 0.045) * alive
        rgb *= (1 - bead)[:, None]
        rgb += c["bead"] * bead[:, None]
    if m["snip"] < 4:  # ping
        behind = (m["snip"] * 1.6 - m["lap"]) % 4
        whip = m["here"] * np.clip(1 - behind / 0.9, 0, 1) * (1 - m["snip"] / 4)
        rgb *= (1 - 0.8 * whip)[:, None]
        rgb += (c["steel"] + c["white"] * 0.4) * whip[:, None]

    # --- the smug one: each growl of the bass puts the gleam on another tooth ------------------------------
    if h.note:
        m["one"] = (m["one"] + 3) % 20
    gleam = tooth * m["here"] * (t == mouth[m["one"]]) * h.shine * alive * s.hero_light
    rgb += c["white"] * (gleam * (0.35 + 0.65 * h.level))[:, None]
