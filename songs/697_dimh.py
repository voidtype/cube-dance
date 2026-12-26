"""A mezzaluna on a chopping board. One huge ice-white curved blade rocks from side to side along the floor of the
cube, and wherever it passes, the green sprigs lying on the frame are cut shorter: long stalks, then dashes, then
crumbs, until a fresh bunch is thrown on. The drop lifts the blade out and brings it down crossways, slamming into
one front post on the kick and the other on the next, and the dashes are chopped to dots that hop on every hit.
After a while it chops floor and ceiling instead, and the second drop has two blades that meet and part.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "D.I.M.H.", "artist": "Knife Party", "bpm": 128, "seconds": 345}
SWATCHES = {"ice": "#e4f6ff", "herb": "#12b52c", "lime": "#8cff1e", "stalk": "#046a30", "steel": "#58b8e8"}
CUTS = np.array([1.5, 2.5, 4, 6, 9], np.float32)  # pieces on one edge after each pass of the blade
R = 1.9


def setup(cube):
    g = Place(cube)
    xyz = np.stack((g.x, g.y, g.z), 1)
    along = (np.take_along_axis(xyz, np.abs(xyz).argmin(axis=1)[:, None], 1)[:, 0] + 1) / 2
    return {"hero": Hero("bass"), "score": Score(fade=False), "x": (g.x * 1.3).astype(np.float32),
            "y": (g.y * 1.3).astype(np.float32), "deep": ((1 - g.z) / 2).astype(np.float32),
            "along": along.astype(np.float32), "lane": (g.edge * 0.37 % 1).astype(np.float32),
            "cut": np.zeros(cube.n, np.int64), "was": np.zeros(cube.n, bool), "pos": 0.0, "hop": 0.0, "hop_to": 0.0,
            "loud": 0.0, "slow": 0.0, "top": 1e-3, "chop": False, "seen": False, "low": 0.0, "blows": 0, "acts": 0,
            "since": 99.0, "hit": 0.0, "crack": 0.0, "slam": 0.0, "bunch": 0, "fresh": 0.0, "count": 0.0}


def blade(x, y, angle, push, thick):
    """A crescent whose belly reaches ``push`` metres out from the middle, facing ``angle``."""
    co, si = float(np.cos(angle)), float(np.sin(angle))
    out, over = x * co + y * si, y * co - x * si
    here = np.hypot(out - (push - R), over) - R
    back = np.hypot(out - (push - R - thick), over) - R
    body = np.clip(-here * 16, 0, 1) * np.clip(back * 16, 0, 1)
    return body, np.clip(1 - np.abs(here + 0.05) / 0.07, 0, 1)


def weigh(m, f, s):
    """No phrases are known for this song, so tell its loud parts from its quiet ones by weight."""
    wave, dt = f.audio.wave, f.dt
    now = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else 0.3 * f.energy
    m["loud"] += (now - m["loud"]) * (1 - np.exp(-dt / 0.35))
    m["slow"] += (now - m["slow"]) * (1 - np.exp(-dt / min(5.0, 0.2 + m["count"] * s.span)))
    m["top"] = max(m["top"] * np.exp(-dt / 400), m["slow"], 1e-3)
    m["since"] += dt / s.span
    m["count"] += dt / s.span
    share = m["loud"] / m["top"]
    leap = m["count"] > 12 and m["loud"] > 1.2 * m["slow"] and share > 0.85
    began = False
    if not m["chop"] and (s.ear.kick or s.ear.beat) and (leap or m["seen"] and m["count"] > 96 and share > 0.92 or s.drop):
        m["chop"] = m["seen"] = began = True
        m["since"], m["slam"] = 0.0, 1.0
        m["acts"] += 1
    m["low"] = m["low"] + dt / s.span if share < 0.7 else 0.0
    if m["low"] > 3:
        m["chop"] = False
    return began


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m.update(chop=False, seen=False, acts=0, count=0.0, loud=0.0, slow=0.0, top=1e-3)
        m["cut"][:] = 0
    began = weigh(m, f, s)
    alive = min(1.0, 3 * f.energy)
    m["pos"] += beats
    if ear.beat:
        m["pos"] += 0.3 * (round(m["pos"]) - m["pos"])
        m["blows"] += 1
        m["hit"] = 1.0
        m["hop_to"] += 1.0
    if began:
        m["blows"], m["hit"] = 0, 1.0
    m["hit"] *= np.exp(-beats / 0.42)
    m["slam"] *= np.exp(-beats / 2)
    m["fresh"] *= np.exp(-beats / 1.2)
    m["crack"] = 1.0 if ear.snap else m["crack"] * np.exp(-beats / 0.4)
    m["hop"] += (m["hop_to"] - m["hop"]) * (1 - np.exp(-beats / 0.12))
    for k in ("hit", "slam", "fresh", "crack", "hop"):
        m[k] = float(m[k])  # plain numbers keep the arrays in single precision
    level = float(h.level)
    x, y, deep, along = m["x"], m["y"], m["deep"], m["along"]
    chop = m["chop"]
    turn = int(m["since"] // 32) if chop else 0

    # --- the blade ------------------------------------------------------------
    if chop:
        across = turn % 2 == 0
        first = (0.0 if across else -np.pi / 2) + np.pi * (m["blows"] % 2)
        push = 0.35 + 1.03 * m["hit"]
        body, edge = blade(x, y, first, push, 0.8)
        if m["acts"] % 2 == 0 or turn % 4 >= 2:
            twin, line = blade(x, y, first + np.pi, push, 0.8)
            body, edge = np.maximum(body, twin), np.maximum(edge, line)
    else:
        rock = -np.pi / 2 + 0.62 * np.sin(np.pi * m["pos"] / 2)
        body, edge = blade(x, y, rock, 1.38, 0.5)
        over = body > 0.5
        m["cut"] += over & ~m["was"]
        np.minimum(m["cut"], len(CUTS) - 1, out=m["cut"])
        m["was"] = over
        bunch = int(m["pos"] // 32)
        if bunch != m["bunch"]:  # a fresh bunch on the board
            m["bunch"], m["fresh"] = bunch, 1.0
            m["cut"][:] = 0

    # --- the herbs ------------------------------------------------------------
    if chop:
        places = along * 7 + m["lane"] + 0.5 * m["hop"]
        duty = 0.36 + 0.22 * level + 0.18 * m["slam"]
    else:
        places = along * CUTS[m["cut"]] + m["lane"]
        duty = 0.36 + 0.10 * ear.thump * s.drive
    part = places % 1.0
    soft = 9 if chop else 14
    herb = np.clip((duty / 2 - np.abs(part - 0.5)) * soft, 0, 1) * (1 - 0.92 * deep)
    kind = (np.floor(places - 0.5 * np.floor(m["hop"]) * chop) % 3).astype(int)
    tints = np.stack((c["herb"], c["lime"], c["herb"] if chop else c["stalk"]))
    if chop:
        gain = 0.6 + 0.4 * m["hit"]
        rgb += tints[kind] * (herb * gain * alive)[:, None]
        rgb += c["ice"] * (0.8 * m["crack"] * herb * (kind == 1) * alive)[:, None]
    else:
        gain = (0.4 + 0.2 * ear.thump + 0.3 * m["fresh"]) * (0.4 + 0.6 * s.drive)
        rgb += tints[kind] * (herb * gain * alive)[:, None]
    # The blade cuts a dark gap out of the green, then shines in it
    rgb *= (1 - body)[:, None]
    shine = (0.62 + 0.38 * m["hit"]) if chop else 0.55 + 0.25 * level
    steel = c["steel"] + edge[:, None] * (c["ice"] - c["steel"])
    if chop:
        steel = 0.35 * steel + 0.65 * c["ice"]
    rgb += steel * (body * (0.55 + 0.45 * edge) * shine * (1 - 0.45 * deep) * alive)[:, None]
