"""Two flats share one pulley line. There is a coral window low in one corner and a steel blue one high in
the corner furthest from it, and between them a cord that sags along the rails, round six edges and back.
One sends a small white shirt across, pulling it a tug at a time on the beat; a while later a paper note
comes back the other way round. Whoever is singing has their light up. The drop is both pulling at once: the
line snaps taut and hums between its two sides, coral from one end and blue from the other, and the place
where they meet is hauled back and forth. Later the whole wash goes out, the neighbours put their lights
on, and the two run along the line on opposite sides and swap windows without ever being seen."""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Strangers", "artist": "No Mana/Jantine", "bpm": 128, "seconds": 283}
SWATCHES = {"coral": "#ff4a30", "steel": "#2f7dff", "cord": "#a9a18f", "shirt": "#fffdf4", "note": "#ffd45e",
            "lamp": "#ff9d3a"}
KNOBS = {"sag": Knob(1.0, 0, 1.6), "windows": Knob(1.0, 0, 1.3)}
LOOP = (1, 5, 7, 6, 2, 3)  # corners the line runs through. The windows are at the first and the fourth.


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    way = np.full(cube.n, -9.0, np.float32)  # how far round the line each light is, in edges
    mid = np.zeros(cube.n, np.float32)       # 0 at a pulley, 1 half way along an edge
    high = np.ones(cube.n, bool)             # the upper or outer side of the truss
    for k in range(6):
        idx, along = cube.route(LOOP[k], LOOP[(k + 1) % 6])
        straight = np.asarray(cube.edges)[idx]
        way[idx] = np.where(straight | (along < 0.5), k + along, way[idx])
        way[idx] = np.where(way[idx] < -1, k + along, way[idx])
        mid[idx] = np.where(straight, 4 * along * (1 - along), 0)
        x, y, z = xyz[idx].T
        upper = np.abs(x) + np.abs(z) > 2.3 if LOOP[k] ^ LOOP[(k + 1) % 6] == 2 else y > np.sign(y) * 1.14
        high[idx] = upper | ~straight
    on = np.flatnonzero(way > -1)
    panes = []
    for k in LOOP + (0, 4):
        p = xyz - np.sign(np.asarray(cube.corner_xyz[k])) * 1.15
        reach = np.abs(p).max(axis=1)
        idx = np.flatnonzero(reach < 0.46)
        panes.append((idx, (reach[idx] > 0.36).astype(np.float32)))  # the glass and the sill round it
    return {"hero": Hero("voice", 280, 1200), "score": Score(), "on": on, "way": way[on] % 6, "mid": mid[on],
            "high": high[on], "panes": panes, "belt": 0.0, "tug": 0.0, "things": [], "beat": 0, "side": 0, "taut": 0.0,
            "runs": 9.0, "swapped": 0, "lamps": np.zeros(8), "bright": np.array([0.0, 0.0]), "meet": 1.5, "sway": 0.0}


def gap(way, at):
    """Edges from a place on the line, the short way round."""
    return (way - at + 3) % 6 - 3


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    m = s["score"].follow(f, h)
    ear, dt = m.ear, f.dt
    beats = dt / m.span * (0 if f.freeze else 1)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        s["things"].clear()
        s.update(runs=9.0, taut=0.0, tug=0.0)
        s["lamps"][:] = 0
    down = m.storm > 0.45 and m.drops > 0
    act = (m.scene + (2 if m.drops >= 2 else 0)) % 4 if down else -1
    if m.drop:
        s["things"].clear()
        s["beat"] = 0

    # --- the beat pulls the line, and things are pegged on it --------------------------------------
    if ear.beat:
        n = s["beat"]
        s["beat"] += 1
        s["tug"] += 0.5 if act == 1 else 0.25
        if act == 1:
            if n % 2 == 0:  # the whole wash: one from each window
                s["things"] += [[0.0, 0], [3.0, 1]]
        elif not down and n % 16 == 0:  # a shirt goes over, and eight beats later a note comes back
            s["things"].append([0.0, 0])
        elif not down and n % 16 == 8:
            s["things"].append([3.0, 1])
        if n % 8 == 0:
            s["side"] ^= 1
        if act == 2 and n % 16 == 0 and s["runs"] > 4:
            s["runs"] = 0.0
        if act == 3:
            s["lamps"][[2, 7, 4, 1, 6, 5][n % 6]] = 1.0
    if s["beat"] == 0 and not s["things"]:
        s["things"].append([0.0, 0])
        s["beat"] = 1
    pull = s["tug"] * (1 - np.exp(-beats / 0.22))
    s["tug"] -= pull
    for one in s["things"]:
        one[0] += pull
    s["things"] = [t for t in s["things"] if t[0] < (3.0 if t[1] == 0 else 6.0) - 0.12][-14:]

    # --- they change places in the dark ---------------------------------------------------------------
    was = s["runs"]
    s["runs"] = min(9.0, was + beats / 4)
    if was < 1 <= s["runs"]:
        s["swapped"] ^= 1
    if not down and s["swapped"] and m.calm > 4:
        s["swapped"] = 0  # home again for the quiet part
    away = s["runs"] < 1

    # --- the line -----------------------------------------------------------------------------------------
    on, way, mid, high = s["on"], s["way"], s["mid"], s["high"]
    s["taut"] += ((1.0 if act in (0, 2, 3) else 0.35 if act == 1 else 0.0) - s["taut"]) * (1 - np.exp(-beats / (0.15 if down else 2.0)))
    s["sway"] += beats
    taut = s["taut"]
    if taut < 0.6:  # slack: up at the pulleys and hanging along the middle of each edge
        hang = mid * (1 + 0.18 * np.sin(np.pi * s["sway"] / 8 + way * 2)) * f.knob["sag"] + 0.25 * ear.thump * m.drive
        cord = high == (hang < 0.62)
    else:  # taut: humming from one side of the truss to the other, over and back in two beats
        loops = 2 if act == 0 else 1 if act == 2 else 3
        hum = np.sin(np.pi * loops * way) * np.cos(np.pi * (ear.beats % 64 + f.audio.beat))
        cord = high == (hum > -0.12)
    if act in (0, 3):  # both pulling: the join is hauled towards whoever tugged last
        goal = 1.5 + (0.65 if s["beat"] % 2 else -0.65) + 0.35 * np.sin(np.pi * s["sway"] / 16)
        s["meet"] += (goal - s["meet"]) * (1 - np.exp(-beats / 0.12))
        first = np.abs(gap(way, 3.0 * s["swapped"])) < s["meet"]
        power = 0.50 + 0.35 * ear.thump + 0.25 * h.level
        if act == 3:
            power *= 0.45
        power += 0.7 * max(0.0, 1 - m.since / 2)
        ink = np.where(first[:, None], c["coral"], c["steel"])
        rgb[on] += ink * (cord * power * alive)[:, None]
        knot = np.abs(np.abs(gap(way, 3.0 * s["swapped"])) - s["meet"]) < 0.06
        rgb[on] += c["shirt"] * (knot * 0.9 * alive)[:, None]
    else:
        faint = 0.20 + 0.10 * h.level + 0.12 * ear.thump * m.drive + (0.18 if act == 2 else 0)
        dashes = 0.55 + 0.45 * ((way * 12 - 12 * (s["belt"] % 1)) % 1 < 0.6)
        rgb[on] += c["cord"] * (cord * dashes * faint * alive)[:, None]
    s["belt"] = (s["belt"] + pull) % 6

    # --- the washing ------------------------------------------------------------------------------------------
    for at, kind in s["things"]:
        off = np.abs(gap(way, at))
        if kind == 0:  # a shirt: a square body, and two sleeves along the cord
            body, sleeve = off < 0.075, (off < 0.135) & high
            here = off < 0.17
            ink = c["shirt"] if act != 1 else c["shirt"] * 0.35 + c["coral"] * 0.75
        else:  # a note: folded small, and it flutters
            body = off < (0.045 if act != 1 else 0.075) + 0.012 * np.sin(np.pi * s["sway"])
            sleeve, here = body, off < 0.12
            ink = c["note"] if act != 1 else c["steel"]
        rgb[on] *= (~here)[:, None]
        rgb[on] += np.minimum(ink, 1) * ((body | sleeve) * 1.1 * alive)[:, None]

    # --- the neighbours put a lamp on, and off again -------------------------------------------------------------
    s["lamps"] *= np.exp(-beats / 2.2)
    for k in np.flatnonzero(s["lamps"] > 0.04):
        idx, sill = s["panes"][k]
        rgb[idx] += c["lamp"] * ((1 - sill) * 0.55 * s["lamps"][k] * alive)[:, None]
    rgb *= m.light

    # --- the two windows. Whoever sings has their light up ----------------------------------------------------------
    for who, name in enumerate(("coral", "steel")):
        mine = 1.0 if down else 1.0 if who == s["side"] else 0.35
        goal = 0.0 if away else 0.30 + 0.75 * h.level * mine + 0.25 * ear.thump * down
        s["bright"][who] += (goal - s["bright"][who]) * (1 - np.exp(-dt / (0.04 if goal > s["bright"][who] else 0.14)))
        glow = s["bright"][who] * f.knob["windows"] * alive * m.hero_light
        idx, sill = s["panes"][3 * (who ^ s["swapped"])]
        rgb[idx] *= 0.15
        rgb[idx] += (c[name] * 1.15) * ((1 - 0.65 * sill) * glow)[:, None]
        if away:  # running along the line, one on each side of it, so they never meet
            q = s["runs"]
            at = 3 * (who ^ s["swapped"]) + 3 * q * q * (3 - 2 * q)
            off = np.abs(gap(way, at))
            tail = gap(way, at)
            rgb[on] *= (off > 0.16)[:, None]
            rgb[on] += c[name] * ((off < 0.09) * 1.3 + ((tail < 0) & (tail > -0.55)) * high * 0.45)[:, None]
