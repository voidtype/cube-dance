"""Two flats share one pulley line. There is a coral window low in one corner and a steel blue one high in
the corner across from it. The cord between them sags along two edges on the way over, and comes home the long
way round the back.
One sends a small white shirt across, pulling it a tug at a time on the beat; a while later a paper note
comes back round the back. Whoever is singing has their light up. Before a drop the washing is in and there is only a slack cord between two
windows. The drop is both pulling at once: the cord snaps taut into one unbroken line round the front, half coral and
half blue, with a white flash where they meet, and each beat hauls the join over. In the second drop the windows have
changed corners, and the join slams from one side of the front to the other. In between the whole wash goes out, more
neighbours put their lights on, and the two run along the line on opposite sides and swap windows without being seen."""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Strangers", "artist": "No Mana/Jantine", "bpm": 128, "seconds": 283}
SWATCHES = {"coral": "#ff4a30", "steel": "#2f7dff", "cord": "#a9a18f", "shirt": "#fffdf4", "note": "#ffd45e",
            "lamp": "#ff9d3a"}
KNOBS = {"sag": Knob(1.0, 0, 1.6), "windows": Knob(1.0, 0, 1.3)}
LOOP = (1, 5, 7, 6, 2, 3)  # corners the line runs through. The windows are at the first and the third.
# Places on the line are 0 to 6: 0 is the first window, 3 the other, however many edges are between.
PACE = np.array([1.5, 1.5, 0.75, 0.75, 0.75, 0.75], np.float32)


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
    leg = np.floor(way[on]).astype(int) % 6
    line = np.r_[0, np.cumsum(PACE)][leg].astype(np.float32) + (way[on] % 1) * PACE[leg]
    panes = []
    for k in (1, 5, 6, 7, 2, 3, 0, 4):
        p = xyz - np.sign(np.asarray(cube.corner_xyz[k])) * 1.15
        reach = np.abs(p).max(axis=1)
        idx = np.flatnonzero(reach < 0.46)
        panes.append((idx, (reach[idx] > 0.36).astype(np.float32)))  # the glass and the sill round it
    # The front as one closed line: how far each light is from the bottom left corner, 0 to 2 edges, either way round
    front = np.flatnonzero(xyz[:, 2] > 0.93)
    fx, fy = np.clip(xyz[front, 0] / 1.3, -1, 1), np.clip(xyz[front, 1] / 1.3, -1, 1)
    through = np.flatnonzero(np.abs(xyz[:, 2]) <= 0.93)
    return {"front": front, "home": ((fx + fy + 2) / 2, np.where(fx > fy, 1.0, -1.0).astype(np.float32)),
            "other": ((fx - fy + 2) / 2, np.where(fx > -fy, 1.0, -1.0).astype(np.float32)), "through": through,
            "deep": (1 - xyz[through, 2] / 1.0) / 2, "tx": xyz[through, 0], "ty": xyz[through, 1], "pull": 1.0, "join": 0.0, "hauled": 9.0,
            "sung": None, "since": 999.0, "drops": 0, "count": 0,
            "hero": Hero("voice", 280, 1200), "score": Score(), "on": on, "way": line % 6, "pace": PACE[leg], "dim": np.where(np.asarray(cube.corners)[on], 0.3, 1.0).astype(np.float32), "mid": mid[on],
            "high": high[on], "panes": panes, "belt": 0.0, "tug": 0.0, "things": [], "beat": 0, "side": 0, "taut": 0.0,
            "runs": 9.0, "swapped": 0, "lamps": np.zeros(8), "bright": np.array([0.0, 0.0]), "meet": 1.5, "sway": 0.0, "tugs": []}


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
        s["things"].clear(), s["tugs"].clear()
        s.update(runs=9.0, taut=0.0, tug=0.0)
        s["lamps"][:] = 0
    # With a deck the choruses are known, and only they count. Without one, whatever the ear calls a drop.
    song = f.track if f.track and f.track.phrase else None
    chorus = bool(song and song.phrase.kind == "chorus")
    if f.discontinuity:
        s.update(sung=None, since=999.0, drops=0, count=0)
    s["since"] = min(999.0, s["since"] + beats)
    s["count"] += ear.beat
    drop = chorus and s["sung"] is False if song else m.drop
    s["sung"] = chorus if song else None
    if drop:
        s["since"], s["count"] = 0.0, 0
        s["drops"] += 1
    since = s["since"]
    down = chorus or m.storm > 0.45 and s["drops"] > 0 and since < 400
    late = s["drops"] >= 2 or chorus and (song.progress or 0) > 0.6
    coming = song and not chorus and song.next_phrase and song.next_phrase.kind == "chorus" and song.next_phrase_in is not None
    togo = song.next_phrase_in / m.span if coming else 99.0  # beats to the next chorus the deck has marked
    strip = togo < 8 and since > 8  # the washing is in: two windows and a slack cord
    down = down and not strip
    act = (s["count"] // 32 + (3 if late else 0)) % 4 if down else -1
    if down and song and not chorus:  # between the choruses the line is for washing, never for pulling
        act = 1 + s["count"] // 32 % 2
    haul = act in (0, 3)
    crossed = haul and late and act == 3  # the windows are in the other two corners
    intro = f.track is not None and f.track.phrase is not None and f.track.phrase.kind == "intro"
    busy = m.drive > 0.5 and (down or not intro) and not strip  # an intro is only the cord, a shirt and a note
    if strip:
        s["things"].clear(), s["tugs"].clear()
        s["lamps"] *= np.exp(-beats / 0.3)
    s["hauled"] += beats
    if drop:
        s["things"].clear(), s["tugs"].clear()
        s["runs"], s["swapped"], s["hauled"] = 9.0, 0, 0.0
        s["beat"] = 0

    # --- the beat pulls the line, and things are pegged on it --------------------------------------
    if ear.beat:
        n = s["beat"]
        s["beat"] += 1
        s["tug"] += 0.5 if act == 1 else 0.25
        if act == 1:
            if n % 2 == 0:  # the whole wash: one from each window
                s["things"] += [[0.0, 0], [3.0, 1]]
        elif strip:
            pass
        elif not down and n % 16 == 0:  # a shirt goes over, and eight beats later a note comes back
            s["things"].append([0.0, 0])
        elif not down and n % 16 == 8:
            s["things"].append([3.0, 1])
        if n % 8 == 0:
            s["side"] ^= 1
        if act == 2 and n % 16 == 0 and s["runs"] > 4:
            s["runs"] = 0.0
        if haul:
            s["pull"], s["hauled"] = -s["pull"], 0.0
        elif busy:
            s["tugs"] = [0.0]
        if act == 3:  # the neighbours at the back
            s["lamps"][[2, 6, 4, 7][n % 4]] = 1.0
    if ear.snap and busy and not haul:  # the two corners at the front with nobody we know behind them
        s["lamps"][(1, 5)[s["beat"] // 2 % 2]] = 1.0
    if s["beat"] == 0 and not s["things"] and not haul and not strip:
        s["things"].append([0.0, 0])
        s["beat"] = 1
    pull = s["tug"] * (1 - np.exp(-beats / 0.22))
    s["tug"] -= pull
    for one in s["things"]:
        one[0] += pull
    s["things"] = [t for t in s["things"] if t[0] < (3.0 if t[1] == 0 else 6.0) - 0.12][-8:]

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
    if haul:  # both pulling: one line right round the front, and the join is hauled over on every beat
        s["join"] += ((0.85 if crossed else 0.42) * s["pull"] - s["join"]) * (1 - np.exp(-beats / 0.10))
        far, route = s["other" if crossed else "home"]
        meet = 1 + route * s["join"]
        hit = float(np.exp(-s["hauled"] / 0.35))
        power = (0.80 if crossed else 0.62) + 0.22 * hit + 0.12 * h.level
        if since < 8:
            power = max(power, 1.0 if crossed else 0.85)
        ink = np.where((far < meet)[:, None], c["coral"], c["steel"])
        ink[np.abs(far - meet) < 0.05 + 0.05 * hit + 0.30 * max(0.0, 1 - since)] = c["shirt"]
        rgb[s["front"]] = ink * (power * alive)
        # what's pulled in goes off down the sides, from whoever just won
        goes = np.abs(s["deep"] - 0.9 * s["hauled"]) < 0.16
        winner = s["tx"] * s["pull"] > 0
        some = goes & winner
        rgb[s["through"][some]] = (c["coral"] if s["pull"] > 0 else c["steel"]) * (0.9 * (1 - 0.6 * min(1.0, s["hauled"])) * alive)
    else:
        faint = 0.20 + 0.10 * h.level + (0.20 * ear.thump + 0.05 * ear.rumble) * busy
        dashes = 1.0 if down or strip else 0.55 + 0.45 * ((way * 12 - 12 * (s["belt"] % 1)) % 1 < 0.6)
        rgb[on] += c["cord"] * (cord * dashes * faint * alive * s["dim"])[:, None]
        if down:  # each half still wears the colour of whoever holds it, and the bass pumps it
            first = np.abs(gap(way, 3.0 * s["swapped"])) < 1.5 + 0.5 * np.sin(np.pi * s["sway"] / 4)
            rgb[on] += np.where(first[:, None], c["coral"], c["steel"]) * (cord * (0.04 + 0.5 * ear.rumble + 0.25 * ear.thump) * alive)[:, None]
    s["belt"] = (s["belt"] + pull) % 6

    # --- a tug runs down the line from both ends on every kick ---------------------------------------------
    s["tugs"] = [q + beats for q in s["tugs"] if q + beats < 2]
    for q in s["tugs"]:
        out = np.minimum(np.abs(gap(way, 0.0)), np.abs(gap(way, 3.0)))  # 1.5 half way between them
        some = np.flatnonzero(np.abs(out - 0.8 * q) < 0.09 * s["pace"])
        near = np.abs(gap(way[some], 3.0 * s["swapped"])) < 1.5
        rgb[on[some]] += np.where(near[:, None], c["coral"], c["steel"]) * (1.3 - 0.4 * q)

    # --- the washing ------------------------------------------------------------------------------------------
    for at, kind in s["things"]:
        some = np.flatnonzero(np.abs(gap(way, at)) < 0.17 * s["pace"])
        off, up = np.abs(gap(way[some], at)) / s["pace"][some], high[some]
        if kind == 0:  # a shirt: a square body, and two sleeves along the cord
            drawn = (off < 0.075) | (off < 0.135) & up
            ink = c["shirt"] if act != 1 else c["shirt"] * 0.35 + c["coral"] * 0.75
        else:  # a note: folded small, and it flutters
            drawn = off < (0.045 if act != 1 else 0.075) + 0.012 * np.sin(np.pi * s["sway"])
            ink = c["note"] if act != 1 else c["steel"]
        rgb[on[some]] = np.minimum(ink, 1) * (drawn * 1.1 * alive)[:, None]

    # --- the neighbours put a lamp on, and off again -------------------------------------------------------------
    s["lamps"] *= np.exp(-beats / (2.2 if act == 3 else 0.7))
    for k in np.flatnonzero(s["lamps"] > 0.04):
        idx, sill = s["panes"][k]
        rgb[idx] += c["lamp"] * ((1 - sill) * 0.55 * s["lamps"][k] * alive)[:, None]
    rgb *= m.light

    # --- the two windows. Whoever sings has their light up ----------------------------------------------------------
    for who, name in enumerate(("coral", "steel")):
        mine = 1.0 if down else 1.0 if who == s["side"] else 0.35
        goal = 0.0 if away else 1.0 if haul else 0.30 + 0.75 * h.level * mine + 0.25 * ear.thump * down
        s["bright"][who] += (goal - s["bright"][who]) * (1 - np.exp(-dt / (0.04 if goal > s["bright"][who] else 0.14)))
        glow = s["bright"][who] * f.knob["windows"] * alive * m.hero_light
        idx, sill = s["panes"][(5, 1)[who] if crossed else 3 * (who ^ s["swapped"])]
        rgb[idx] *= 0.15
        rgb[idx] += (c[name] * 1.15) * ((1 - 0.65 * sill) * glow)[:, None]
        if away:  # running along the line, one on each side of it, so they never meet
            q = s["runs"]
            at = 3 * (who ^ s["swapped"]) + 3 * q * q * (3 - 2 * q)
            tail = gap(way, at) / s["pace"]
            off = np.abs(tail)
            rgb[on] *= (off > 0.16)[:, None]
            rgb[on] += c[name] * ((off < 0.09) * 1.3 + ((tail < 0) & (tail > -0.55)) * high * 0.45)[:, None]
