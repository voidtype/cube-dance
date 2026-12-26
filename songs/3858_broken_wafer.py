"""The breaking of the bread. A round bone-white wafer, thin as paper, is lifted from the floor to the roof
through violet incense, and three low gold flames bow as it goes by. It hangs there too long. The drop snaps
it into three crooked pieces that fly to three corners and lunge at each other on every bass note, black
teeth along the break. One flame is left in the corner nobody took. Each second drop, the bread is in the wine.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers, turned

API = 1
SONG = {"title": "Communion - Culprate Remix", "artist": "Ternion Sound/Culprate", "bpm": 140, "seconds": 245}
SWATCHES = {"bone": "#fff0d8", "incense": "#4a12b8", "flame": "#ff9a10", "wine": "#c00030"}
FEET = (0, 1, 5)  # three candles, and the fourth post without one
TRIOS = (((7, 4, 2), 1), ((6, 3, 0), 5))  # corners that never share an edge, and the one left over


def setup(cube):
    p = (cube.xyz / np.abs(cube.xyz).max(axis=0)).astype(np.float32)
    at, rng = Place(cube), cube.rng
    ends = np.array([[1 if k & b else -1 for b in (4, 2, 1)] for k in range(8)], np.float32)
    flames = []
    for k in FEET:
        way, u = cube.route(k, k ^ 2)
        side = k ^ (4 if k != 5 else 1)
        flames.append((way, u, *cube.route(k, side)))
    return {"hero": Hero("bass", 50, 300), "bell": Hero("lead", 300, 1000), "score": Score(), "at": at, "p": p, "ends": ends,
            "flames": flames, "lone": {k: cube.route(k, k ^ 2) for k in (1, 5)}, "crumbs": Walkers(cube, 12),
            "crook": ((rng.random(len(cube.runs)) - 0.5) * 0.30)[at.run].astype(np.float32),
            "up": 0.0, "shown": 0.0, "ring": 0.0, "turn": 0.0, "rise": 0.0, "lunge": np.zeros(3), "who": 0, "kick": 0.0,
            "grind": 0.0, "drops": 0, "broken": False, "place": ends[[7, 4, 2]].copy(), "heat": np.zeros(3), "gone": 0.0}


def flicker(t, k):
    return 0.5 + 0.5 * np.sin(9.1 * t + 2.1 * k) * np.sin(5.3 * t + 4.0 * k)


def candle(rgb, way, u, tall, col, power):
    """Bright at the wick, hard at the tip."""
    on = u < tall
    rgb[way[on]] = np.maximum(rgb[way[on]], col * (power * (1 - 0.55 * u[on] / max(tall, 1e-3)))[:, None])


def render(f, rgb):
    st, c = f.state, f.colour
    h, bell = st["hero"], st["bell"]
    s = st["score"].follow(f, h)
    ear, p, beats = s.ear, st["p"], f.dt / s.span
    bell.hear(f.audio, ear, f.dt, s.span)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["broken"], st["up"] = False, 0.0
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.35)
    if s.drop:
        st["drops"] += 1
        st["broken"], st["lunge"][:] = True, 1.0
        st["place"][:] = (0.0, 1.0, 0.0)  # all three start where the wafer hung
    elif st["broken"] and s.since > 24 and (s.storm < 0.2 or s.togo < 34):
        st["broken"], st["up"], st["shown"] = False, 0.0, 0.0  # made whole again, back on the floor
    broken = st["broken"]
    part = s.scene % 4
    wine = st["drops"] % 2 == 0 and st["drops"] > 0
    trio, empty = TRIOS[1 if wine else 0]

    # --- incense: thin coils going up the frame
    st["rise"] += beats * (0.05 + 0.06 * ear.air)
    coil = (p[:, 1] * 0.55 - st["rise"] + st["at"].around * 1.0 + 0.10 * np.sin(5 * p[:, 1] + 7 * st["rise"] + 3 * p[:, 0])) % 0.5
    smoke = (coil < 0.075) * np.clip(1.25 - st["at"].up, 0.25, 1)
    rgb += c["incense"] * (smoke * alive * (0.16 if broken else 0.34 + 0.35 * bell.shine))[:, None]

    if not broken:
        # --- the lifting: the bell and the bars raise it, then it hangs
        st["up"] += beats / 60 + 0.012 * bell.note
        if s.togo < 60:
            st["up"] = max(st["up"], min(1.0, st["up"] + beats / 20) if st["up"] < 1 - (s.togo - 14) / 46 else 0)
        st["up"] = up = min(1.0, st["up"])
        st["shown"] += (1 - st["shown"]) * (1 - np.exp(-beats / 4))
        st["ring"] = 1.0 if bell.note or h.note else st["ring"] * np.exp(-beats / 0.8)
        st["turn"] += beats * 0.10
        tremble = 0.05 * (up >= 1) * np.sin(f.t * 21) * ear.lift
        y = -1.18 + 2.36 * up
        for k, (way, u, over, v) in enumerate(st["flames"]):
            foot = p[way[0]]
            near = np.exp(-np.square((up - 0.13) / 0.12))  # it goes by and they bow
            tall = (0.17 + 0.07 * flicker(f.t, k) + 0.12 * st["kick"] * s.drive) * (1 - 0.75 * near)
            candle(rgb, way, u, tall, c["flame"], 0.95 * alive)
            candle(rgb, over, v, 0.08 + 0.42 * near, c["flame"], 0.8 * alive)
        rgb *= s.light
        q = turned(f.cube.xyz, st["turn"], 0.62 * np.sin(np.pi * up) + tremble, 0.0, (0, y, 0))
        thin = 0.085 + 0.045 * st["ring"]
        disc = (np.abs(q[:, 1]) < thin) & (np.square(q[:, 0]) + np.square(q[:, 2]) < (1.62 + 0.40 * np.sin(np.pi * up)) ** 2)
        glow = (0.55 + 0.45 * max(st["ring"], h.level * s.drive)) * st["shown"] * s.hero_light * alive
        rgb[disc] = c["bone"] * glow
        return

    # --- broken: three pieces, each held to a corner, hungry for the others
    bread, body = c["bone"], (c["wine"] if wine else c["bone"] * 0.42)
    if h.note or s.since > 1 and ear.beat and h.since > 4 * s.span:
        st["who"] = (st["who"] + 1) % 3
        st["lunge"][st["who"]] = 1.0
        st["lunge"][(st["who"] + 1) % 3] = max(0.6, st["lunge"][(st["who"] + 1) % 3])
    st["lunge"] *= np.exp(-beats / 0.8)
    st["grind"] += beats * (0.5 + 5.0 * h.level)
    st["gone"] += ((part == 3) - st["gone"]) * (1 - np.exp(-beats / 0.6))
    if part == 3:
        # Nearly whole: it turns in the middle of the cube, but the three breaks never close
        st["turn"] += beats * (0.10 + 0.25 * h.level)
        q = turned(f.cube.xyz, st["turn"], 0.75, 0.35 * np.sin(st["turn"]), (0, 0, 0))
        third = (np.arctan2(q[:, 2], q[:, 0]) / (2 * np.pi) * 3) % 1.0
        gap = 0.10 + 0.16 * st["lunge"][0] + 0.25 * st["crook"]
        ragged = np.abs(third - 0.5) < 0.5 - gap
        deep = np.abs(q[:, 1])
        thick = 0.20 + 0.16 * h.level
        rgb += body * ((deep < thick) & ragged)[:, None] * alive
        rim = (deep < thick) & ragged & ((np.abs(third - 0.5) > 0.40 - gap) | (deep > thick - 0.07))
        rgb[rim] = bread * (0.6 + 0.4 * h.level) * alive
    else:
        shift = (s.ear.beats // 8) if part == 1 else 0
        for k in range(3):
            goal = st["ends"][trio[(k + shift) % 3]]
            if part == 1:  # they go round to each other's corners, one axis at a time along the frame
                off = goal - st["place"][k]
                j = int(np.argmax(np.abs(off)))
                st["place"][k, j] += np.clip(off[j], -1.6 * beats, 1.6 * beats)
            else:
                st["place"][k] += (goal - st["place"][k]) * (1 - np.exp(-beats / 0.25))
            gap = np.abs(p - st["place"][k]).sum(axis=1) / 2 + st["crook"]
            reach = (0.42 if part != 2 else 0.26) + 0.42 * st["lunge"][k] * (0.6 + 0.4 * h.level)
            deep = reach - gap
            here = deep > 0
            teeth = here & (deep < 0.17) & ((deep * 12 + st["at"].lane * 9 + st["grind"] * 0.35) % 1.0 < 0.42)
            rgb[here] = np.maximum(rgb[here], body * (0.75 + 0.25 * st["kick"]) * alive)
            rim = here & (deep < 0.17)
            rgb[rim] = bread * (0.55 + 0.45 * max(h.level, st["lunge"][k])) * alive
            rgb[teeth] = 0.0
        if part == 2:  # crumbs run between them
            st["crumbs"].move(beats * (0.22 + 0.55 * h.level))
            dots = st["crumbs"].light(0.13).max(axis=1) > 0.3
            rgb[dots] = bread * (0.6 + 0.4 * st["kick"]) * alive
    # The last flame, in the corner nobody took
    way, u = st["lone"][empty]
    candle(rgb, way, u, 0.22 + 0.10 * flicker(f.t, 1) + 0.30 * ear.crack, c["flame"], alive)
    # The snap: one white crack across the roof, for less than a beat
    if s.since < 0.7:
        roof = p[:, 1] > 0.9
        line = np.abs(p[:, 0] - 0.55 * p[:, 2] + st["crook"]) < 0.18 + 1.2 * s.since
        rgb[roof] = np.where(line[roof, None], 0.0, bread)
    rgb *= max(s.light, 0.6 if s.since < 3 else 0)
