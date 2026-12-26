"""Someone alone with the whole box. Twelve chocolates sit one to an edge in dark paper cups, the
four best ones at the front. Every glitch is a greedy white bite: teeth snap shut on half of one,
a gap is left with the filling showing, two white eyes screw up in the top corners, and then it's
put back whole. Plum and caramel ooze, pistachio crunches into square crumbs, cocoa is only a nut.
The box opens one chocolate at a time. For one beat only the eyes are left, then the drop tips the
tray: all twelve are bitten at once and mash into a marbled swirl round the front. After that each eight bars brings a new kind of greed:
a conveyor of chocolates, long foil wrappers spinning on every edge and flashing gold on the kick, a slow pour down the posts, crumbs.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Pleasure Seeker", "artist": "Mr. Bill", "bpm": 136, "seconds": 164}
SWATCHES = {"plum": "#9a10e0", "caramel": "#ff8a08", "pistachio": "#7cff30", "cocoa": "#c23206",
            "teeth": "#ffffff", "paper": "#ffcf8a", "gold": "#ffc21a"}
FILLINGS = ("caramel", "plum", "pistachio", "cocoa")
OOZE, CRUNCH, NUT = 0, 1, 2
KIND = np.array([OOZE, OOZE, CRUNCH, NUT] * 3)


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    at = Place(cube)
    axis = np.abs(p).argmin(axis=1)
    x, y, z = p.T
    front = (z > 0.8) & (axis != 2)
    # Round the front, clockwise from the top left: 0-1 the beam, 1-2 the right post, and so on
    lap = np.select([(axis == 0) & (y > 0), (axis == 1) & (x > 0), axis == 0],
                    [(x + 1.3) / 2.6, 1 + (1.3 - y) / 2.6, 2 + (1.3 - x) / 2.6], 3 + (y + 1.3) / 2.6)
    lap = np.clip(lap, 0, 3.9999)
    rest = [e for e in np.unique(at.edge) if e not in np.unique(at.edge[front])]
    who = np.zeros(12, int)
    who[rest] = np.arange(4, 4 + len(rest))
    f = np.flatnonzero(front)
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "at": at, "front": front, "f": f,
            "lap": lap[f].astype(np.float32), "who": who[at.edge], "along": p[np.arange(cube.n), axis].copy(),
            "half": np.where(front, 0.62, 0.27).astype(np.float32), "deep": np.where(front, 1.0, 0.55).astype(np.float32),
            "lane": at.lane.astype(np.float32), "y": y, "x": x, "top": axis == 0, "post": axis == 1, "up": y > 0,
            "eyes": np.flatnonzero(at.corner & (z > 0.8) & (y > 0)), "rng": cube.rng,
            "age": np.full(12, 99.0), "side": np.ones(12), "last": 0, "bites": 0, "clock": 0.0, "turn": 0.0,
            "spin": np.arange(12) * 0.7, "shift": 0.0, "shift_to": 0.0, "cells": np.full(64, -1), "face": 0.0, "hold": 0.0}


def block(d, half, soft=0.03):
    return np.clip((half - np.abs(d)) / soft + 0.5, 0, 1)


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    alive = max(0.25, min(1.0, 3 * f.energy))
    fill = np.array([c[n] for n in FILLINGS], np.float32)
    fr, lap, rng, age = m["f"], m["lap"], m["rng"], m["age"]
    m["clock"] += step
    clock = m["clock"]
    if f.discontinuity:
        age[:] = 99
        m["cells"][:] = -1
    storm = s.storm > 0.4 and s.drops > 0
    act = s.scene % 5 if storm else 1 if s.drops == 0 else 2
    way = -1 if s.scene // 5 % 2 else 1
    # --- a bite
    age += step
    m["face"] *= np.exp(-step / 0.5)
    if h.note:
        shown = 12 if s.drops else min(12, 1 + m["bites"] // 4)
        pick = int(rng.integers(0, 4)) if rng.random() < 0.75 else int(rng.integers(0, 12))
        pick %= shown
        if pick == m["last"] and shown > 1:
            pick = (pick + 1) % min(shown, 4)
        m["last"], age[pick], m["side"][pick] = pick, 0.0, rng.choice((-1, 1))
        m["bites"] += 1
        m["face"] = 1.0
    if s.drop:
        age[:] = 0.0
        m["face"] = 1.0

    who, t = m["who"], m["along"]
    if fr.size:
        who, t = who.copy(), t.copy()
        moved = lap
        if act == 1 and storm:  # the conveyor goes a third of an edge on every beat
            if ear.beat:
                m["shift_to"] += way / 3
            m["shift"] += (m["shift_to"] - m["shift"]) * (1 - np.exp(-step / 0.13))
            moved = lap - m["shift"]
        who[fr] = np.floor(moved).astype(int) % 4
        t[fr] = (moved % 1.0 - 0.5) * 2.6
    paint = fill[who % 4]
    old = age[who]
    out = t * m["side"][who]  # metres towards the bitten end

    if act == 0:
        # --- the mash: four fillings marbled round the front, dark chocolate between them
        fast = 1 + 2.5 * np.exp(-s.since / 3) if s.since < 32 else 1
        m["turn"] += way * step * 0.22 * fast * (0.6 + 0.8 * ear.thump)
        fold = 1.6 * lap + 0.45 * np.sin(np.pi * lap + 0.6 * clock) + 0.55 * m["lane"][fr] + m["turn"]
        band = np.floor(fold).astype(int) % 4
        rgb[fr] += (block(fold % 1.0 - 0.5, 0.36, 0.05) * (0.75 + 0.25 * ear.thump))[:, None] * fill[band]
        dome = block(t, m["half"]) * ~m["front"] * (old > 1.5) * 0.5
    elif act == 2:
        # --- the foil they came in: a long wrapper spinning on every edge, all gold on the kick
        m["spin"] += step * (0.35 + 0.25 * s.drive) * (1 + 0.06 * np.arange(12))
        face = np.cos(m["spin"][who])
        rim = np.where(m["front"], 1.05, 0.62) * (0.38 + 0.62 * np.abs(face))
        shell = block(t, rim)
        glint = block(t - 0.8 * rim * np.sin(m["spin"][who]), 0.16)  # the light runs along it as it turns
        flash = np.maximum(0.85 * ear.thump, np.clip(1.2 - old, 0, 1))[:, None]
        foil = (paint * (1 - flash) + c["gold"] * flash) * (0.70 + 0.30 * ear.thump)
        rgb += (shell * (1 - 0.8 * glint) * m["deep"] * alive)[:, None] * foil
        rgb += (shell * glint * m["deep"] * alive)[:, None] * c["paper"]
        dome = 0.0 * t
    elif act == 3:
        # --- the pour: it runs down the posts and fills the tray
        flow = (0.09 * clock + m["lane"]) % 1.0
        colour = fill[s.scene // 5 % 2]
        head = 1.3 - 2.7 * flow
        run = m["post"] * (m["y"] > head) * (0.32 + 0.68 * (m["y"] < head + 0.2)) * np.clip((1 - flow) * 8, 0, 1)
        sag = 0.75 + 0.25 * np.sin(5 * m["x"] + 0.5 * clock) > 0.72 - 0.2 * ear.thump
        filled = 0.2 + 1.2 * min(1.0, (ear.beats % 32) / 28)
        pool = m["top"] * np.where(m["up"], sag * 0.6, (np.abs(m["x"]) < filled) * (0.55 + 0.3 * ear.thump))
        rgb += (np.maximum(run, pool) * np.where(m["front"], 1.0, 0.1))[:, None] * colour
        dome = 0.0 * t
    elif act == 4:
        # --- nothing but crumbs, square ones, thrown up again on every beat
        if ear.beat or h.note:
            old_ones = rng.integers(0, 64, 30)
            m["cells"][old_ones] = -1
            new = rng.integers(0, 64, 11)
            m["cells"][new] = rng.integers(0, 4, len(new))
        got = m["cells"][np.minimum(63, (lap * 16).astype(int))]
        rgb[fr] += ((got >= 0) * (0.55 + 0.45 * ear.thump))[:, None] * fill[got]
        dome = block(t, m["half"]) * ~m["front"] * (old > 1.5) * 0.5
    else:
        # --- the box of chocolates
        shown = 12 if s.drops else min(12, 1 + m["bites"] // 4)
        half = m["half"] * (1 + 0.10 * ear.thump * s.drive)
        shine = 0.5 + 0.5 * block(t + 0.18, 0.13, 0.12)  # the gloss on top
        dome = block(t, half) * shine * (who < shown)
        cup = np.clip(1 - np.abs(np.abs(t) - half - 0.13) / 0.09, 0, 1) * ((np.abs(t) * 11) % 1 < 0.5)
        rgb += (cup * 0.22 * m["deep"] * (who < shown))[:, None] * c["paper"]

    tipped = s.since < 8 and s.drops > 0  # all bitten at once: the mash shows straight away
    # --- what the bite does: teeth, then a gap with the filling showing, then it's put back
    gap = (out > -0.08) * (old < 1.7)
    size = m["half"]
    if act == 2:
        rgb += (dome * m["deep"] * alive)[:, None] * paint
    elif tipped:
        rgb += (block(t, size) * ~m["front"] * 0.8 * (0.6 + 0.4 * ear.thump) * alive)[:, None] * paint
    elif act != 3:
        dome = dome * (1 - gap)
        rgb += (dome * m["deep"] * alive)[:, None] * paint
    if (age < 1.7).any() and tipped:
        teeth = gap * (out < size + 0.12) * np.clip((0.7 - old) / 0.2, 0, 1)
        rgb *= (1 - teeth)[:, None]
    elif (age < 1.7).any():
        kind = KIND[who]
        fresh = gap * (out < size + 0.12)
        if act in (0, 4):
            rgb *= (1 - fresh * m["front"])[:, None]
        ooze = (kind == OOZE) * (out < -0.02 + 0.5 * old)
        crunch = (kind == CRUNCH) * ((out - 0.35 * old) % 0.2 < 0.07) * (old < 1.3)
        nut = (kind == NUT) * (np.abs(out - 0.16) < 0.09)
        show = fresh * (act != 2) * np.clip(ooze + crunch + nut, 0, 1) * (old > 0.3)
        rgb += (show * m["deep"])[:, None] * np.where((kind == NUT)[:, None], c["paper"], paint)
        teeth = fresh * np.clip((0.55 - old) / 0.2, 0, 1) * (act != 2)
        if act == 3:
            rgb *= (1 - teeth)[:, None]
    # The last beat before the drop, and until the bass is really there: nothing but the two eyes
    m["hold"] = 0.0 if s.drop or s.since < 2 else 2.0 if s.togo < 1.3 else m["hold"] - step
    alone = m["hold"] > 0
    rgb *= 0.0 if alone else s.light
    if not alone and (age < 0.6).any():
        rgb += (teeth * m["deep"] * s.hero_light)[:, None] * c["teeth"]
    # The eyes: open wide on the bite, then screwed up into slits
    e = m["eyes"]
    if alone:
        m["face"] = max(m["face"], 0.7)
    slit = np.abs(m["y"][e] - 1.2) < 0.03 + 0.25 * m["face"]
    rgb[e] = (slit * (0.25 + 0.75 * m["face"]) * alive * (1.0 if alone else s.hero_light))[:, None] * c["teeth"]
    np.clip(rgb, 0, 1, out=rgb)
