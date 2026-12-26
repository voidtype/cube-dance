"""A probe has crashed and is feeling for the sun. Everything is out but one ruby status light in
a front corner, and the dead frame rolls in the dark while a hard warm edge passes and comes round
again. Each stab wakes a system: one edge fills with teal cells, the front ones first. At the drop
it catches the sun square on: two wide panels bang open from the middle of the front and fold back
along the sides, cell by cell, and all twelve edges answer. A breakdown shuts it down again.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Reboot", "artist": "Culprate;Addergebroed", "bpm": 125.0, "seconds": 290}
SWATCHES = {"ruby": "#ff0a26", "sun": "#ffb45a", "teal": "#00a6a0", "ice": "#c4fff4", "panel": "#0a3cff"}
KNOBS = {"roll": Knob(1.0, 0.2, 2), "cells": Knob(1.0, 0.4, 1.5)}
WAKE = [1, 2, 10, 0, 11, 3, 7, 9, 6, 4, 8, 5]  # bottom front, the front posts, then backwards
CELLS = 9


def setup(cube):
    g = Place(cube)
    where = np.stack((g.x, g.y, g.z), 1)
    along = where[np.arange(cube.n), np.abs(where).argmin(axis=1)] * 0.5 + 0.5
    cell = np.clip((along * CELLS).astype(int), 0, CELLS - 1)
    gap = (along * CELLS) % 1
    order = np.empty(12, int)
    order[WAKE] = np.arange(12)
    fold = np.where(g.z > 0.72, np.abs(g.x), 1 + (0.72 - g.z) / 1.6)  # out from the middle, then back along the sides
    return {"hero": Hero("stab", 280, 1500), "score": Score(), "at": g, "along": along, "cell": cell,
            "solid": (gap > 0.11) & (gap < 0.89), "order": order[g.edge], "block": g.edge * CELLS + cell,
            "fold": fold, "cut": np.floor(fold * 5) / 5, "awake": 0.0, "fresh": np.zeros(12), "next": 0, "roll": 0.0,
            "open": 0.0, "bang": 0.0, "dice": np.zeros(12 * CELLS), "old": np.zeros(12 * CELLS), "beat": 0, "clock": 0.0}


def paint(rgb, colour, much):
    """Cover what's there instead of adding to it, so colours stay clean."""
    much = np.clip(much, 0, 1)[:, None]
    rgb *= 1 - much
    rgb += colour * much


def render(f, rgb):
    st, c, g, h = f.state, f.colour, f.state["at"], f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["fresh"][:] = 0
        st["old"][:] = 0
        st.update(awake=0.0, open=0.0, bang=0.0)
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    storm, soon = float(np.clip((s.storm * s.drive - 0.4) / 0.4, 0, 1)), float(np.clip(1 - s.togo / 8, 0, 1))
    scene = s.scene % 4 if s.drops else 0
    if s.drops >= 2:
        scene = (scene + 1) % 4
    st["clock"] += beats
    solid = st["solid"]

    # --- the sun: half the sky, with one hard edge, going round as the frame rolls ---
    st["roll"] += beats * f.knob["roll"] * TAU / 16 * (1 + 1.0 * storm)
    a = st["roll"]
    face = g.x * np.cos(a) + 0.8 * g.y * np.sin(a) + 0.35 * g.z * np.sin(0.5 * a)
    edge = 0.25 * np.sin(0.37 * a)
    sunny = (face > edge) & (face < edge + 0.34 + 0.16 * storm + 0.12 * ear.rumble)
    rim = np.clip(2 - np.abs(face - edge) / 0.045, 0, 1)
    dim = (0.45 + 0.55 * (g.z > -0.2)) * alive * (1 - 0.85 * soon)
    rgb += c["sun"] * ((0.30 * sunny + 0.7 * rim) * dim * (1 - storm * (scene != 1)) * (1 + 0.9 * storm))[:, None]

    # --- systems wake, an edge at a time ---
    if s.calm > 10 and s.calm - beats <= 10:
        st["awake"], st["next"] = 0.0, 0  # shut down
    st["awake"] = min(12.0, st["awake"] + beats * (0.07 + 0.08 * s.drive)) if storm < 0.5 else 12.0
    running = max(2, int(st["awake"]))
    if h.note:
        st["fresh"][st["next"] % running] = 1.0
        st["next"] += 1
    st["fresh"] *= np.exp(-beats / 0.9)
    on = st["order"] < st["awake"]
    fresh = st["fresh"][st["order"]]
    filled = st["cell"] < 1 + ((st["clock"] * 2 + 3 * st["order"]).astype(int) % 6)  # each has its own progress bar
    rgb += c["teal"] * (on * solid * filled * (0.30 + 0.35 * ear.thump * s.drive) * (1 - storm) * alive * (1 - 0.8 * soon))[:, None]

    # --- the panels ---
    if s.drop:
        st["open"], st["bang"] = 0.0, 1.0
    st["bang"] *= np.exp(-beats / 1.2)
    if ear.beat:
        st["beat"] += 1
    goal = [1.5, 0.8, 1.0, 1.7][scene] * storm
    st["open"] += (goal - st["open"]) * (1 - np.exp(-beats / 0.3))
    if storm > 0.02:
        wide = st["open"] * (0.72 + 0.28 * ear.thump if s.since > 4 else 1.0)
        if scene == 3:  # the two take turns
            left = g.x < 0
            wide = np.where(left == bool(st["beat"] % 2), wide, 0.25)
        cells = (st["cut"] < wide) & solid
        tip = cells & (st["cut"] > wide - 0.25) & (st["cut"] > 0.1)
        bright = np.where(st["cut"] < 1, 1.0, 0.62)
        row = ((st["cut"] * 5 + st["beat"]).astype(int) % 2) == 0
        tone = np.where(row[:, None], c["panel"], c["sun"])
        power = cells * bright * (0.65 + 0.15 * ear.thump + 0.4 * st["bang"]) * storm * (1 - 0.8 * soon)
        rgb += tone * (power * f.knob["cells"])[:, None]
        paint(rgb, c["ice"], tip * (0.15 + 0.5 * ear.thump) * storm)
        # the snare: all twelve edges answer from their middles
        answer = np.abs(st["along"] - 0.5) < 0.08 + 0.22 * ear.crack
        answer = answer & ((g.x < 0) == bool(st["beat"] // 2 % 2))  # one side, then the other
        paint(rgb, c["ice"], answer * solid * ear.crack * 0.9 * storm * (0.5 + 0.5 * (g.z > 0)))

    # --- the bass writes memory: blocks jump about ---
    if ear.kick:
        st["dice"] = f.cube.rng.random(12 * CELLS)
        st["old"] = np.maximum(st["old"], st["dice"] < (0.10 + 0.16 * (scene == 2)) * s.drive)
    st["old"] *= np.exp(-beats / (0.45 + 0.6 * (scene == 2)))
    paint(rgb, c["teal"], st["old"][st["block"]] * solid * 0.95 * s.drive * (on | (storm > 0.3)) * (g.z > 0.5))
    rgb *= (1 - 0.35 * h.shine * (1 - 0.5 * storm)) * s.light

    # --- each stab lights its own edge from one end to the other ---
    run = np.clip((1.15 - fresh) * 3.2, 0, 1)
    bar = solid * (st["along"] < run) * np.clip(fresh * 1.6 - 0.12, 0, 1)
    paint(rgb, c["ice"] * 0.22 + c["teal"], bar * alive * s.hero_light * (1 - 0.3 * storm))

    # --- the one light that never goes out ---
    blink = 0.45 + 0.55 * (0.5 + 0.5 * np.cos(TAU * st["clock"] / 4)) ** 2
    paint(rgb, c["ruby"], (g.gaps[:, 7] < 0.20) * blink * (1 - 0.5 * storm) * max(alive, 0.6))
