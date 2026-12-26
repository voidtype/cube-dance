"""A cloudburst on a market awning. A blue striped canvas hangs over the front of the frame and takes on water: every bar it
sags a notch further down the posts, stripe by stripe, while cold rain taps on it. An amber broom handle comes up a front
post. At the drop it pokes, and the lot goes over in one solid silver slab: off the top rail, down both posts, across the
floor in a single beat. The top rail is left dark and dripping, and the drumming starts again. Silver only ever means water
coming down, so there's none before that. Each later drop spills another way: off to the right, off to the left, then both
halves crash together in the middle."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Shower For An Hour - Original Mix", "artist": "TeeBee, Noisia", "bpm": 172.0, "seconds": 425}
SWATCHES = {"steel": "#2a78d8", "silver": "#dceefa", "broom": "#ff8a1c"}


def setup(cube):
    at = Place(cube)
    x, up, z = (v.astype(np.float32) for v in (at.x, at.up, at.z))
    front, back = z > 0.75, z < -0.75
    top, floor, wall = up > 0.87, up < 0.13, np.abs(x) > 0.75
    # How far the water has run to reach each light, 0 to 1, for each way of tipping it out
    ends = np.abs(x)
    down = np.where(top, 0.0, np.where(floor, 0.62 + 0.38 * (1 - ends), 0.04 + 0.58 * (1 - up)))   # over the front edge
    right = np.where(wall & (x > 0), 0.35 + 0.35 * (1 - up), np.where(top, 0.35 * (x + 1) / 2, 0.70 + 0.30 * (1 - x) / 2))
    left = np.where(wall & (x < 0), 0.35 + 0.35 * (1 - up), np.where(top, 0.35 * (1 - x) / 2, 0.70 + 0.30 * (x + 1) / 2))
    middle = np.where(top, 0.35 * (1 - ends), np.where(floor, 0.70 + 0.30 * (1 - ends), 0.35 + 0.35 * (1 - up)))
    dry = [np.zeros(cube.n, bool), wall & (x < 0) & ~top & ~floor, wall & (x > 0) & ~top & ~floor, np.zeros(cube.n, bool)]
    ways = [np.where(d, 9.0, w).astype(np.float32) for w, d in zip((down, right, left, middle), dry)]
    drops = np.unique(np.floor((x + 1) * 5).astype(int) * 2 + front, return_inverse=True)[1].ravel()
    return {"hero": Hero("bass", 50, 260), "score": Score(), "x": x, "up": up, "front": front, "top": top & (front | back),
            "post": wall & (front | back), "floor": floor & front, "face": np.where(front, 1.0, np.where(back, 0.45, 0.0)).astype(np.float32),
            "ways": ways, "stripe": np.floor(up * 11).astype(int) % 2 == 0, "slats": np.floor((x + 1.05) * 3.4).astype(int) % 2 == 0,
            "cell": drops, "cells": int(drops.max()) + 1, "lane": (np.floor((x + 1) * 5) * 0.37 % 1).astype(np.float32),
            "taps": np.zeros(int(drops.max()) + 1, np.float32), "sag": 0.18, "fill": 0.0, "spill": 99.0, "big": False, "way": 0,
            "count": 0, "poke": 1, "broom": 0.0, "wait": 0.0, "rain": 0.0, "kick": 0, "sheet": 9.0, "splash": 9.0, "roll": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st.update(fill=0.0, spill=99.0, broom=0.0, sheet=9.0, splash=9.0)
    alive = min(1.0, 3 * f.energy)
    busy = s.drive * alive
    x, up, face, front, post, top = st["x"], st["up"], st["face"], st["front"], st["post"], st["top"]
    # A drop is due: the canvas is full and nobody lets go of it. Water only runs once a drop has let it out
    waiting = s.togo < 16 and s.since > 16
    pouring = s.drops > 0 and s.drive > 0.5 and not waiting and (s.since < 16 or ear.rumble > 0.2)

    # --- how much water is up there, a notch a bar
    if ear.beat:
        st["count"] += 1
        if st["count"] % 4 == 0:
            st["fill"] += 0.25 if pouring else 0.125
    if s.drop:
        st.update(count=0, fill=0.0, spill=0.0, big=True, way=(s.drops - 1) % 4)
    elif pouring and ear.beat and st["count"] % 16 == 0:
        st.update(fill=0.0, spill=0.0, big=False, way=(st["way"] + 1) % 4)
        st["poke"] ^= 1
    st["fill"] = min(1.0, st["fill"])
    st["spill"] += beats
    spill, big = st["spill"], st["big"]
    goal = 0.17 + 0.55 * st["fill"]
    st["sag"] += (goal - st["sag"]) * (1 - np.exp(-beats / 0.25))
    long = 12.0 if big else 4.0
    empty = float(np.clip(1 - (spill - long) / 2, 0, 1)) if spill > 0.2 else 1.0 if spill < 0.2 and s.drops else 0.0  # no canvas till it's been hung again
    tight = 0.3 + 0.7 * min(1.0, s.togo / 6) if waiting else 1.0

    # --- the canvas: stripes of blue, more of them each bar, the lowest one brightest
    bulge = 0.05 * np.cos(1.6 * x) * h.level
    under = up - (1 - st["sag"]) + bulge * top + 0.05 * ear.thump * busy
    cloth = (under > 0) & np.where(top, st["slats"], post & st["stripe"])
    hem = np.clip(1 - np.abs(under - 0.05) / 0.05, 0, 1) * post
    steel = (cloth * (0.42 + 0.30 * busy + 0.25 * h.level) + hem * 0.6) * face * ((1 - empty) * alive * tight)
    silver = np.zeros_like(steel)

    # --- each growl rolls a swell of water along the front of the roof, blue inside the cloth
    st["roll"] += beats * (0.18 + 0.4 * h.level)
    swell = np.abs(x - 1.1 * np.sin(st["roll"] * 2.2)) < 0.16 + 0.22 * h.level
    steel += (swell & top & front) * (0.55 * h.level * alive * (1 - empty) * tight)

    # --- rain: single cold taps, then the roof dripping once it has let go
    st["taps"] *= np.exp(-beats / 0.35)
    st["wait"] -= beats
    if alive > 0.1 and (ear.snap or st["wait"] < 0):
        st["taps"][f.cube.rng.integers(0, st["cells"], 2)] = 1.0
        st["wait"] = 0.5
    steel += (st["taps"][st["cell"]] * (top & (under > 0))) * (0.8 * alive * tight * (1 - 0.7 * empty)) * face
    st["rain"] += beats * (0.5 if busy > 0.4 else 0.2)
    drip = (up + st["rain"] + st["lane"]) % 0.5
    steel += ((drip < 0.07) & post & (under < 0)) * face * ((0.45 + 0.45 * empty) * alive * tight)

    # --- the drums, while the water's out: a sheet of blue shaken loose on the kick, a splash off the floor on the snare
    if ear.kick and busy > 0.4 and not waiting and st["sheet"] > 0.6:
        st["sheet"], st["kick"] = 0.0, st["kick"] ^ 1
    if ear.snap and busy > 0.4 and not waiting and st["splash"] > 0.6:
        st["splash"] = 0.0
    st["sheet"] += beats
    st["splash"] += beats
    loose = 1.0 if s.drops else 0.6
    if st["sheet"] < 1:
        y = 0.95 - 1.05 * st["sheet"] ** 1.4
        steel += (post & front & (np.abs(up - y) < 0.12) & ((x > 0) == st["kick"])) * (0.95 * loose * busy)
    if st["splash"] < 1.2:
        wide = 1.1 * (1 - np.exp(-st["splash"] / 0.15))
        jump = 0.34 * np.sin(np.pi * min(1.0, st["splash"] / 1.1))
        wet = st["floor"] & (np.abs(x) < wide) | post & front & (up < jump)
        steel += wet * (0.9 * loose * busy * np.exp(-st["splash"] / 0.5))

    # --- the lot goes over: one solid slab, a beat from the top rail to the far end of the floor
    if spill < long + 1:
        run = st["ways"][st["way"]]
        head = 1.05 * min(1.3, spill / (1.0 if big else 1.6)) + 0.05
        length = 0.62 if big else 0.36
        slab = np.clip((head - run) * 25, 0, 1) * np.clip((run - head + length) * 25, 0, 1) if head < 1.3 else np.zeros_like(run)
        # It bursts on the ground and stands there, sloshing, going down slowly
        deep = (0.46 if big else 0.18) * np.exp(-max(0.0, spill - 1) / (6.0 if big else 1.5)) * (spill > 0.8)
        slosh = deep * (1 + 0.45 * np.sin(2.4 * x + spill * 1.57) + 0.35 * ear.thump)
        pool = (up < slosh) & (run < 5) if not big else up < slosh
        silver = np.maximum(slab * (1.0 if big else 0.8), pool * ((0.75 if big else 0.4) * min(1.0, 5 * deep))) * face * alive
        steel *= 1 - 0.9 * np.minimum(1, silver * 1.5)
        steel += pool * face * 0.45 * alive
    rgb += (np.stack((silver, steel), 1) @ np.stack((c["silver"], c["steel"])) * s.light).astype(np.float32)

    # --- the broom handle, the only warm thing here: slowly up a front post before a drop, or for two beats before a tip
    near = pouring and st["count"] % 16 >= 14
    to = float(np.clip(1.1 - s.togo / 12, 0, 1)) if waiting else 1.0 if near else 0.0
    st["broom"] += (to - st["broom"]) * (1 - np.exp(-beats / (0.4 if to > st["broom"] else 0.06)))
    if s.drop:
        st["broom"] = 0.0
    if st["broom"] > 0.02:
        pole = (post & front & ((x > 0) == st["poke"]) & (up < 0.86 * st["broom"])).astype(np.float32)
        rgb *= (1 - 0.95 * pole)[:, None]
        rgb += c["broom"] * (pole * (0.85 * alive * max(s.hero_light, 0.25)))[:, None]
