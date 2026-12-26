"""Flour, sieve, tin, oven. A round mesh under the roof is knocked from side to side by the kick, and every knock
shakes a clump of flour down the front posts onto a heap that grows along the floor. Claps drop an egg yolk into one
front corner, where it spreads flat and gets folded in. The voice pipes fat pink dollops along the top front edge.

In the breakdown the sieve only sways and the flour drifts down like snow, while the oven warms under it. The drop is
the oven: an orange element glows round the floor and a golden sponge swells up between the posts a kick at a time,
domes over the top edge and cracks on the claps. Then the layers are stacked, one dropping in on each beat, and then
icing runs down the posts under a rain of sprinkles. The second drop starts with the layers, so it's a taller cake.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Make A Cake", "artist": "Claude VonStroke", "bpm": 124.0, "seconds": 383}
SWATCHES = {"flour": "#e6ecff", "tin": "#7f9bd0", "yolk": "#ffc400", "sponge": "#e07a12", "crust": "#ffd98a",
            "oven": "#ff2c00", "icing": "#ff3c92", "mint": "#1fe0a0"}
LAYERS = ("flour", "tin", "yolk", "sponge", "crust", "oven", "icing", "mint")
SLOTS = 7  # dollops along the top


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    return {"hero": Hero("voice", 250, 1500), "score": Score(), "x": x, "y": y, "z": z, "grain": at.grain,
            "lane": at.lane.astype(np.float32), "near": np.where(z > 0.7, 1.0, np.where(z > -0.7, 0.34, 0.0)).astype(np.float32),
            "layers": np.zeros((cube.n, len(LAYERS)), np.float32), "roof": y > 0.74, "floor": y < -0.86, "warm": np.where(z > 0.7, 1.0, np.where(z > -0.7, 0.55, 0.0)).astype(np.float32),
            "mesh": ((x + 0.6 * z) * 5.5), "dome": 0.42 * (1 - x * x),
            "slot": np.where((y > 0.74) & (z > 0.7), np.clip((x + 1) / 2 * SLOTS, 0, SLOTS - 1).astype(int), SLOTS),
            "sieve": -0.55, "side": -1, "sway": 0.0, "clumps": [], "heap": 0.12, "eggs": [], "eggside": 1,
            "dollops": np.zeros(SLOTS + 1, np.float32), "place": 0, "cracks": [], "clock": 0.0, "rise": 0.0,
            "snow": 0.0, "sugar": np.zeros(cube.n, np.float32), "sweet": 0, "chunk": (at.run * 7 + ((x + y + z) * 6).astype(int)) % 23}


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    h, x, y, near = st["hero"], st["x"], st["y"], st["near"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st["clumps"].clear(), st["eggs"].clear(), st["cracks"].clear()
        st["dollops"][:] = 0
        st["sugar"][:] = 0
        st["heap"], st["rise"] = 0.12, 0.0
    alive = min(1.0, 3 * f.energy)
    if s.drop:
        st["clock"], st["rise"] = 0.0, 0.0
        st["cracks"].clear(), st["eggs"].clear(), st["clumps"].clear()
    if beats > 0:
        st["clock"] += beats + 0.08 * ((a.beat - st["clock"] + 0.5) % 1.0 - 0.5)
    clock, beat = st["clock"], st["clock"] % 1.0
    baking = s.storm > 0.7 and s.drops > 0
    busy = s.drive
    scene = (s.scene + (s.drops % 2 == 0)) % 3 if baking else -1
    hit = ear.thump * busy
    out = st["layers"]
    out[:] = 0
    flour, tin, yolk, sponge, crust, oven, icing, mint = out.T

    if not baking:
        # --- the sieve: a mesh disc knocked against the frame ---
        if ear.beat and busy > 0.5:
            st["side"] = -st["side"]
            st["clumps"] = st["clumps"][-3:] + [[0.0, st["side"]]]
            st["heap"] = st["heap"] + 0.016
            if st["heap"] > 0.85:
                st["heap"] = 0.15
        st["sway"] += beats / 8
        goal = 0.55 * st["side"] if busy > 0.5 else 0.6 * np.sin(2 * np.pi * st["sway"])
        st["sieve"] += (goal - st["sieve"]) * (1 - np.exp(-beats / 0.07))
        disc = st["roof"] * (np.square(x - st["sieve"]) + np.square(st["z"] - 0.45) < 0.80)
        holes = (st["mesh"] - 5.5 * st["sieve"]) % 1.0 < 0.62
        tin += disc * holes * (near + 0.25) * (0.60 + 0.55 * hit)
        flour += disc * ~holes * near * hit * 0.9

        # --- flour: a clump falls for each knock, and drifts like snow in the breakdown ---
        for clump in st["clumps"]:
            clump[0] += beats
            lead = 0.8 - 1.15 * clump[0]
            tail = 0.22 + 0.30 * clump[0]
            under = np.where(x * clump[1] > 0, 1.0, 0.35)
            flour += (y > lead) * (y < lead + tail) * (y < 0.76) * (st["grain"] > 0.40) * under * near * 1.1
        st["clumps"] = [k for k in st["clumps"] if k[0] < 1.9]
        st["snow"] += beats * 0.11
        if busy < 0.6:
            fleck = (0.8 * y + 0.25 * x + st["snow"] + st["lane"]) % 0.5 < 0.05 + 0.05 * h.level
            flour += fleck * near * (y < 0.76) * (1 - busy) * 0.9
            st["heap"] = max(0.12, st["heap"] - 0.004 * beats)
        ground = -1.0 + st["heap"] * (1.0 + 0.30 * ear.rumble) + 0.10 * np.sin(5 * x + 3 * st["z"])
        pile = y < ground
        flour += pile * (st["grain"] > 0.5) * near * (0.34 + 0.25 * hit)
        flour += (np.abs(y - ground) < 0.05) * near * (0.55 + 0.35 * hit)

        # --- eggs ---
        if ear.snap and busy > 0.5 and (not st["eggs"] or st["eggs"][-1][0] > 0.8):
            st["eggside"] = -st["eggside"]
            st["eggs"] = st["eggs"][-1:] + [[0.0, 0.92 * st["eggside"]]]
        for egg in st["eggs"]:
            egg[0] += beats
            wide, tall = 0.55 + 0.75 * min(1.0, egg[0]), 0.95 * np.exp(-egg[0] / 0.7) + 0.10
            shape = np.square((x - egg[1]) / wide) + np.square((y + 1) / tall) + np.square((st["z"] - 1) / 0.9) < 1
            out[shape] = 0
            yolk += shape * (1.15 * np.clip(2.4 - egg[0], 0, 1))
        st["eggs"] = [e for e in st["eggs"] if e[0] < 2.4]
        # the oven warms up on the way to a drop
        warm = max(ear.lift, np.clip(1 - s.togo / 32, 0, 1)) * (1 - 0.6 * busy)
        if warm > 0.02:
            oven += st["floor"] * near * warm * (0.7 + 0.3 * np.sin(2 * np.pi * clock))
    else:
        near = st["warm"]  # the oven lights the sides of the tin as well
        oven += st["floor"] * near * (1.0 + 0.4 * hit)
        if scene == 0:  # the sponge swells with each kick, and sinks after sixteen beats to rise again
            turn = clock % 16
            goal = min(1.0, (np.floor(turn) + 2) / 7) if turn < 14.5 else 0.12
            st["rise"] += (goal - st["rise"]) * (1 - np.exp(-beats / (0.10 if turn < 14.5 else 0.35)))
            top = -1.05 + 1.85 * st["rise"] + st["dome"] * st["rise"] + 0.05 * hit
            under = top - y
            crumb = (under > 0) * ((under * 3.2 + 0.6 * st["lane"]) % 1.0 < 0.66)
            sponge += crumb * near * (0.85 + 0.50 * hit)
            crust += ((under > -0.02) & (under < 0.24)) * near * 1.3
        elif scene == 1:  # layers: one drops from the roof and lands on each beat, eight to a cake
            done = clock % 16
            full = min(8, 3 + int(done))
            slide = 0.0 if done < 8 else np.floor(done) - 8
            shelf = np.clip(((y + 1.0) * 4).astype(int), 0, 7)
            part = ((y + 1.0) * 4) % 1.0
            solid = (shelf < full) & (part < 0.70)
            bright = near * (0.80 + 0.55 * hit)
            kind = (shelf + int(slide)) % 4
            # once it's stacked, each beat shoves every other layer sideways
            if done >= 8:
                push = 0.75 * (1 if int(slide) % 2 else -1) * np.where(shelf % 2, 1, -1)
                solid &= np.abs(x - push) < 1.25
            for layer, which in ((sponge, 0), (icing, 1), (crust, 2), (yolk, 3)):
                layer += solid * (kind == which) * bright
            if full < 8:
                fall = 1.0 - (2.0 - full / 4) * min(1.0, beat * 1.6) ** 2
                crust += (np.abs(y - fall) < 0.12) * near * 1.2
        else:  # icing runs down the posts, sprinkles rain
            turn = clock % 16
            length = (0.25 + 1.9 * st["lane"]) * np.minimum(1.0, (np.floor(turn) + min(1.0, beat * 4)) / 12)
            run = y > 1.0 - length
            icing += run * ((1.0 - y - length) > -0.30) * near * (0.75 + 0.45 * hit)
            icing += (y > 0.80) * near * (0.35 + 0.5 * hit)
            if ear.snap or ear.beat:
                st["sweet"] += 5
                st["sugar"][(st["chunk"] - st["sweet"]) % 23 < 4] = 1.0
            pop = st["sugar"] * ~run * near
            yolk += pop * (st["chunk"] % 3 == 0) * 1.1
            mint += pop * (st["chunk"] % 3 == 1) * 1.1
            flour += pop * (st["chunk"] % 3 == 2) * 0.9
        st["sugar"] *= np.exp(-beats / 0.8)
        # --- the clap cracks it open ---
        if ear.snap and (not st["cracks"] or st["cracks"][-1][0] > 0.7):
            r = f.cube.rng
            lean = r.uniform(-0.9, 0.9)
            st["cracks"] = st["cracks"][-1:] + [[0.0, np.cos(lean), np.sin(lean), r.uniform(-0.45, 0.45)]]
        for crack in st["cracks"]:
            crack[0] += beats
            gap = np.abs(crack[1] * y + crack[2] * x - crack[3] + 0.05 * np.sign(np.sin(16 * x + 16 * y)))
            split = (gap < 0.13 * min(1.0, 0.4 + 2 * crack[0])) * (near > 0.9)
            glow = np.clip(1.5 - crack[0], 0, 1)
            out[split] *= 1 - glow
            oven += (split & (gap < 0.09)) * glow * 1.3
        st["cracks"] = [k for k in st["cracks"] if k[0] < 1.5]
    if s.since < 1.5:  # the oven door opens
        door = np.abs(np.abs(x) - 1.05 * min(1.0, s.since / 0.7)) < 0.30
        crust += door * (near > 0.9) * (1.7 - s.since)
    out *= s.light

    # --- the voice pipes dollops along the top ---
    st["dollops"] *= np.exp(-beats / (1.3 if busy > 0.5 else 2.6))
    if h.note and alive > 0.2:
        st["place"] = (st["place"] + 2) % SLOTS
        st["dollops"][st["place"]] = 1.0
    blob = st["dollops"][st["slot"]]
    on = blob > 0.12
    out[on] *= 0.15
    icing += on * blob * 1.2 * s.hero_light
    rgb += (out @ np.array([c[k] for k in LAYERS], np.float32)) * np.float32(alive)
