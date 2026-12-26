"""A siege crossbow wound back by hand. A thick walnut bow spans the top of the front face with its limbs bending down
the two front posts. Each note is one click of the ratchet: a pale cord is dragged a notch further down, leaving a tooth
lit on each post, while the wood creaks and flushes from brown to sore orange. Then the last click, and a held bar where
only the cord is lit, quivering.

The drop lets go. The cord cracks back flat, a white bolt runs through the cube from the back and out of the front wall,
and the bow shudders itself still. After that the beat works the weapon: kicks wind it, every snare looses it. The bow
swings round to a front post and shoots sideways, two bows pull through each other, or the bare strings are plucked. The
second drop opens with the two bows."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Tension", "artist": "Ownglow", "bpm": 174.0, "seconds": 297}
SWATCHES = {"walnut": "#7d2e06", "sore": "#ff4e0a", "cord": "#ffe9bd", "bolt": "#ffffff"}
TEETH = 16  # clicks to a full draw
FIRST, SECOND = (0, 1, 2, 3), (2, 1, 3, 0)


def setup(cube):
    x, y, z = (cube.xyz / np.abs(cube.xyz).max(axis=0)).T.astype(np.float32)
    idx = np.flatnonzero(np.abs(z) > 0.74)  # the front frame, and its echo at the back
    fx, fy = x[idx], y[idx]
    side = np.flatnonzero((np.abs(x) > 0.7) & (np.abs(y) > 0.7))  # the four rails a bolt can run along
    return {"hero": Hero("lead", 300, 1300), "bass": Hero("bass", 45, 260), "score": Score(),
            "idx": idx, "front": z[idx] > 0,
            # For a bow on each side of the frame: how far down the draw a light is, and how far out along the bow
            "p": np.stack(((1 - fy) / 2, (1 + fx) / 2, (1 + fy) / 2, (1 - fx) / 2)),
            "q2": np.stack((fx * fx, fy * fy, fx * fx, fy * fy)),
            "r": np.hypot(fx, fy), "side": side, "deep": (z[side] + 1) / 2, "left": x[side] < 0,
            "clicks": 3, "draw": 0.2, "shot": 99.0, "shots": 0, "last": 9.0, "tick": 0.0, "pull": 0.0,
            "pluck": 9.0, "clock": 0.0}


def bow(st, c, way, draw, wood, cord, teeth, hot, wide):
    """One bow, its cord and the teeth it has passed. The more it's drawn, the further its limbs bend."""
    p, q2 = st["p"][way], st["q2"][way]
    shot = st["shot"]
    shudder = 0.09 * np.cos(shot * 2 * np.pi * 2) * np.exp(-shot / 0.9)
    limb = 0.15 + 0.05 * wide + (0.03 + 0.24 * draw + shudder) * q2
    body = np.clip((limb - p) / 0.015, 0, 1)
    grain = 0.72 + 0.28 * (np.abs((p * 22) % 1 - 0.5) < 0.3)
    quiver = 0.012 * np.sin(st["clock"] * 2 * np.pi * 4) * draw
    thread = np.clip(1.6 - np.abs(p - draw - quiver) / 0.035, 0, 1)
    passed = (p < draw) & (p > limb) & (np.abs(p * TEETH % 1 - 0.5) < 0.27)
    tone = c["walnut"] + (c["sore"] - c["walnut"]) * hot
    light = tone * (body * grain * wood)[:, None]
    light += tone * (passed * teeth)[:, None]
    np.maximum(light, c["cord"] * (thread * cord)[:, None], out=light)
    return light


def render(f, rgb):
    st, c = f.state, f.colour
    h, bass = st["hero"], st["bass"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    bass.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st.update(clicks=3, draw=0.2, shot=99.0, shots=0, last=9.0, tick=0.0, pull=0.0, pluck=9.0, clock=0.0)
    st["clock"] = (st["clock"] + beats) % 64
    st["shot"] = min(99.0, st["shot"] + beats)
    st["last"] += beats
    st["pluck"] += beats
    st["tick"] *= np.exp(-beats / 0.45)
    alive = min(1.0, 3 * f.energy)
    storm = s.storm > 0.5
    second = s.drops > 0 and s.drops % 2 == 0
    scene = (SECOND if second else FIRST)[s.scene % 4] if storm else -1
    low = bass.level * bass.on

    # --- what winds it and what lets go ---------------------------------------------
    if s.drop:
        st["shot"], st["shots"], st["pull"], st["last"] = 0.0, 0, 0.17, 0.0
        st["draw"], st["clicks"] = 1.0, 3
    elif storm:
        loose = ear.snap or ear.beat and st["pull"] > 0.9
        if loose and st["shot"] > 0.8 and st["pull"] > 0.3:
            st["shot"], st["pull"] = 0.0, 0.17
            st["shots"] += 1
        elif ear.beat or ear.kick and st["last"] > 0.4:
            st["pull"], st["tick"], st["last"] = min(0.96, st["pull"] + 0.42), 1.0, 0.0
        if ear.beat or ear.snap:
            st["pluck"] = 0.0
        st["clicks"] = 3
    else:
        click = (h.note or ear.snap and s.drive > 0.5) and st["last"] > 0.9
        if s.togo < 36:  # the drop is coming: wind it all the way by the last bar
            due = int(np.clip((36 - s.togo) / 32, 0, 1) * TEETH)
            if due > st["clicks"]:
                st["clicks"], st["tick"], st["last"] = due, 1.0, 0.0
        elif click:
            st["clicks"], st["tick"], st["last"] = st["clicks"] + 1, 1.0, 0.0
            if st["clicks"] > TEETH - 1:  # the pawl slips and it has to be wound again
                st["clicks"], st["shot"] = 4, 0.25
        st["pull"] = 0.02 + 0.94 * st["clicks"] / TEETH
    quick = 0.05 if st["pull"] < st["draw"] and storm else 0.4 if st["pull"] < st["draw"] else 0.10
    st["draw"] += (st["pull"] - st["draw"]) * (1 - np.exp(-beats / quick))
    draw, shot, front = st["draw"], st["shot"], st["front"]

    # --- the weapon -------------------------------------------------------------------
    crack = np.exp(-shot / 0.35)
    if not storm:
        held = np.clip((s.togo - 3) / 3, 0, 1) if s.togo < 90 else 1.0  # the last bar is the cord alone
        note = max(h.level * h.on, st["tick"])
        busy = np.clip(s.drive * 2 - 0.6, 0, 1)
        wood = (0.45 + 0.25 * draw + 0.3 * max(ear.thump * busy, 0.6 * low)) * s.light * held
        teeth = (0.22 + 0.5 * st["tick"] + 0.35 * ear.crack * busy) * s.light * held
        cord = (0.62 + 0.38 * note) * max(s.hero_light, 0.55 if s.togo < 9 else 0.0)
        light = bow(st, c, 0, draw, wood, cord, teeth, draw ** 1.5, 0.3 * low)
        light *= np.where(front, 1.0, 0.30 + 0.35 * busy)[:, None]
    elif scene == 3:
        # The bare strings, plucked: five of them, swinging wide and settling
        p = st["p"][0]
        n = np.clip(np.floor(p * 5), 0, 4)
        swing = np.sin(st["pluck"] * 2 * np.pi * 2.0 + n * 1.3) * np.exp(-st["pluck"] / 0.8) * 0.055
        near = np.abs(p - (n + 0.5) / 5 - swing)
        size = 0.032 + 0.035 * low
        string = np.clip((size - near) / 0.012 + 0.5, 0, 1)
        struck = np.exp(-st["pluck"] / 0.5)
        light = (c["sore"] + (c["cord"] - c["sore"]) * max(crack, 0.5 * struck)) * (string * (0.6 + 0.4 * struck))[:, None]
        blur = np.clip(1 - near / 0.10, 0, 1) * (1 - string)
        light += c["walnut"] * (blur * (0.25 + 0.6 * struck))[:, None]
        light *= np.where(front, 1.0, 0.6)[:, None]
    else:
        wood, teeth, cord = 0.62 + 0.38 * max(ear.thump, low), 0.35 + 0.6 * st["tick"], 1.0
        hot = min(1.0, 0.25 + draw)
        if scene == 0:
            light = bow(st, c, 0, draw, wood, cord, teeth, hot, low)
        elif scene == 1:  # turned on its side, four shots one way and four the other
            light = bow(st, c, 1 if st["shots"] // 4 % 2 == 0 else 3, draw, wood, cord, teeth, hot, low)
        else:
            light = bow(st, c, 0, draw, wood, cord, teeth, hot, low)
            np.maximum(light, bow(st, c, 2, draw, wood, cord, teeth, hot, low), out=light)
        light *= np.where(front, 1.0, 0.6)[:, None]
    # The shot comes out of the front wall: a white ring bursting from its middle to its corners
    big = s.since < 6
    if storm and shot < (3 if big else 1.6):
        out = 0.55 + 2.0 * (shot - 0.12) if shot > 0.12 else -9.0
        gap = out - st["r"]
        ring = (gap > 0) * np.exp(-np.maximum(gap, 0) / (0.55 if big else 0.30)) * front
        ring *= np.exp(-shot / (1.6 if big else 0.8)) * (st["p"][0] > 0.30 if big else 1.0)  # the bow stays orange
        np.maximum(light, c["bolt"] * ring[:, None], out=light)
        if big:  # the cord cracks back up to the bow, and the path it took burns out behind it
            p = st["p"][0]
            gone = shot / 0.35 - (1 - p)  # above 0 where the cord has been
            trail = (p > 0.30) * (gone > -0.12) * np.exp(-np.maximum(gone, 0) / 0.8)
            np.maximum(light, c["cord"] * (np.where(front, 1.0, 0.5) * trail)[:, None], out=light)
        # The bolt itself, from the back to the front along the rails
        head = shot / 0.30
        behind = head - st["deep"]
        run = (behind > 0) * np.exp(-behind / (0.9 if big else 0.6))
        if not big:
            run = run * (st["left"] == (st["shots"] % 2 == 0))
        rgb[st["side"]] = c["bolt"] * run[:, None]
    rgb[st["idx"]] = np.maximum(rgb[st["idx"]], light)
    rgb *= alive
    np.clip(rgb, 0, 1, out=rgb)
