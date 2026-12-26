"""An icebreaker coming for someone. A small amber lamp sings on the front post, far out in pale pack ice. From the other side a
red bow rams the sheet, rides up, stops, backs off and rams again, a little further each time, and white cracks run ahead of it.
The drop splits the ice from face to face and the ship lunges through to the lamp a beat at a time, leaving black open water.
Then it stands still and looks, with a searchlight. In the last drops the lamp is aboard and rides at the prow, right round the
cube, while the sea freezes shut behind.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, cone, inside, turned

API = 1
SONG = {"title": "Get To Me", "artist": "Culture Shock", "bpm": 174, "seconds": 245}
SWATCHES = {"hull": "#ff0c10", "ice": "#5cc4ff", "deep": "#1c5cff", "foam": "#f2fbff", "lamp": "#ff9a1a", "beam": "#fff3c0"}
KNOBS = {"lamp": Knob(1.0, 0, 1.4), "ice": Knob(1.0, 0, 1.5)}
PADS = {"ram": Pad("fire", "hull")}


def setup(cube):
    rng, xyz = cube.rng, cube.xyz.astype(np.float32)
    x, y, z = xyz.T
    # Plates of ice: every light belongs to the nearest of 110 random places on the frame, with a black crack between two
    seeds = xyz[rng.choice(cube.n, 110, replace=False)]
    far = np.sqrt(np.square(xyz[:, None] - seeds[None]).sum(axis=2))
    plate = far.argmin(axis=1)
    two = np.partition(far, 1, axis=1)[:, :2]
    whole = (two[:, 1] - two[:, 0] > 0.05).astype(np.float32)
    walk = np.where(z >= np.abs(x), (x / 1.35 + 1) / 2, np.where(x > np.abs(z), 1 + (1 - z / 1.35) / 2,
                    np.where(-z >= np.abs(x), 2 + (1 - x / 1.35) / 2, 3 + (z / 1.35 + 1) / 2))) % 4
    lamp = np.array([1.17, 0.05, 1.17], np.float32)  # on the front post
    # Metres along the frame from the lamp, for the rings it sends out
    a, b = np.abs(xyz - lamp).sum(axis=1), np.abs(y - lamp[1])
    post = (np.abs(x - 1.17) < 0.21) & (np.abs(z - 1.17) < 0.21)
    return {"hero": Hero("voice", 320, 1300), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z, "xyz": xyz,
            "whole": whole, "tone": rng.random(110).astype(np.float32)[plate], "turn": rng.random(110).astype(np.float32)[plate],
            "odd": rng.permutation(110)[plate] % 2, "walk": walk.astype(np.float32), "from_lamp": a, "lamp_y": b, "lamp_post": post,
            "ice": np.ones(cube.n, np.float32), "clock": 0.0, "tick": 0, "rams": 0, "crack": 9.0, "start": -1.2, "rings": [],
            "lap": 2.0, "sail": 2.0, "aboard": 0.0, "press": 9.0}


def verse(f, s):
    """Which drop this is. The deck knows even if we were mixed in late."""
    song, n, was = f.track, 0, False
    if song and song.phrases and song.elapsed is not None:
        for p in song.phrases:
            if p.time > song.elapsed + 0.1:
                break
            now = p.kind == "chorus"
            n += now and not was
            was = now
    return max(n, s.drops)


def ramming(ph, period):
    """How far the bow is from where it struck, and how high it rides, this many beats after the blow."""
    p = ph / period
    if p < 0.35:
        return 0.16 * (1 - np.exp(-ph * 1.6)), 0.30 * np.exp(-p * 3) * (1 - np.exp(-ph * 3))
    if p < 0.68:
        e = (p - 0.35) / 0.33
        return 0.16 - 0.72 * e * e * (3 - 2 * e), 0.10 * (1 - e)
    e = (p - 0.68) / 0.32
    return -0.56 * (1 - e * e * e), 0.0


def lunge(beats):
    """Whole beats, each one a shove and a glide."""
    n = np.floor(beats)
    return n + 1 - (1 - (beats - n)) ** 3


def render(f, rgb):
    st, c, k, a, dt = f.state, f.colour, f.knob, f.audio, f.dt
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, alive, x, y = s.ear, min(1.0, 3 * f.energy), st["x"], st["y"]
    ice, beats = st["ice"], dt / s.span
    if f.discontinuity:
        st["rings"].clear()
        ice[:] = 1.0
        st["crack"], st["rams"], st["aboard"] = 9.0, 0, 0.0
    st["clock"] += beats
    st["clock"] += ((a.beat - st["clock"] + 0.5) % 1.0 - 0.5) * 0.12
    if s.drop:
        st["clock"] = a.beat if a.beat < 0.5 else a.beat - 1
        ice[:] = 1.0
        st["crack"], st["start"], st["rams"] = 0.0, -0.6, 0
        st["sail"] = 0.55
    clock = max(0.0, st["clock"])
    storm, calm, act = s.storm > 0.6 and s.drops > 0, s.drive < 0.45 and s.since > 20, verse(f, s)
    st["press"] = 0.0 if f.pad["ram"].pressed else st["press"] + beats
    scene = s.scene + max(0, act - 1)

    # --- where the ship is ---
    hull = foam = None
    lift, fade, voyage = 0.0, 1.0, storm and act >= 4
    st["aboard"] += (voyage - st["aboard"]) * (1 - np.exp(-beats / 0.5))
    look = False
    if voyage:
        way = 1 if s.scene % 2 == 0 else -1
        st["sail"] += way * (lunge(clock) - lunge(max(0.0, clock - beats))) * 0.25 * (-1 if f.reverse else 1)
        ahead = (way * (st["sail"] - st["walk"]) + 2) % 4 - 2 + 0.10 * y  # edges behind the stem
        shape = (ahead > 0) & (ahead < 0.62)
        stem = np.abs(ahead) < 0.035
        other = (ahead + 4) % 4 - 2  # and her sister, always across the bay
        shape, stem = shape | (other > 0) & (other < 0.5), stem | (np.abs(other) < 0.035)
        hull, foam = shape, stem
    elif not calm or s.togo < 17:
        axis, period = x, 16.0
        if storm and scene % 3 == 0:  # through and through, from the side and then from the back
            ph, axis = clock % 16, x if clock % 32 < 16 else st["z"]
            bow = -1.25 + 2.25 * min(12.0, lunge(ph)) / 12
            fade = np.clip((16 - ph) / 2, 0, 1)
            lift = 0.18 * np.exp(-(ph % 1) * 3)
        elif storm and scene % 3 == 1:
            bow, look = -0.75 + 0.05 * np.sin(clock * np.pi / 8), True
        else:
            period = 4.0 if storm else 16.0
            ph = (16 - s.togo) % 16 if s.togo < 17 else clock % period
            tick = int(clock // period)
            if tick != st["tick"] and s.togo > 17:
                st["rams"], st["crack"] = st["rams"] + 1, 0.0
            st["tick"] = tick
            go, lift = ramming(ph, period)
            bow = (-0.9 if storm else -1.05) + min(0.9, (0.11 if storm else 0.07) * (st["rams"] % 8 + 1)) + go
        ahead = bow + 0.38 * y * (1 + 2 * lift) - 1.1 * lift * (y < 0) - axis
        hull, foam = (ahead > 0) & (ahead < (1.3 if storm else 0.95)), np.abs(ahead) < 0.06
        st["start"] = bow
    if st["press"] < 6:
        ahead = -1.2 + ramming(st["press"], 6)[0] + 1.2 * np.exp(-st["press"]) + 0.38 * y - st["z"]
        extra = (ahead > 0) & (ahead < 1.5)
        hull = extra if hull is None else hull | extra
        foam = np.abs(ahead) < 0.06 if foam is None else foam

    # --- the ice: broken where the ship has been, and it freezes shut again plate by plate ---
    ice += beats / (9.0 if voyage else 14.0 if storm else 26.0)
    np.minimum(ice, 1.0, out=ice)
    if hull is not None and fade > 0.5:
        ice[hull] = 0.0
    st["crack"] += beats
    front = -1.4 + 2.9 * min(1.5, st["crack"] / (1.5 if s.since < 4 else 1.6))
    if s.since < 3:  # the sheet splits: every other plate goes under as the crack passes
        ice[(st["odd"] == 1) & (x < front) & (x > front - 0.6)] = 0.0
    solid = st["whole"] * (ice > 0.25 + 0.7 * st["turn"])
    rock = np.where(st["odd"] == 0, ear.thump, ear.crack)
    # A flat sheet on the floor until the drop heaves it up the posts
    shown = st["tone"] > (0.30 if s.since < 4 else 0.45) if storm else (st["tone"] > 0.62) & (y < -0.9)
    much = (0.07 + 0.30 * st["tone"] ** 2) * (0.8 + 0.5 * s.drive) + (0.8 if storm else 0.22) * rock * s.drive * st["tone"] + 0.6 * np.exp(-s.since / 5)
    if calm:  # new ice in a still sea, and it only glints
        much = 0.05 + 0.22 * st["tone"] ** 2 * (0.6 + 0.4 * np.sin(clock * np.pi / 8 + 40 * st["turn"]))
    if storm:
        much *= 1.25
    much = much * solid * shown * alive * k["ice"]
    rgb += (c["deep"] + (c["ice"] - c["deep"]) * np.clip(st["tone"] * 1.2, 0, 1)[:, None]) * much[:, None]

    # The crack that runs ahead of each blow, jagged, through the plates
    if st["crack"] < 2:
        jag = np.abs(x - front - 0.12 * np.sin(9 * y + 7 * st["z"]))
        hit = np.clip(1.5 - jag / (0.20 if s.since < 4 else 0.08), 0, 1) * (1.0 if s.since < 4 else 0.45 * s.drive)
        rgb += c["foam"] * hit[:, None]
        rgb += c["ice"] * (np.clip(1 - (front - x) / 0.8, 0, 1) * (x < front) * st["whole"] * hit.max() * 0.4)[:, None]

    # --- the ship ---
    if hull is not None:
        engine = 0.35 + 0.65 * s.drive if not storm else 0.75 + 0.25 * ear.thump
        rgb[hull] *= 1 - fade
        rgb[hull] += c["hull"] * (engine * fade * alive)
        rgb[foam] += c["foam"] * (0.9 * fade * alive * (0.35 + 0.65 * max(ear.thump, float(voyage))))
    if look:  # a searchlight from the bridge, swinging across and never quite stopping
        swing = 0.75 * np.sin(clock * np.pi / 8)
        p = turned(st["xyz"], yaw=swing, roll=-np.pi / 2 - 0.30 + 0.22 * np.sin(clock * np.pi / 4), at=(-1.5, 1.0, 0.0))
        lit = inside(cone(p, 0.24), 0.03) * ~hull
        rgb += c["beam"] * (lit * (0.55 + 0.35 * ear.thump) * alive)[:, None]
    rgb *= 1 - (0.35 + 0.25 * (s.drive < 0.5)) * h.shine
    rgb *= s.light

    # --- the hero: the lamp, that swells with the voice and sends a ring out over the ice for each word ---
    glow = k["lamp"] * s.hero_light * alive
    if h.note:
        st["rings"] = st["rings"][-1:] + [0.0]
    home = 1 - st["aboard"]
    st["rings"] = [r + beats for r in st["rings"] if r < 5]
    if home > 0.05:
        for r in st["rings"]:
            band = np.clip(1.5 - np.abs(st["from_lamp"] - 0.25 - 1.15 * r) / 0.09, 0, 1)
            rgb += c["lamp"] * (band * (y < -0.9) * glow * home * 0.8 * np.exp(-r / 2.2))[:, None]
        size = (0.13 + 0.62 * h.level * max(h.shine, 0.3) + 1.3 * np.exp(-s.since / 2.5)) * f.size
        post = st["lamp_post"]
        flame = np.clip((size - st["lamp_y"][post]) / 0.05, 0, 1)
        heart = np.clip(1.4 - st["lamp_y"][post] / (0.4 * size + 0.05), 0, 1)
        rgb[post] *= (1 - flame * min(1.0, glow * home))[:, None]
        rgb[post] += (c["lamp"] + (c["beam"] - c["lamp"]) * heart[:, None]) * (flame * glow * home)[:, None]
    if st["aboard"] > 0.05 and voyage:  # carried at the prow
        room = (way * (st["walk"] - st["sail"]) + 2) % 4 - 2 - 0.10 * y
        reach = 0.09 + 0.30 * h.level
        lit = (room > 0.035) & (room < 0.035 + reach)
        rgb[lit] = c["lamp"] * (glow * st["aboard"] * (0.7 + 0.5 * h.level))
    f.light("ram", c["hull"], 0.3 + 0.7 * ear.thump)
