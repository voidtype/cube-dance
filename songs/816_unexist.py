"""A spy's file goes through the shredder. A white page of ruled print is fed down into a red humming slit across
the middle of the frame, a notch for every beat, and comes out underneath as thin twisting strips that pile up on
the floor. The bass is the motor: it forces the slit open and speeds the strips.

When the weight lands the frame itself is shredded. A slanted tear jumps down the cube with every beat: above it
there are only loose ash-grey slivers falling, below it the page is still whole, and each snare turns the slivers
over. Later the page is dragged through sideways, and last it's cross-cut: every kick shows the page complete for
a moment, then it comes apart into falling chips. In quiet parts one sheet sinks slowly at the front.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Unexist", "artist": "Reso", "bpm": 172, "seconds": 385}
SWATCHES = {"paper": "#fff4dc", "ash": "#8093a8", "slit": "#ff2a0a", "ink": "#1c2c48"}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    pos = np.stack((x, y, z), 1)
    along = np.zeros(cube.n, np.float32)
    stands = np.zeros(cube.n, bool)
    for part in cube.runs:  # which way each strip of lights lies
        way = int(np.ptp(pos[part], axis=0).argmax())
        along[part] = pos[part, way]
        stands[part] = way == 1
    rng = cube.rng
    lane = at.lane.astype(np.float32)
    chance = rng.random((512, 64)).astype(np.float32)  # one number for each chip of each strip
    return {"hero": Hero("bass", 45, 260), "score": Score(fade=False), "x": x, "y": y, "z": z, "along": along,
            "stands": stands, "lane": lane, "run": at.run % 512, "chance": chance,
            "front": np.clip((z - 0.75) * 20, 0, 1), "slant": (y + 0.35 * x * np.sign(z)) / 1.35,
            "fast": 0.0, "slow": 0.0, "act": 0, "since": 99.0, "acted": 0, "page": 0.0, "goal": 0.0, "fall": 0.0,
            "kick": 0.0, "snap": 0.0, "flip": 0.0, "turned": 0.0, "pile": 0.0, "tear": 0.0, "scene": 0, "slam": 0.0, "quiet": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, dt = s.ear, f.dt / s.span, f.dt
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(fast=0.0, slow=0.0, act=0, since=99.0, acted=0, page=0.0, goal=0.0, pile=0.0, tear=0.0, scene=0, quiet=0.0)

    # The song has no marked chorus, so weigh it: a sudden gain in weight is a drop
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else 0.3 * f.audio.bass
    if st["slow"] == 0:  # the first sound isn't a drop
        st["fast"] = st["slow"] = loud
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-dt / 0.35))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-dt / 8))
    st["since"] += beats
    hit = ear.beat or ear.kick
    st["quiet"] = st["quiet"] + beats if ear.drive < 0.45 else 0.0
    landed = s.drop or hit and st["since"] > 28 and st["fast"] > 1.38 * st["slow"] and ear.drive > 0.6
    if landed:
        st["act"] = min(2, st["act"] + 1)
        st["since"], st["acted"] = 0.0, ear.beats
        st["slam"], st["tear"], st["pile"] = 1.0, 0.0, 0.0
    elif s.opened > 150:
        st["act"] = 2
    elif s.opened > 48:
        st["act"] = max(1, st["act"])
    calm = st["quiet"] > 3 or st["act"] == 0
    st["slam"] *= np.exp(-beats / 1.5)
    scene = (ear.beats - st["acted"]) // 32 % 4 if st["act"] == 2 else 0
    scene = (1, 0, 2, 3)[scene] if st["act"] == 2 else 0
    if scene != st["scene"]:
        st["scene"], st["tear"], st["goal"], st["page"] = scene, 0.0, 0.0, 0.0

    # --- what's heard -------------------------------------------------------------
    if hit:
        st["goal"] += 0.25 if not calm else 0.0
        st["tear"] = (st["tear"] + 1) % 9
        st["pile"] = min(1.0, st["pile"] + 0.03)
    if ear.kick:
        st["kick"] = 1.0
    if ear.snap:
        st["snap"] = 1.0
        st["flip"] += 0.5
    st["kick"] *= np.exp(-beats / 0.8)
    st["snap"] *= np.exp(-beats / 0.7)
    if calm:
        st["goal"] += 0.05 * beats * alive
        st["pile"] *= np.exp(-beats / 40)
    st["page"] += (st["goal"] - st["page"]) * (1 - np.exp(-beats / 0.12))
    st["turned"] += (st["flip"] - st["turned"]) * (1 - np.exp(-beats / 0.15))
    motor = max(ear.rumble, h.level) * alive
    st["fall"] += beats * (0.10 + 0.55 * motor * (not calm))
    x, y, z, along, lane, stands = (st[k] for k in ("x", "y", "z", "along", "lane", "stands"))

    # --- loose slivers, all over the frame: each strip falls at its own pace ------------
    pace = 0.6 + 0.8 * lane
    place = along * 3.2 + st["fall"] * pace * np.where(stands, 1.0, np.where(lane > 0.5, 0.5, -0.5)) + 7 * lane + st["turned"]
    chip = np.floor(place)
    part = place - chip
    luck = st["chance"][st["run"], chip.astype(int) % 64]
    twist = np.abs(np.sin(np.pi * (part + 0.8 * st["fall"] + luck)))  # they turn as they fall, showing an edge

    def slivers(keep, long):
        return ((luck < keep) & (part < long)) * (0.35 + 0.65 * twist)

    # --- a page of print: ruled lines with words blacked out -----------------------------
    def page(height, across, moved):
        """height runs up the page, across along the line."""
        line = height * 5 + moved * 5
        row = np.floor(line)
        ruled = line - row < 0.72
        word = st["chance"][(row.astype(int) * 7) % 512, (np.floor(across * 4 + 40)).astype(int) % 64]
        return ruled * (0.28 + 0.72 * (word > 0.3))

    grey, white = c["ash"], c["paper"]
    if scene in (0, 2):
        # Scene 2 is the same machine on its side: the page is dragged across, and the back goes the other way
        side = scene == 2
        d = x * np.where(z > 0, -1, 1) if side else y
        long = 2.2 if side else 1.9  # how much page sticks out of the slit
        moved = st["page"] % 2.0
        top = long - 1.1 * moved  # the end of this page going by
        new = top + 0.25  # the next one follows it
        sheet = (d > 0) * ((d < top) | (d > new))
        only = st["front"] if st["act"] < 2 or calm else 0.45 + 0.55 * st["front"]
        ink = page(d, y if side else np.where(np.abs(x) > 0.82, z, x), moved)
        glow = (0.55 + 0.35 * st["kick"] + 0.5 * st["slam"]) if not calm else 0.5
        rgb += white * (sheet * ink * only * glow * alive)[:, None]
        rgb += white * ((np.abs(d - top) < 0.05) * (d > 0) * only * alive)[:, None]  # its torn end
        out = slivers(0.62 if not calm else 0.4, 0.6) * (d < 0)
        if st["act"] < 2 or calm:
            out = out * (0.25 + 0.75 * st["front"])
        rgb += (grey * (0.8 if not calm else 0.55) + white * (0.5 * st["snap"])) * (out * alive)[:, None]
        # The slit: the bass forces it open
        gape = 0.045 + (0.20 * motor if not calm else 0.03 * motor)
        teeth = 0.45 + 0.55 * (((along * 14 + 6 * st["fall"]) % 1.0) < 0.6)
        mouth = np.abs(d) < gape
        rgb[mouth] = (c["slit"] * ((0.55 + 0.55 * motor) * alive * (0.35 + 0.65 * only[mouth]) * teeth[mouth])[:, None])
    elif scene == 1:
        # The frame is the page. A tear jumps down it on every beat, and what's above falls apart.
        edge = 1.05 - 0.26 * st["tear"]
        over = st["slant"] - edge
        whole = over < 0
        ink = page(y, np.where(np.abs(x) > 0.82, z, x), 0.0)
        rgb += white * (whole * ink * (0.40 + 0.45 * st["kick"]) * alive)[:, None]
        loose = slivers(0.60, 0.62) * ~whole
        rgb += (grey * (0.75 + 0.35 * motor) + white * (0.7 * st["snap"])) * (loose * alive)[:, None]
        rip = np.abs(over) < 0.05 + 0.10 * motor
        rgb[rip] = c["slit"] * (0.65 + 0.5 * motor) * alive
    else:
        # Cross-cut: whole on the kick, then chips
        apart = 1 - st["kick"]
        cut = part < 0.95 - 0.5 * apart
        kept = luck < 0.98 - 0.52 * apart
        band = np.abs((st["slant"] + 0.25 * st["fall"]) % 1.0 - 0.5) < 0.34
        rgb += (white * (1 - 0.55 * apart) + grey * (0.35 * apart)) * ((cut & kept & band) * (0.45 + 0.55 * twist) * alive)[:, None]
        rgb += c["slit"] * ((cut & kept & ~band & (luck < 0.45)) * (0.12 + 0.9 * motor * st["snap"]) * alive)[:, None]

    # --- what it leaves on the floor ----------------------------------------------------
    heap = (y < -0.8) & (st["chance"][st["run"], (np.floor(along * 9) + 20).astype(int) % 64] < 0.75 * st["pile"])
    rgb += (grey * 0.45 + white * (0.35 * st["snap"])) * (heap * alive * (0.4 + 0.6 * st["front"]))[:, None]
    rgb *= s.light
