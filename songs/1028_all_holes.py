"""A block of cold jade gets its middle bored out, then the middle of every piece left, and again, until it
is all holes and no surface. The kick drives the drill and the snare lights the raw white rims. Every eight bars the block
is whole again and the drill starts over. The drop knocks out the last bits: only a grid of tiny white corners
hangs there, brightest where the bass growls. Now the drums play the missing pieces: the kick is
the big holes, the snare the middle ones, the bass the small ones, each filled with jade for a moment and bored out again.
Later the holes march sideways, and when the full weight comes back you fall into them, for ever, as every hole is full of
smaller ones.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Surfaceless (Noisia's 'Outer Edges' Remix)", "artist": "Noisia", "bpm": 160, "seconds": 160}
SWATCHES = {"jade": "#00a86b", "deep": "#006e5a", "mint": "#5cffc0", "white": "#eafff6"}
DEPTH = 3  # sizes of hole


def setup(cube):
    at = Place(cube)
    flat = np.abs(np.stack((at.x, at.y, at.z), 1))
    axis = flat.argmin(axis=1)
    along = np.take_along_axis(cube.xyz01, axis[:, None], 1)[:, 0]
    along = np.where(axis == 2, 1 - along, along)  # nearest the crowd is the start
    # how much each light matters: the front first, the sides less, the back a hint
    near = np.where(at.z > 0.74, 1.0, np.where(at.z > -0.74, 0.42, 0.10))
    return {
        "hero": Hero("bass", 60, 420), "score": Score(), "at": at, "edge": ~at.corner,
        "along": along.astype(np.float32), "near": near.astype(np.float32), "y": at.y.astype(np.float32),
        "sheen": ((at.x + 0.8 * at.y - 0.6 * at.z) / 2.4).astype(np.float32), "still": None,
        "drilled": 0.0, "goal": 0.0, "work": 0, "hits": np.full(3, 9.0), "slide": 0.0, "slide_to": 0.0,
        "fall": 0.0, "acts": 0, "quiet": 0.0, "steady": 0.0, "playing": False, "band": 0.0, "raw": 0.0, "burst": 0.0, "push": 0.0, "whole": 0.0,
    }


def holes(along):
    """For each size of hole, how far each light is from the middle of the nearest: 0 there, 1 at its rim."""
    return [np.abs(along * 3**k % 1.0 - 0.5) * 6 for k in range(DEPTH + 1)]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(drilled=0.0, goal=0.0, work=0, acts=0, quiet=0.0, steady=0.0, playing=False, fall=0.0, slide=0.0, slide_to=0.0, burst=0.0)
        st["hits"][:] = 9.0
    alive = min(1.0, 0.3 + 3 * f.energy)
    full = s.drive * min(1.0, 3 * f.energy)
    edge, near = st["edge"], st["near"]

    # Coming back from a real gap after the drop is the heaviest part of the song
    # and it's heard the moment it lands, not once it has settled in.
    if ear.drive < 0.4:
        st["quiet"] += beats
        if st["quiet"] > 2:
            st["playing"] = False
    elif ear.drive > 0.85:
        st["steady"] += beats
        if not st["playing"] and st["steady"] > 0.3 and s.drops:
            st["playing"] = True
            if st["quiet"] > 8 and s.since > 24:
                st["acts"] += 1
                st["burst"] = 1.0
                st["hits"][:] = 0.0
        st["quiet"] = 0.0 if st["playing"] else st["quiet"]
    if ear.drive < 0.7:
        st["steady"] = 0.0
    if s.drop:
        st["burst"] = 1.0
    st["burst"] *= np.exp(-beats / 1.0)
    st["hits"] += beats
    if ear.kick:
        st["hits"][0] = 0.0
        st["push"] = 1.0
    if ear.snap:
        st["hits"][1] = 0.0
        st["raw"] = 1.0
    if h.note:
        st["hits"][2] = 0.0
    if s.drop:
        st["hits"][:] = 0.0
    st["raw"] *= np.exp(-beats / 0.45)
    st["push"] *= np.exp(-beats / 0.45)
    st["band"] += ((2 * h.pitch - 1) - st["band"]) * (1 - np.exp(-beats / 0.15))

    if s.drops and (st["playing"] or s.drive > 0.5 or s.since < 16):  # ------------------------------ all holes, no surface
        st["work"], st["drilled"], st["goal"] = 0, 0.0, 0.0
        heavy = st["acts"] > 0
        scene = s.scene % 2 + 2 if heavy else s.scene % 3
        way = -1 if scene == 3 else 1
        if scene == 1 and ear.beat:
            st["slide_to"] += 1 / 3
        st["slide"] += (st["slide_to"] - st["slide"]) * (1 - np.exp(-beats / 0.12))
        if scene >= 2:
            st["fall"] = (st["fall"] + way * beats * (0.10 + 0.22 * ear.rumble) * (1.7 if heavy else 1.0)) % 1.0
        else:
            st["fall"] *= np.exp(-beats / 0.3)
        # a third of a hole is a hole: shrinking by three brings the same picture back, so it never ends
        phase = st["fall"]
        size = holes((st["along"] + st["slide"]) % 1.0 * 3.0 ** -phase)
        filled = np.zeros(f.cube.n, np.float32)   # a jade plug in a hole
        fine = np.zeros(f.cube.n, np.float32)     # the same in mint, for the snare
        gone = np.zeros(f.cube.n, bool)
        bore = np.clip((st["hits"] - 0.12) / (0.75, 0.6, 0.45), 0, 1.02)  # bored out from the middle
        glow = np.exp(-st["hits"] / (1.1, 0.8, 0.6)) * (1.0, 1.0, 0.45 + 0.55 * h.level)
        for k, d in enumerate(size):
            depth = k - phase
            bored = np.interp(depth, (0, 1, 2), bore)
            much = np.interp(depth, (-1, 0, 1, 2, 3), (0, *glow, 0))
            snare = max(0.0, 1 - abs(depth - 1))
            here = d < 1
            plug = here & ~gone & (d >= bored) & edge
            filled += plug * (much * (1 - snare))
            fine += plug * (much * snare)
            gone |= here
        rest = ~gone & edge  # what the drill left: tiny ends, hanging in the dark
        hear = np.clip(1.3 - 1.7 * np.abs(st["y"] - st["band"]), 0, 1)
        growl = (0.30 + 0.85 * hear * h.level) * alive
        body = 1.0 if heavy else 0.85
        rgb += c["jade"] * (filled * near * body)[:, None]
        rgb += c["mint"] * (fine * near * 0.9)[:, None]
        if heavy:  # the biggest holes have lit rims as you fall past them
            rim = (np.abs(size[0] - 1) < 0.10) | (np.abs(size[1] - 1) < 0.16)
            rgb += c["white"] * (rim * edge * near * (0.25 + 0.75 * st["push"]))[:, None]
        rgb *= s.light
        rgb += c["white"] * (rest * near * growl * s.hero_light)[:, None]
        # the eight real corners, never bored
        pin = at.corner * near * (0.24 + 0.5 * st["push"] + 0.55 * hear * h.level + st["burst"]) * alive
        rgb += c["white"] * (np.minimum(pin, 1.0) * s.hero_light)[:, None]
        if st["burst"] > 0.05:  # the last bits fly out from the middle of every edge to its ends
            out = np.abs(np.abs(st["along"] - 0.5) * 2 - (1 - st["burst"])) < 0.12
            rgb += c["white"] * (out * edge * near * st["burst"] ** 0.5)[:, None]
        return

    # ------------------------------------------------------------------------------- the block and the drill
    if st["still"] is None:
        st["still"] = holes(st["along"])
    st["fall"] = st["slide"] = st["slide_to"] = 0.0
    if ear.beat and full > 0.3:
        st["work"] += 1
        turn = st["work"] % 32
        if turn == 0:
            st["goal"], st["drilled"], st["whole"] = 0.0, 0.0, 1.0
        elif turn <= 27:
            st["goal"] = turn / 9  # nine beats for each size of hole
    elif full <= 0.3:  # with no drums it wears away by itself
        st["goal"] = min(3.0, st["goal"] + beats / 11)
    if s.togo < 10:
        st["goal"] = max(st["goal"], 3.0 - 0.15 * s.togo)
    st["whole"] *= np.exp(-beats / 0.8)
    st["drilled"] += (st["goal"] - st["drilled"]) * (1 - np.exp(-beats / 0.14))
    breath = float(np.clip(s.togo / 10, 0.2, 1)) if s.togo < 10 else 1.0
    left = np.ones(f.cube.n, bool)
    raw = np.zeros(f.cube.n, bool)
    for k in range(DEPTH):
        reach = float(np.clip(st["drilled"] - k, 0, 1))
        if reach <= 0:
            break
        d = st["still"][k]
        raw |= left & edge & (d >= reach) & (d < reach + 0.05 * 3 ** (k + 1) / 1.5) & (reach < 1.01)
        left &= (d >= reach) | ~edge
    raw &= left
    turn = 0.5 + 0.5 * np.sin(np.pi * f.t / s.span / 8)
    sheen = np.clip(1 - np.abs(st["sheen"] - (2.4 * turn - 1.2)) / 0.28, 0, 1)
    stone = 0.20 + 0.10 * ear.rumble + 0.40 * full * st["push"] + 0.5 * st["whole"]
    rgb += c["deep"] * (left * near * stone * alive * breath)[:, None]
    rgb += c["jade"] * (left * near * (stone * 0.6 + 0.75 * sheen) * alive * breath)[:, None]
    rgb *= s.light
    drilling = 0.25 + 0.75 * max(st["raw"], 0.6 * h.level)
    rgb += c["white"] * (raw * near * drilling * alive * s.hero_light * breath)[:, None]
