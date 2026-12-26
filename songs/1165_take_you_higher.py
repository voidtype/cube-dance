"""The baroque heaven machine. A tight knot of painted cloud, shell pink, sits low in the middle of the front edge. Unseen
windlasses turn, and with each phrase it opens one ring wider, ring outside ring with darkness between them, out along the
floor and up the posts. The rings swell with the voice, and every syllable runs outwards through them. Just before the drop
they're wound back down into one small knot, and then there's a dark beat.

At the drop the rings fly outwards past all four posts, gold spokes burst out of the middle on the snare, and the whole thing
goes up: the heart of it climbs the cube, faster and faster, and leaves through the roof with everybody aboard,
and the next one is already rising from the floor. The second time the spokes turn like a wheel. Gold is only ever the spokes.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Take You Higher", "artist": "Wilkinson", "bpm": 174.0, "seconds": 287}
SWATCHES = {"shell": "#ff7468", "rose": "#c81e58", "pearl": "#ffb0a4", "gold": "#ffbe1e"}
STEP = 0.44    # from one ring to the next, in half cube sides


def setup(cube):
    at = Place(cube)
    plain = ~at.corner
    return {
        "hero": Hero("voice", 260, 1500), "score": Score(fade=False), "at": at,
        "near": np.where(at.z > 0.74, 1.0, np.where(at.z < -0.74, 0.30, 0.55)).astype(np.float32),
        "solid": np.where(plain, 1.0, 0.55).astype(np.float32), "front": (at.z > 0.74) & plain,
        "flat": np.square(at.x) + np.square(at.z - 1), "open": 1.0, "clock": 0.0, "phrase": 0.0, "notes": [], "kick": 0.0,
        "spoke": 9.0, "up": False, "age": 999.0, "light": 0.0, "was": False, "lifts": 0, "run": 0.0, "wheel": 0.0, "breath": 0.0,
    }


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(open=1.0, phrase=0.0, up=False, age=999.0, light=0.0, was=False, lifts=0)
        st["notes"].clear()
    alive = min(1.0, 3 * f.energy)
    for name in ("clock", "phrase", "age", "spoke"):
        st[name] += beats
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.35)
    song = f.track if f.track and f.track.phrase else None
    chorus = bool(song and song.phrase.kind == "chorus")
    soon = song and not chorus and song.next_phrase and song.next_phrase.kind == "chorus" and song.next_phrase_in is not None
    togo = song.next_phrase_in / s.span if soon else 99.0
    came = (chorus and not st["was"] and f.energy > 0.1) if song else s.drop
    st["was"] = chorus and (st["was"] or came)
    if came and not (st["up"] and st["age"] < 32):
        st.update(up=True, age=0.0, light=0.0, lifts=st["lifts"] + 1, spoke=0.0, run=0.0, kick=1.0)
    st["light"] = 0.0 if chorus or s.drive > 0.5 else st["light"] + beats
    if st["up"] and st["light"] > 5:
        st.update(up=False, open=1.0, phrase=0.0)
    st["breath"] += (h.level - st["breath"]) * (1 - np.exp(-beats / (0.15 if h.level > st["breath"] else 0.8)))

    if not st["up"]:
        # --- the knot, opening a ring at a time ------------------------------------------------------------------------------------
        want = min(5.0, 1.6 + 1.1 * (st["phrase"] // 32))
        if togo < 6:
            want = 0.55
        st["open"] += (want - st["open"]) * (1 - np.exp(-beats / (0.9 if want < st["open"] else 2.0)))
        far = np.sqrt(st["flat"] + np.square(g.y + 1.0))
        far = far / (1 + 0.07 * st["breath"] + 0.05 * st["kick"] * s.drive)
        ring = far / STEP
        which = np.floor(ring)
        place = ring - which
        # each ring is a fat roll of cloud, lit along its middle and rosy underneath
        roll = np.clip((0.30 - np.abs(place - 0.40)) * 14, 0, 1) * np.clip((st["open"] - which) * 1.0, 0, 1)
        glow = 0.48 + 0.22 * st["breath"] + 0.18 * st["kick"] * s.drive
        if h.note:
            st["notes"] = st["notes"][-3:] + [0.0]
        st["notes"] = [q + beats for q in st["notes"] if q < 3]
        ripple = np.zeros(f.cube.n, np.float32)
        for q in st["notes"]:
            ripple = np.maximum(ripple, np.clip(1.2 - np.abs(ring - 3.2 * q), 0, 1) * np.exp(-q / 1.6))
        light = roll * st["near"] * st["solid"] * alive
        rgb += c["rose"] * (light * (place < 0.36) * glow)[:, None]
        rgb += c["shell"] * (light * (place >= 0.36) * (glow + 0.1))[:, None]
        rgb += c["pearl"] * (light * ripple * 0.65)[:, None]
        if togo < 1.3:
            rgb *= 0.02
        return

    # --- and up ----------------------------------------------------------------------------------------------------------------------------
    lap = st["age"] % 16 / 16
    if st["age"] % 16 < beats:
        st["spoke"] = 0.0
    heart = -1.0 + 2.9 * lap ** 2.2    # where the middle of it is, slow to leave and quick through the roof
    st["run"] += beats * (0.32 + 0.25 * st["kick"])
    far = np.sqrt(st["flat"] + np.square(g.y - heart))
    wave = far / 0.70 - st["run"]
    place = wave - np.floor(wave)
    past = far < 0.4 + 1.6 * st["age"]
    roll = np.clip((0.235 - np.abs(place - 0.5)) * 14, 0, 1) * past
    glow = 0.62 + 0.20 * st["breath"] + 0.25 * st["kick"]
    light = roll * st["near"] * st["solid"] * alive
    rgb += c["rose"] * (light * (place < 0.42) * glow)[:, None]
    rgb += c["shell"] * (light * (place >= 0.42) * glow)[:, None]
    rgb += c["pearl"] * (light * 0.30 * st["breath"])[:, None]
    # the spokes, out of the middle of it
    if ear.snap and st["spoke"] > 0.8:
        st["spoke"] = 0.0
    q = st["spoke"]
    if q < 2.0:
        if st["lifts"] > 1:
            st["wheel"] += beats * 0.16
        angle = np.arctan2(g.y - heart, g.x) + st["wheel"]
        spoke = np.abs((angle / (np.pi / 6) + 0.5) % 1.0 - 0.5) < 0.17
        across = np.hypot(g.x, g.y - heart)
        ray = st["front"] * spoke * (across < 0.3 + 6 * q) * np.exp(-max(0.0, q - 0.35) / 0.35)
        rgb *= (1 - ray)[:, None]
        rgb += c["gold"] * ray[:, None]
