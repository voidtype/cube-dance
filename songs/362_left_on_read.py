"""A chat you can read from across a field. Lilac messages go up the right front post, one after another, and
the left post stays empty: nobody has answered. Three grey dots pulse in the middle of the top rail as if
someone is typing, stop, start and stop again, while a red unread badge swells in the corner. The drop is the
reply: one fat lime slab shoves in from the left, right across the front, and knocks the whole stack up and out.
After that it's a conversation at full speed. Kicks send lilac on the right, snares send lime on the left, and
every message shunts the rest up a notch, with the singing drawn along the top rail as a voice note. Every
eight bars the chat changes: a call that rings outward from the middle, then a row all in capitals. The second
drop is answered from both sides at once."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Where U Been?", "artist": "Conducta", "bpm": 168.0, "seconds": 208}
SWATCHES = {"lilac": "#9640ff", "lime": "#9dff00", "grey": "#9aa4b8", "badge": "#ff1f3d"}
GAP = 0.055         # between two messages, where a post is 1 long
BARS = 30           # how much of the voice note is on show


def setup(cube):
    at = Place(cube)
    x, up, z = (v.astype(np.float32) for v in (at.x, at.up, at.z))
    front, side = z > 0.78, np.abs(z) <= 0.78
    top = up > 0.88
    # The voice note comes in at the right, runs along the front and on down the left side. The right side mirrors it.
    bar = np.where(front, (1 - x) / 2 * 18, 18 + (1 - z) / 2 * 12)
    note = top & (front | side) & (np.abs(x) < 0.80) & front | top & side
    badge = np.sqrt((x - 1) ** 2 + (2 * up - 2) ** 2 + (z - 1) ** 2)
    column = (at.post | at.corner)
    return {"hero": Hero("voice", 280, 1400), "score": Score(), "x": x, "up": up,
            "right": (x > 0), "near": np.where(z > 0, 1.0, 0.55).astype(np.float32),
            "column": column.astype(np.float32), "front": front.astype(np.float32),
            "bar": np.clip(bar, 0, BARS - 1).astype(int), "in_bar": np.abs(bar % 1 - 0.5).astype(np.float32),
            "note": note.astype(np.float32), "badge": badge.astype(np.float32),
            "dots_at": (front & top & (np.abs(x) < 0.8)).astype(np.float32),
            "foot": ((up < 0.12) & (front | side) & (np.abs(x) < 0.8) | (up < 0.12) & side).astype(np.float32),
            "ring": np.hypot(x, 2 * up - 1).astype(np.float32), "face": np.where(front, 1.0, 0.4 * (z < -0.78)).astype(np.float32),
            "said": [], "length": 0.0, "scroll": 0.0, "voice": np.zeros(BARS, np.float32), "tick": 0.0, "peak": 0.0,
            "sent": [], "rings": [], "reply": 99.0, "typing": 0.0, "unread": 0.0, "turn": 0, "clock": 0.0}


def say(st, side, size, both=False):
    """side is 1 for mine, on the right, and 0 for theirs."""
    st["said"] = st["said"][-15:] + [(st["length"], size, 2 if both else side)]
    st["length"] += size + GAP
    st["sent"] = st["sent"][-2:] + [[0.0, side]]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st.update(said=[], sent=[], rings=[], reply=99.0, unread=0.0)
        st["voice"][:] = 0
    alive = min(1.0, 3 * f.energy)
    busy = s.drive * alive if s.drive > 0.4 else 0.0
    answered = s.drops > 0 or s.storm > 0.5
    waiting = s.togo < 4 and s.since > 8
    hold = 0.2 + 0.8 * s.togo / 4 if waiting else 1.0
    scene = s.scene % 4 if answered else 0
    x, up, near = st["x"], st["up"], st["near"]
    lilac, lime, grey, badge = (np.zeros_like(x) for _ in range(4))
    st["clock"] += beats
    st["reply"] += beats

    # --- who says what ---
    sizes = (0.13, 0.24, 0.16, 0.34, 0.12, 0.20)
    if s.drop:
        st.update(reply=0.0, unread=0.0, turn=0)
        say(st, 0, 0.62, both=True)
        st["length"] += 0.55                     # and the shove
    elif alive > 0.1 and not waiting:
        loud = 1.7 if scene == 3 else 1.0        # all in capitals
        size = sizes[st["turn"] % 6] * loud
        if busy and answered:
            if ear.kick:
                say(st, 1, size)
                st["turn"] += 1
            elif ear.snap:
                say(st, 0, size)
                st["turn"] += 1
        elif ear.beat and (busy or ear.beats % 4 == 0) or h.note and not busy and st["clock"] > 2:
            if not busy or ear.beats % 2 == 0:
                say(st, 1, size)
                st["turn"] += 1
                st["unread"] = min(1.0, st["unread"] + 0.045)
                st["clock"] = 0.0
    st["scroll"] += (st["length"] - st["scroll"]) * (1 - np.exp(-dt / (0.16 * s.span)))

    # --- the chat, on the posts ---
    if st["said"]:
        begin = np.array([m[0] for m in st["said"]])
        size = np.array([m[1] for m in st["said"]])
        who = np.array([m[2] for m in st["said"]])
        spot = st["scroll"] - up                 # how far down the page each light is
        k = np.clip(np.searchsorted(begin, spot, side="right") - 1, 0, len(begin) - 1)
        inside = (spot >= begin[k]) & (spot < begin[k] + size[k])
        author = who[k]
        newest = 0.55 + 0.45 * (k == len(begin) - 1)
        shown = inside * st["column"] * near * newest * ((0.55 + 0.45 * busy) * alive * hold)
        lilac += shown * (author == 1) * st["right"]
        lime += shown * ((author == 0) & ~st["right"] | (author == 2))
        if s.drops >= 2 and busy:                # the second time everybody is talking
            lime += shown * (author == 1) * ~st["right"] * 0.8
            lilac += shown * (author == 0) * st["right"] * 0.8

    # --- each one is swiped along the floor to its post ---
    for one in st["sent"]:
        one[0] += beats
        way = 1 if one[1] else -1
        spot = way * (-0.25 + 1.5 * min(1.0, one[0] / 0.55))
        block = np.clip(4 - np.abs(x - spot) * 12, 0, 1) * st["foot"] * (np.exp(-max(0.0, one[0] - 0.4) / 0.3) * hold * alive)
        if one[1]:
            lilac += block
        else:
            lime += block

    # --- the voice note: a bar for every quarter beat, as fat as it was loud ---
    st["peak"] = max(st["peak"], h.level)
    st["tick"] += beats
    if st["tick"] >= 0.25:
        st["voice"][1:] = st["voice"][:-1].copy()
        st["voice"][0], st["tick"], st["peak"] = st["peak"], st["tick"] % 0.25, 0.0
    typing = not busy or not answered
    loud = st["voice"][st["bar"]]
    bars = (st["in_bar"] < 0.10 + 0.32 * loud) * (loud > 0.12) * st["note"] * (0.35 + 0.65 * loud)
    bars = bars * (alive * hold * (1.0 if busy and answered else 0.0))
    lime += bars * (st["bar"] >= 9)          # they pick it up halfway along
    lilac += bars * (st["bar"] < 9)

    # --- three grey dots: typing, stopped, typing, stopped ---
    phase = ear.beats % 16 if busy else (st["clock"] + ear.beats) % 16
    on = typing and (phase < 7 or 9 <= phase < 13) or waiting
    st["typing"] += ((1.0 if on else 0.0) - st["typing"]) * (1 - np.exp(-dt / 0.07))
    if st["typing"] > 0.02:
        pulse = f.t / s.span
        for i in range(3):
            lift = max(0.0, np.sin(2 * np.pi * (pulse / 2 - i / 6))) ** 2
            size = 0.085 + 0.045 * lift
            dot = np.clip((size - np.abs(x - 0.42 * (i - 1))) * 40, 0, 1) * st["dots_at"]
            grey += dot * ((0.30 + 0.75 * lift) * st["typing"] * alive)

    # --- the badge, one bigger for each message nobody answered ---
    if st["unread"] > 0.02:
        r = 0.10 + 0.55 * st["unread"] + 0.05 * ear.thump
        spot = np.clip((r - st["badge"]) * 25, 0, 1)
        keep = 1 - spot
        lilac *= keep
        grey *= keep
        badge += spot * (0.9 * alive * hold)

    # --- a call: it rings outward from the middle of the front ---
    if busy and scene == 2 and ear.beat and not waiting:
        st["rings"] = st["rings"][-2:] + [[0.0, ear.beats % 2]]
    for one in st["rings"]:
        one[0] += beats
        ring = np.clip(2 - np.abs(st["ring"] - 0.85 - 0.42 * one[0]) * 16, 0, 1) * st["face"]
        ring = ring * (np.exp(-one[0] / 1.2) * busy * hold)
        if one[1]:
            lime += ring
        else:
            lilac += ring
    st["rings"] = [v for v in st["rings"] if v[0] < 2]

    # --- the reply lands ---
    if st["reply"] < 10:
        age = st["reply"]
        nose = -1.15 + 2.5 * min(1.0, age / 0.7) ** 0.7
        tail = -1.15 + 2.6 * np.clip((age - 2.0) / 6, 0, 1)      # it takes its time to leave
        slab = np.clip((nose - x) * 14, 0, 1) * np.clip((x - tail) * 14, 0, 1)
        if s.drops >= 2:                                         # from both sides
            wide = 1.15 - 1.25 * min(1.0, age / 0.7) ** 0.7
            slab = np.clip((np.abs(x) - wide) * 14, 0, 1) * np.clip((1.15 - (tail + 1.15) * 0.5 - np.abs(x)) * 14, 0, 1)
        slab = slab * (up > 0.12) * st["front"] + 0.6 * slab * (up > 0.88) * (1 - st["front"])
        slab = slab * np.exp(-age / 9)
        lilac *= 1 - np.clip(slab, 0, 1)
        lime = np.maximum(lime, slab * 0.95)

    lilac = np.minimum(lilac, 1) * (1 - np.clip(1.5 * lime, 0, 1))      # never mixed to white
    rgb += np.stack((lilac, np.minimum(lime, 1), badge), 1) @ np.stack((c["lilac"], c["lime"], c["badge"])) * s.light
    rgb += c["grey"] * (grey * max(s.light, s.hero_light))[:, None]
