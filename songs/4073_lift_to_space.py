"""A girl's bedroom with a lift to space. A hair of silver runs up the front left post, and her small peach
lamp climbs it. The world is stacked in hard layers, and the camera rides with her: bedroom window panes in
lampshade yellow, street lamps sliding past in orange, slabs of grey cloud, then ink and stars. Each verse
climbs further before it sinks home. Her voice plucks the line. The chorus hauls it taut: the layers drop out
through the floor, pearl hoops ring down the cube one to a beat, and the lamp shoots up both front posts. Eight
bars later she's there: a huge pearl moon on the front face, going through its phases. Late on, the lamp comes
back down with its colour changed to blue.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "To the Moon & Back", "artist": "Savage Garden", "bpm": 104.11, "seconds": 341}
SWATCHES = {"lamp": "#ff8a5c", "room": "#ffc02e", "street": "#ff5a08", "cloud": "#7186a0", "ink": "#101c70",
            "silver": "#c4d4ff", "pearl": "#fff0e4", "blue": "#1f7dff"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front = np.clip((z - 0.62) / 0.08, 0, 1)
    side = np.where(np.abs(x) > np.abs(z), z, x)          # how far along a level edge
    return {
        "hero": Hero("voice", 300, 1100), "score": Score(), "at": at, "front": front, "side": side,
        "near": 0.16 + 0.84 * front, "flank": np.arctan2(y, z),
        "wire": (x < -0.93) & (z > 0.93),                 # the hair of silver
        "left": (x < -0.72) & (z > 0.72), "right": (x > 0.72) & (z > 0.72),
        "flat": np.hypot(x, y), "turn": np.arctan2(y, x), # the front face as a dial
        "star": np.flatnonzero(at.grain > 0.90),
        "alt": 0.0, "fall": 0.0, "beats": 0.0, "clock": 0.0, "pluck": [], "phase": 0.0, "to": 0.0, "hit": 0.0, "tick": 0.0,
        "chorus": 0.0,
    }


def add(rgb, tone, amount):
    on = np.flatnonzero(amount > 0.004)
    if len(on):
        rgb[on] += np.outer(amount[on].astype(np.float32), tone)


def layers(s, c, w, move):
    """The world by height, w: panes, passing street lamps, cloud slabs. Gives three brightnesses."""
    side = s["side"]
    room = (w > -0.35) & (w < 0.62) & (np.abs((side * 1.5 + 0.5) % 1.0 - 0.5) < 0.39)
    street = (w > 0.74) & (w < 1.42) & ((side * 1.25 - move * 0.25) % 1.0 < 0.55)
    puff = 0.14 * np.sin(5 * side + 0.35 * move)
    cloud = (np.abs((w + puff - 1.6) % 0.5 - 0.17) < 0.15) & (w > 1.55) & (w < 2.6)
    return room, street, cloud


def render(f, rgb):
    s, c, h = f.state, f.colour, f.state["hero"]
    m = s["score"].follow(f, h)
    ear, at, dt = m.ear, s["at"], f.dt
    if f.discontinuity:
        s["pluck"].clear()
        s.update(alt=0.0, fall=0.0, beats=0.0, clock=0.0, phase=0.0, to=0.0, hit=0.0, tick=0.0, chorus=0.0)
    step = dt / m.span
    s["clock"] += step
    up, front, near = at.up, s["front"], s["near"]
    alive = min(1.0, 3 * f.energy)
    s["hit"] = 1.0 if ear.beat else s["hit"] * np.exp(-step / 0.45)
    s["tick"] = 1.0 if ear.snap else s["tick"] * np.exp(-step / 0.35)
    hit, tick = s["hit"], s["tick"]
    if m.drop:
        s["clock"], s["fall"], s["phase"], s["to"] = 0.0, 0.0, 0.0, 0.0
    s["chorus"] += ((m.storm > 0.6) - s["chorus"]) * (1 - np.exp(-step / (0.1 if m.storm > 0.6 else 2)))
    wild, calm = s["chorus"], 1 - s["chorus"]
    beat = f.audio.beat if f.audio.bpm else s["clock"] % 1.0
    scene = m.scene % 4 if m.drops else 0
    late = m.drops > 0 and m.scene >= 3 or m.drops > 1

    # --- verses: she climbs, the room falls away, and she sinks home again
    if calm > 0.02:
        s["beats"] += step
        turn, along = divmod(s["beats"] / 32, 1.0)
        peak = min(2.2, 0.8 + 0.5 * turn)
        goal = peak * np.clip(along / 0.8, 0, 1) if along < 0.88 else 0.0
        if m.togo < 5:
            goal = 2.9                                    # only ink left: she stops, listening
        s["alt"] += (goal - s["alt"]) * (1 - np.exp(-step / 1.2))
        w = up * 1.15 + s["alt"] - 0.05 * hit
        room, street, cloud = layers(s, c, w, s["clock"])
        pump = (0.30 + 0.45 * hit * m.drive) * calm * alive
        add(rgb, c["room"], room * near * pump)
        add(rgb, c["street"], street * near * pump * 1.15)
        add(rgb, c["cloud"], cloud * near * pump)
        # The snare: a flash of moonlight on the top front rail, closing in towards the middle
        add(rgb, c["silver"], (up > 0.93) * front * (np.abs(at.x) < 0.15 + 0.85 * tick) * tick * 0.7 * calm)
        # A streetlight swings across the lower front rail with the beat
        swing = 0.75 * np.sin(np.pi * s["clock"] / 2)
        add(rgb, c["lamp"], (up < 0.07) * front * (np.abs(at.x - swing) < 0.2) * 0.8 * calm * alive)

    # --- the chorus: launch, moon, launch, and home in blue
    if wild > 0.02:
        tone = c["blue"] if late and scene == 3 else c["lamp"]
        s["fall"] += step * (0.9 if scene in (0, 2) else 0.35)
        ease = 1 - (1 - beat) ** 2
        if scene != 1:
            home = scene == 3
            # What's left of the world streams down past her
            w = (up * 1.1 + s["fall"]) % 2.9
            room, street, cloud = layers(s, c, w, s["clock"])
            pump = (0.20 + 0.28 * hit) * wild
            if home:
                add(rgb, c["ink"], near * (0.45 + 0.4 * hit) * (np.abs((up * 2 + 0.25 * s["clock"]) % 1 - 0.5) < 0.3) * wild)
            else:
                add(rgb, c["room"], room * near * pump)
                add(rgb, c["street"], street * near * pump)
                add(rgb, c["cloud"], cloud * near * pump)
            # Pearl hoops ring down the frame, two at once
            y0 = 1.08 - 1.2 * ease
            hoop = (np.abs(up - y0) < 0.075) | (np.abs(up - y0 + 0.6) < 0.05) & (scene == 2)
            add(rgb, c["pearl"], hoop * near * (0.95 - 0.35 * beat) * wild)
            # The lamp, clean out of the top. In blue it comes down, two beats to a trip.
            if home:
                head = 1.15 - 1.3 * ((s["clock"] / 2) % 1.0)
                tail = up - head
            else:
                head = -0.1 + 1.6 * ease
                tail = head - up
            comet = np.clip(1 - tail / 0.65, 0, 1) * (tail > 0)
            posts = s["left"] | s["right"]
            add(rgb, tone, comet * posts * 1.3 * wild)
            # The snare throws the light out along the top front rail
            add(rgb, tone, (up > 0.9) * front * (np.abs(at.x) > 1 - 1.0 * tick) * tick * wild)
        else:
            # The moon: a pearl disc filling the front face, cut by a shadow that swings round a notch a beat
            if ear.beat:
                s["to"] += np.pi / 4
            s["phase"] += (s["to"] - s["phase"]) * (1 - np.exp(-step / 0.12))
            a = s["phase"]
            big = 1.18 + 0.12 * hit
            shade = np.hypot(at.x - 0.85 * np.cos(a), at.y - 0.85 * np.sin(a)) < 0.95
            face = (s["flat"] < big) & ~shade
            add(rgb, c["pearl"], face * front * (0.55 + 0.4 * hit) * wild)
            add(rgb, c["ink"], front * ~face * 0.75 * wild)
            # and behind it, sideways, the same crescent passes over the cube's flanks
            flank = np.cos(s["flank"] - a) > 0.72
            add(rgb, c["silver"], flank * (1 - front) * (0.16 + 0.3 * hit) * wild)
            add(rgb, c["lamp"], (np.abs(s["flat"] - 1.42) < 0.11) * front * tick * wild)

    # --- stars, only where the ink is
    high = max(calm * np.clip((s["alt"] - 0.9) / 0.8, 0, 1), wild * 0.7)
    if high > 0.02:
        on = s["star"]
        wink = np.square(np.sin(0.5 * s["clock"] + 40 * at.grain[on]))
        rgb[on] += np.outer(wink * high * 0.6 * alive, c["silver"])
        add(rgb, c["ink"], (up > 0.45) * near * high * calm * 0.55 * alive)
    rgb *= m.light * (1 - 0.25 * h.shine)

    # --- the hero: the silver line, plucked by her voice, and the lamp on it
    glow = m.hero_light * alive
    lamp = (0.12 + 0.72 * min(1.0, s["alt"] / 2.2)) if calm > 0.5 else 0.12
    if h.note:
        s["pluck"] = s["pluck"][-4:] + [[0.0, lamp]]
    line = 0.22 + 0.25 * h.level + 0 * up
    for one in s["pluck"]:
        one[0] += step
        line += np.clip(1 - np.abs(np.abs(up - one[1]) - one[0] * 0.9) / 0.09, 0, 1) * np.exp(-one[0] / 0.8)
    add(rgb, c["silver"], s["wire"] * line * glow)
    if calm > 0.02:
        size = 0.055 + 0.075 * h.level
        gap = np.abs(up - lamp)
        bulb = np.clip(1.6 - gap / size, 0, 1) * s["left"]
        add(rgb, c["lamp"], bulb * 1.4 * calm * glow)
        # She's heard on the far post too, as a listening shadow of the lamp
        add(rgb, c["blue"], np.clip(1.6 - gap / size, 0, 1) * s["right"] * h.level * calm * glow)
    if wild > 0.02:
        # In the chorus the voice opens along the bottom front rail, out from the middle
        wide = (up < 0.08) * front * (np.abs(at.x) < 0.1 + 0.9 * h.level)
        add(rgb, c["silver"], wide * (0.35 + 0.65 * h.level) * wild * glow)
    np.clip(rgb, 0, 1, out=rgb)
