"""Warsaw, 1587: a condemned man in a coat of mirrors is sent down to the basilisk in the cellar.

He is a block of jagged silver squares coming down a front post one step at a time. Two sulphur slits
slide along the front floor after him, nearer on every roll of the bass. Each snare is a glance: the edge
it touches burns yellow, goes dead grey and stays stone for a while. The drop is the beast meeting its own
face: yellow runs along the floor, hits silver, fires back over the top, and a scaled bronze-green body
rears up through the frame. Every eight bars it sets to stone from the tail up, cracks and bursts out
again: coiled, then staring, then as two beasts head to head, then torn at by the mirrors.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Basilisk", "artist": "Fred V & Grafix", "bpm": 174, "seconds": 300}
SWATCHES = {"silver": "#dce8ff", "sulphur": "#ffe600", "stone": "#666b78", "scale": "#1fa038", "bronze": "#c08a1c"}

# Edge numbers from Place: 10 front top, 1 front floor, 2 and 0 front posts, 5 and 8 back rails,
# 6 and 4 back posts, 11, 3, 7, 9 sides. Each glance takes a front edge and one behind it.
GLANCES = ((10, 8), (0, 6), (2, 4), (1, 5), (10, 3), (2, 7), (0, 11), (1, 9))


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    along = p[np.arange(cube.n), np.abs(p).argmin(1)]
    tile = np.clip(np.floor((along + 1) * 7.5), 0, 15).astype(int) + 16 * at.edge
    front = at.z > 0.72
    return {
        "hero": Hero("bass"), "score": Score(), "at": at, "along": along, "front": front,
        "jag": cube.rng.random(192).astype(np.float32)[tile], "odd": tile % 2 == 0,
        "left": front & (at.x < -0.72), "right": front & (at.x > 0.72),
        "floor": front & (at.y < -0.72), "roof": front & (at.y > 0.72),
        "stone": np.zeros(12), "burn": np.zeros(12), "turn": 0, "step": 0, "man": 0.85,
        "eyes": 0.5, "clock": 0.0, "crawl": 0.0, "coil": 0.0, "beast": 0.0, "kick": 0.0, "snare": 0.0, "wait": 0.0,
    }


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st["stone"][:] = 0
        st["burn"][:] = 0
        st["beast"] = 0.0
    alive = min(1.0, 4 * f.energy)
    st["clock"] += beats
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.45)
    st["snare"] *= np.exp(-beats / 0.5)
    st["wait"] -= beats
    drive, bass, y, up = s.drive, h.level, at.y, at.up
    to = drive if s.drops else 0.0
    if s.drop:
        st["beast"] = 1.0
        st["stone"][:] = 0
        st["burn"][:] = 0
    st["beast"] += (to - st["beast"]) * (1 - np.exp(-beats / (0.6 if to > st["beast"] else 3)))
    beast = st["beast"]
    hunt = drive * (1 - beast)
    # The last two bars before a drop close down to the man and the eyes
    hush = float(np.clip((s.togo - 1) / 9, 0.0, 1)) if s.togo < 10 else 1.0
    st["crawl"] += beats * (0.35 + 1.5 * bass * drive)
    st["coil"] += beats * (0.03 + 0.09 * drive * (0.4 + bass))

    # Where he is: a step a bar in the quiet, a step a beat once the drums run
    if ear.beat:
        st["step"] += 1
    n = st["step"] if drive > 0.5 else int(st["clock"] / 4)
    st["man"] += ((0.86 - 0.12 * (n % 7)) - st["man"]) * (1 - np.exp(-beats / 0.12))
    man = st["man"]

    # A glance
    if ear.snap and st["wait"] < 0 and drive > 0.4 or drive <= 0.4 and st["wait"] < -7 and h.note:
        st["wait"] = 0.8 if s.opened >= 8 or s.drops else 7.0
        st["snare"] = 1.0
        for e in GLANCES[st["turn"] % 8]:
            st["stone"][e] = st["burn"][e] = 1.0
        st["turn"] += 1
    st["stone"] *= np.exp(-beats / (2.1 if drive > 0.5 else 8))
    st["burn"] *= np.exp(-beats / 0.35)

    since = s.since if s.since < 900 else st["clock"]
    scene, bar8 = int(since // 32) % 4, since % 32
    if scene == 2 and s.drops % 2 == 0:
        scene = 0
    elif scene == 0 and s.drops % 2 == 0:
        scene = 2  # the second drop opens with the beast and its reflection

    # --- stone ---
    held = np.where(st["stone"] > 0.25, 0.4 + 0.6 * st["stone"], 0)
    grey = held[at.edge] * (st["jag"] > 0.42)  # rubble, with dark between the blocks
    rgb += c["stone"] * (grey * (0.85 - (0.3 if scene == 1 else 0.8) * beast) * alive)[:, None]
    rgb += c["sulphur"] * (st["burn"][at.edge] * (1 - (0.2 if scene == 1 else 0.85) * beast) * alive)[:, None]

    # --- the hunt: its tail drags round the cellar, and every kick thumps the floor ---
    if hunt > 0.02:
        arm = np.abs((at.around - st["coil"] * 1.5 + 0.35 * up) % 1.0 - 0.5) * 2
        tail = np.clip((0.15 + 0.20 * bass - arm) * 12, 0, 1) * ((st["along"] * 4 - st["crawl"]) % 1.0)
        rgb += c["scale"] * (tail * hunt * (0.4 + 0.5 * bass))[:, None]
        reach = np.abs(at.x) < 1.25 * (1 - st["kick"]) + 0.25
        rgb += c["bronze"] * ((y < -0.72) * reach * st["kick"] * hunt * 0.8)[:, None]

    # --- the beast ---
    if beast > 0.02:
        rise = np.clip(bar8 / 1.6, 0, 1) * 1.25
        if scene == 2:    # two of them, head to head in the middle of the front
            path = np.abs(at.x) * 0.55 + 0.45 * up + np.where(at.z < 0, 0.5, 0.0)
            arm = np.abs((2 * path - 3 * st["coil"]) % 1.0 - 0.5) * 2
        elif scene == 1:  # reared straight up: ribs going up the frame
            arm = np.abs((2.0 * up + 0.35 * np.abs(at.x) - 3 * st["coil"]) % 1.0 - 0.5) * 2
        else:             # wound round twice
            arm = np.abs((2 * at.around + 1.1 * up - 2 * st["coil"]) % 1.0 - 0.5) * 2
        fat = (0.36 if scene != 3 else 0.28) + 0.13 * bass + 0.07 * st["kick"]
        body = np.clip((fat - arm) * 9, 0, 1) * np.clip((rise - up) * 8, 0, 1)
        scales = 0.10 + 1.05 * ((st["along"] * 4 - st["crawl"]) % 1.0)
        belly = np.clip(1 - arm / 0.12, 0, 1)
        # from the tail up it sets, and then it cracks
        set_ = np.clip((bar8 - 22) / 6, 0, 1) * 1.15
        hard = np.clip((set_ - up) * 10, 0, 1) if bar8 > 22 else np.zeros_like(up)
        whole = st["jag"] > np.clip((bar8 - 28.5) / 3, 0, 1) * 0.8
        glow = body * scales * beast * (0.65 + 0.4 * bass + 0.25 * st["kick"])
        rgb += (c["scale"] + (c["bronze"] - c["scale"]) * belly[:, None]) * (glow * (1 - hard) * 1.15)[:, None]
        rgb += c["stone"] * (body * hard * whole * beast * 0.95)[:, None]
        # its crest: teeth along the roof that stand up on the kick
        crest = (up > 0.86) * st["odd"] * ~at.post
        rgb += c["bronze"] * (crest * beast * st["kick"] * (rise > 1) * 0.9)[:, None]
        if scene == 3:    # the mirrors tear at it
            rgb += c["silver"] * ((st["jag"] > 0.62) * st["snare"] * beast * 0.9)[:, None]

    rgb *= s.light * (0.06 + 0.94 * hush)

    # --- the man in the coat of mirrors, and his reflection once the drums play ---
    coat = np.clip((0.21 - np.abs(up - man)) * 25, 0, 1)
    twinkle = 0.35 + 0.65 * (np.sin(6.283 * (st["jag"] * 5 + st["clock"] * 0.25)) > -0.2) * (0.5 + 0.5 * st["jag"])
    where = st["left"] | st["right"] if drive > 0.5 else (st["left"] if n // 7 % 2 == 0 else st["right"])
    side = coat * where * twinkle * alive * s.hero_light * (1 - 0.5 * beast)
    rgb *= (1 - 0.85 * coat * where * (1 - 0.5 * beast))[:, None]
    rgb += c["silver"] * side[:, None]

    # --- the slits ---
    aim = -0.62 if n // 7 % 2 == 0 else 0.62
    near = 0.35 + 0.65 * bass
    st["eyes"] += (aim * near - st["eyes"]) * (1 - np.exp(-beats / (1.5 - 0.9 * drive)))
    look = 0.0 if beast > 0.5 else st["eyes"]
    apart, wide = (0.42, 0.13 + 0.13 * bass) if beast > 0.5 else (0.20, 0.08 + 0.05 * bass)
    gap = np.abs(np.abs(at.x - look) - apart)
    row = st["roof"] if beast > 0.5 else st["floor"]
    lid = np.clip((wide - gap) * 30, 0, 1) * row
    rgb *= (1 - 0.9 * np.clip((wide + 0.10 - gap) * 20, 0, 1) * row)[:, None]
    rgb += c["sulphur"] * (lid * alive * s.hero_light * (0.6 + 0.4 * bass))[:, None]

    # --- yellow hits silver and comes back down the same line ---
    if s.since < 4 and s.drops:
        go = s.since * 2.2
        out = np.clip((go * 2 - (at.x + 1)) * 6, 0, 1) * (y < -0.72)
        back = np.clip((go - 1) * 2 - (1 - at.x), 0, 1) * (y > 0.72)
        fade = np.exp(-s.since / 1.3)
        rgb += c["sulphur"] * (out * fade)[:, None] + c["silver"] * (back * fade)[:, None]
        rgb += c["silver"] * (st["right"] * np.exp(-abs(s.since - 0.5) / 0.6))[:, None]
