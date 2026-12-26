"""A flat-bed knitting machine with one rule: left to right. A cream block of a carriage zips along the top front edge,
clacks against the end stop and slips back unlit, and every pass hangs one more row of bottle-green loops down the
front posts, so the whole cloth steps down a notch. The stabs choose the yarn: a cream check or a mustard stripe
wherever one was heard, so the cloth is a record of the last few bars. Each kick tugs it from below.

In the breakdown a stitch drops, and a run goes down one front post and then the other, leaving bare rungs. It's knitted
again, faster and faster, and pulled off the needles just before the drop. Then a second carriage starts on the back,
the opposite way in mustard, and the two cloths fall down the frame until they meet along the floor. Every eight bars
the pattern card changes: stripes, argyle, then a cable that twists."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Left to Right", "artist": "Mat Zo", "bpm": 128, "seconds": 344}
SWATCHES = {"bottle": "#00963c", "deep": "#004d2c", "cream": "#ffe6b0", "mustard": "#ffa400", "rust": "#c84a00"}
ROWS = 9  # to the height of the cube


def setup(cube):
    at = Place(cube)
    down = np.clip((1 - at.y) / 2, 0, 1)
    side = np.abs(at.z) < 0.78
    floor = side & (at.y < -0.8)
    down = np.where(floor, 1 + (0.8 - np.abs(at.z)) * 0.5, down)  # on along the floor to the middle
    bed = (at.y > 0.80) & (np.abs(at.z) > 0.80)
    # Loops hang a little lower in the middle, so a row has a scalloped edge
    scallop = 0.16 * np.abs(np.sin(9 * at.x + 9 * at.z))
    return {
        "hero": Hero("stab"), "score": Score(), "at": at, "down": (down * ROWS + scallop).astype(np.float32),
        "hang": (~(side & (at.y > 0.8)) & ~(bed & (np.abs(at.x) < 0.8))), "front": at.z > 0, "bed": bed,
        "feed": side & (at.y > 0.8), "stitch": (at.x * 7.5) % 1.0 < 0.62,
        "check": np.floor(at.x * 4.0 + 0.5) % 2 == 0, "hem": (at.y < -0.8) & (np.abs(at.z) > 0.8),
        "turn": at.around * 8, "stop": (np.linalg.norm(cube.xyz - cube.corner_xyz[7], axis=1) < 0.45),
        "stop2": (np.linalg.norm(cube.xyz - cube.corner_xyz[2], axis=1) < 0.45),
        "clock": 0.0, "passes": 0, "slide": 1.0, "long": 2.0, "tug": 0.0, "clack": 0.0, "clacked": False,
        "kinds": np.zeros(64, int), "next": 0, "run": 0.0, "loud": 0.0, "was": False, "glint": 9.0, "yarn": 0.0, "fresh": 0.0,
    }


def _carriage(rgb, s, c, where, face, yarn, gain):
    """The cream block, the stitches it leaves behind it, and its shadow on the floor rail."""
    at = s["at"]
    here = np.abs(at.x - where) < 0.20
    behind = (at.x < where) if face is s["front"] else (at.x > where)
    rgb += yarn * (s["bed"] * face * behind * s["stitch"] * (0.75 * gain))[:, None]
    rgb[s["bed"] & face & here] = c["cream"] * gain
    rgb += c["cream"] * (s["hem"] * face * here * (0.45 * gain))[:, None]


def render(f, rgb):
    s, c, at = f.state, f.colour, f.state["at"]
    stab = s["hero"]
    song = s["score"].follow(f, stab)
    ear, beats = song.ear, f.dt / song.span
    if f.discontinuity:
        s.update(clock=0.0, slide=1.0, long=2.0, tug=0.0, clack=0.0, clacked=False, next=0, run=0.0, loud=0.0, was=False, glint=9.0, fresh=0.0)
    alive = min(1.0, 3 * f.energy)
    intro = f.track is not None and f.track.phrase is not None and f.track.phrase.kind == "intro"
    on = song.since < 20 or song.drive > 0.5 and not intro
    if on != s["was"]:
        s.update(was=on, run=0.0)
    s["loud"] += (on - s["loud"]) * (1 - np.exp(-beats / (0.05 if on else 2.0)))
    loud = s["loud"]
    if song.drop:
        s.update(long=1.0, clock=9.0, fresh=1.0)
    scene = song.scene % 3 if song.drops % 2 else (song.scene + 1) % 3
    s["fresh"] *= np.exp(-beats / 2.5)
    s["clack"] *= np.exp(-beats / 0.35)
    s["tug"] = 1.0 if ear.kick else s["tug"] * np.exp(-beats / 0.40)
    s["glint"] += beats
    if stab.note:
        s["next"] = 1 if stab.pitch > 0.45 else 2
        s["glint"] = 0.0

    # --- the machine: one pass, one row ----------------------------------------------------
    knit = song.calm  # beats into the breakdown
    if on:
        every = 1.0
    elif intro or not song.drops:
        every = 2.0
    else:
        every = 4.0 if knit < 40 else 2.0 if knit < 88 else 1.0
    s["clock"] += beats
    if s["clock"] > every - 0.3 and ear.beat or s["clock"] > every + 0.3:
        s["clock"], s["clacked"], s["slide"] = 0.0, False, 0.0
        s["passes"] += 1
        s["kinds"][s["passes"] % 64] = s["next"]
        s["next"] = 0
        s["long"] = min(ROWS * 1.6, s["long"] + 1)
    s["slide"] += (1 - s["slide"]) * (1 - np.exp(-beats / 0.12))
    u = s["clock"] / (0.72 * every)
    where = -1.15 + 2.3 * min(1.0, u) ** 1.3
    if u >= 1 and not s["clacked"]:
        s["clacked"], s["clack"] = True, 1.0
    if song.since < 3:
        s["long"] = max(s["long"], min(ROWS * 1.5, 1 + 7 * song.since))
    room = float(np.clip((song.togo - 0.4) / 8, 0, 1))  # pulled off the needles before a drop
    length = min(s["long"], ROWS * 1.6 * room) if room < 1 else s["long"]

    # --- the cloth ------------------------------------------------------------------------
    place = s["passes"] - 1 + s["slide"] - s["down"] + 0.55 * s["tug"] * (0.3 + 0.7 * loud) * s["down"] / ROWS
    row = np.floor(place)
    part = place - row  # 0 at the bottom of a row, 1 at its top
    kind = s["kinds"][row.astype(int) % 64]
    cloth = s["hang"] & (s["down"] < length) & (s["front"] | (loud > 0.3))
    if on and scene == 1:  # argyle: diamonds of two yarns, stepping down
        lit = (np.floor(place / 2) + np.floor(s["turn"] * 1.0)) % 2 == 0
        lit = np.where(lit, part < 0.86, part < 0.22)
    elif on and scene == 2:  # a cable: two strands that cross on every post and floor rail
        twist = np.sin(np.pi * place / 2.5)
        across = np.where(np.abs(at.x) > 0.8, (np.abs(at.x) - 0.9) * 10, (np.abs(at.z) - 0.4) * 2.5)
        lit = (np.abs(across - twist) < 0.55) | (np.abs(across + twist) < 0.22)
    else:
        lit = part < 0.60 + 0.12 * (kind == 1)
    if not on and song.drops:  # a dropped stitch runs down one post, then the other
        s["run"] += beats
        for turn, post in enumerate((at.x < 0, at.x >= 0)):
            run = np.clip((s["run"] - 4 - 14 * turn) / 14, 0, 1) * 1.1 * ROWS
            if s["run"] < 40 and run > 0:
                bare = post & (s["down"] < run)
                lit = np.where(bare, part < 0.16, lit)
                tip = post & cloth & (np.abs(s["down"] - run) < 0.35) & (run < 1.05 * ROWS)
                rgb += c["cream"] * (tip * 0.9 * alive * song.hero_light)[:, None]
        if 40 <= s["run"] < 40 + beats:  # the ruined piece comes off, and it starts again
            s["long"] = 1.0
    age = np.clip(s["down"] / ROWS, 0, 1.3)
    front = s["front"]
    base = np.where(front[:, None], c["bottle"], c["mustard"] * 0.8)
    other = np.where(front[:, None], c["mustard"], c["rust"])
    tone = np.where((kind == 2)[:, None], other, base)
    tone = np.where(((kind == 1) & s["check"])[:, None], c["cream"], tone)
    if on and scene == 1:
        tone = np.where((part < 0.22)[:, None], c["cream"] * 0.8, tone)
    glint = np.exp(-np.square((s["down"] - 5 * s["glint"]) / 0.9)) * np.exp(-s["glint"] / 1.5)  # a stab runs down the rows
    glow = (0.52 + 0.14 * ear.rumble + 0.28 * s["tug"] * loud - 0.14 * age + 0.25 * s["fresh"]) * np.where(front, 1.0, 0.7)
    rgb += tone * (cloth * lit * glow * alive)[:, None]
    rgb += c["cream"] * (cloth * lit * glint * 0.55 * front * alive)[:, None]
    # the front floor rail is the hem: it steps along with each pass and jumps with the kick
    hem = s["hem"] & ((at.x * 3.5 - 0.5 * (s["passes"] + s["slide"])) % 1.0 < 0.5) & (np.abs(at.x) < 0.8)
    rgb += base * (hem * (length > ROWS * 0.95) * (front | (loud > 0.3)) * (0.35 + 0.45 * s["tug"]) * alive)[:, None]

    # --- the yarn coming in along the top rails, only while a carriage is pulling it ------------
    s["yarn"] += beats * (2.2 if u < 1 else 0.0) / every
    feed = s["feed"] & ((at.z * 1.5 - s["yarn"]) % 1.0 < 0.30)
    rgb += base * (feed * (0.30 + 0.35 * loud) * alive * room)[:, None]
    rgb *= song.light * (1 - 0.25 * s["clack"] * loud)

    # --- the carriages -------------------------------------------------------------------------
    gain = alive * song.hero_light * (0.35 + 0.65 * room)
    if u < 1:
        _carriage(rgb, s, c, where, front, c["bottle"], gain)
        if loud > 0.3:
            _carriage(rgb, s, c, -where, ~front, c["mustard"], 0.8 * gain * loud)
    else:  # the row it just made hangs there while it slips back
        rgb += c["bottle"] * (s["bed"] * front * s["stitch"] * 0.55 * gain)[:, None]
        if loud > 0.3:
            rgb += c["mustard"] * (s["bed"] * ~front * s["stitch"] * 0.4 * gain * loud)[:, None]
    if s["clack"] > 0.03:
        rgb[s["stop"]] = np.maximum(rgb[s["stop"]], c["cream"] * (s["clack"] * gain))
        if loud > 0.3:
            rgb[s["stop2"]] = np.maximum(rgb[s["stop2"]], c["cream"] * (0.7 * s["clack"] * gain))
