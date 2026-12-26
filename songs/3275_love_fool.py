"""A jester's cap with somebody lovesick under it. Two fat horns flop from the middle of the front top
rail out to the corners and down the front posts, a gold bell on each tip, and a third hangs down the
back. The head turns on every beat and the horns swing after it, always late. Tomato, peacock and
mustard swap places every eight bars. Along the floor in front is the fool's mouth, a rose-pink grin
that opens with every word sung. When the song sighs one horn droops right over the eyes.

At the drop the bells fly off their stitches and bounce down the posts, while the bald cap spins round
above them trying to look dignified. Later scenes dress the posts in harlequin check that swaps on
the beat, or whip both horns down to the floor together. The second drop spins the other way, with
twice the bells.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Love Foolosophy - Radio Edit", "artist": "Jamiroquai/Beverley Knight", "bpm": 129.28, "seconds": 225}
SWATCHES = {"tomato": "#ff2a12", "peacock": "#00a0a8", "mustard": "#e8a000", "bell": "#ffc23a", "rose": "#ff4f8e"}
INKS = ("tomato", "peacock", "mustard", "bell", "rose")


def setup(cube):
    g = Place(cube)
    F = np.float32
    front = g.z > 0.72
    ax = np.abs(g.x)
    # How far along a horn every light is: 0 mid-roof, 1 at the corner, 3 at the foot of the post, 4 mid-floor
    along = np.where((g.y < -0.72) & (ax < 0.8), 4 - ax, ax + 1 - g.y)
    back = np.where(g.y > 0.72, 0.9 - g.z, 1.9 + 1 - g.y)  # the third horn: over the side rails and down behind
    return {
        "voice": Hero("voice", 300, 1300), "score": Score(), "x": g.x.astype(F), "y": g.y.astype(F), "ax": ax.astype(F),
        "front": front.astype(F), "left": (front & (g.x < 0)).astype(F), "right": (front & (g.x >= 0)).astype(F),
        "behind": (~front & ((g.y > -0.72) & (g.post | (g.y > 0.72)))).astype(F),
        "along": along.astype(F), "hang": back.astype(F), "around": g.around.astype(F),
        "top": (g.y > 0.72).astype(F), "floor": (front & (g.y < -0.72)).astype(F), "legs": (ax > 0.72).astype(F),
        "check": (np.floor((g.y + 1) * 3) + (g.x > 0) + (g.z > 0)).astype(int) % 2, "grain": g.grain.astype(F),
        "p": 0.0, "v": 0.0, "q": 0.0, "w": 0.0, "turn": 1, "spin": 0.0, "kick": 0.0, "jingle": 0.0, "mouth": 0.2, "loose": 99.0,
        "sigh": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    voice = st["voice"]
    s = st["score"].follow(f, voice)
    ear, beats = s.ear, dt / s.span
    along, front = st["along"], st["front"]
    if f.discontinuity:
        st.update(p=0.0, v=0.0, q=0.0, w=0.0, loose=99.0)
    alive = float(min(1.0, 3 * f.energy))
    on, storm = float(s.drive), float(s.storm)
    near = float(np.clip(1 - s.togo / 8, 0, 1)) if s.togo < 90 else 0.0
    scene, turned = s.scene % 4, s.drops % 2
    st["kick"] = 1.0 if ear.beat else float(st["kick"] * np.exp(-beats / 0.40))
    st["jingle"] = 1.0 if ear.snap else float(st["jingle"] * np.exp(-beats / 0.30))
    ease = 1 - float(np.exp(-beats / 1.5))
    st["sigh"] += (max(1 - on, near) - st["sigh"]) * ease
    sigh = float(st["sigh"])

    # The head turns with the beat. The horns are on springs, so they get there late and overshoot.
    if ear.beat:
        st["turn"] = -st["turn"]
        st["w"] += 2.2 * on * (0.5 + 0.5 * storm)
    push = st["turn"] * (0.35 + 0.65 * on)
    for _ in range(3):  # small steps keep the springs steady at any frame rate
        d = min(beats, 0.5) / 3
        st["v"] += (9.0 * (push - st["p"]) - 1.7 * st["v"]) * d
        st["p"] += st["v"] * d
        st["w"] += (-14.0 * st["q"] - 3.2 * st["w"]) * d
        st["q"] += st["w"] * d
    sway, whip = float(np.clip(st["p"], -1.5, 1.5)), float(np.clip(st["q"], -0.6, 0.8))

    ink = np.zeros((len(INKS), len(along)), np.float32)
    k = (s.scene + s.drops) % 3
    left, right, third = k, (k + 2) % 3, (k + 1) % 3
    if s.drop:
        st["loose"] = 0.0
    st["loose"] += beats
    bald = st["loose"] < 24
    gold = np.zeros(len(along), np.float32)

    checked = not bald and scene == 2 and on > 0.5
    if bald:
        # The cap spins, three fat colours round the roof with a dark seam between
        grow = min(1.0, st["loose"] / 0.5)
        st["spin"] += (1 if turned else -1) * beats * (0.10 + 0.05 * st["kick"])
        part = np.mod(st["around"] + float(st["spin"]) + 0.06 * st["y"] * (1 if turned else -1), 1.0) * 3
        which, edge = part.astype(int) % 3, np.mod(part, 1.0)
        brim = float(0.72 - 0.75 * st["kick"] * on - 0.10 * np.sin(st["loose"] * np.pi / 2))
        cap = np.clip((st["y"] - brim) * 12, 0, 1) * (edge < 0.86) * (0.28 + 0.87 * front)
        for j in range(3):
            ink[j] += cap * (which == j) * float(0.95 * grow)
        # The bells, bouncing lower every time, then thrown up again
        for j in range(4 if s.drops > 1 else 2):
            t = (st["loose"] + (j // 2) * 1.0) % 8
            hop = abs(float(np.cos(np.pi * t / 2))) * float(np.exp(-t / 7))
            side = st["left"] if j % 2 == 0 else st["right"]
            at = -0.80 + 1.7 * hop
            gold = np.maximum(gold, np.clip((0.23 - np.abs(st["y"] - at)) * 14, 0, 1) * side * st["legs"])
        # each landing rolls along the floor
        roll = float(np.mod(st["loose"] + 1, 2.0))
        gold = np.maximum(gold, np.clip((0.16 - np.abs(st["ax"] - 1 + 0.55 * roll)) * 14, 0, 1) * st["floor"] * max(0.0, 1 - roll / 1.6))
    else:
        together = scene == 3 and on > 0.5
        reach = 1.75 + 0.55 * storm - 0.35 * sigh
        long = reach + 0.75 * whip * 1.6 + (0.0 if together else 0.62 * sway)
        short = reach + 0.75 * whip * 1.6 - (0.0 if together else 0.62 * sway)
        long += 1.1 * sigh * (1 - on)  # one droops over the eyes, the other gives up
        short -= 0.45 * sigh * (1 - on)
        cloth = np.where(np.mod(along * 2.2 - 0.25 * sway, 1.0) < 0.62, 1.0, 0.13).astype(np.float32)
        power = float(0.50 + 0.25 * st["kick"] * on + 0.20 * storm - 0.25 * near)
        for tip, side, j in ((long, st["left"], left), (short, st["right"], right)):
            tip = float(np.clip(tip, 0.7, 3.9))
            if checked:
                tip = 1.05
            ink[j] += np.clip((tip - along) * 14, 0, 1) * side * cloth * power
            gold = np.maximum(gold, np.clip((0.21 - np.abs(along - tip - 0.20)) * 14, 0, 1) * side * (0.0 if checked else 1.0))
        tail = float(1.9 + 0.7 * whip + 0.5 * sway * on)
        ink[third] += np.clip((tail - st["hang"]) * 14, 0, 1) * st["behind"] * float(power * (0.12 + 0.38 * on * storm))
        if checked:  # harlequin tights: the check changes over on every beat
            flip = st["check"] ^ (ear.beats % 2)
            hop = st["legs"] * (0.10 + 0.90 * front) * (st["top"] == 0)
            ink[left] += hop * (flip == 0) * float(0.55 + 0.45 * st["kick"])
            ink[right] += hop * (flip == 1) * float(0.40 + 0.30 * st["kick"])
            for side in ("left", "right"):  # bells on the shoes, going up on each kick
                gold = np.maximum(gold, np.clip((0.17 - np.abs(st["y"] + 0.86 - 1.5 * max(whip, 0))) * 14, 0, 1) * st[side] * st["legs"])

    # The snare shakes a jingle of small gold sparks loose along the roof
    if st["jingle"] > 0.04:
        sparks = np.mod(st["grain"] + ear.beats * 0.381, 1.0) < 0.22
        ink[3] += sparks * st["top"] * (0.2 + 0.8 * front) * float(st["jingle"] * (0.3 + 0.5 * on))

    # The mouth, on the beat of the words. It smiles up the posts when it's really singing.
    st["mouth"] += ((0.16 + 0.74 * voice.level + 0.35 * voice.held) - st["mouth"]) * (1 - float(np.exp(-dt / 0.06)))
    wide = float(st["mouth"])
    grin = 4 - along  # 0 mid-floor, 1 at the foot of the post, and on up
    lips = np.clip((wide - grin) * 12, 0, 1) * front * ((st["floor"] > 0) | (st["legs"] > 0) & (st["y"] < 0))
    gap = 1 - 0.75 * np.clip((0.35 * wide - grin) * 12, 0, 1) * (voice.level > 0.5)
    ink *= np.clip(1 - 0.9 * lips, 0, 1)
    ink *= float((1 - 0.22 * voice.shine) * s.light * (1 - 0.35 * near))
    ink[4] += lips * gap * float((0.50 + 0.50 * voice.level) * s.hero_light)

    # Bells over everything
    ink *= np.clip(1 - gold, 0, 1)
    ink[3] += gold * float((0.80 + 0.30 * st["kick"]) * (1 - 0.35 * near) * (0.25 + 0.75 * s.light))
    ink *= alive
    rgb += ink.T @ np.stack([c[n] for n in INKS]).astype(np.float32)
