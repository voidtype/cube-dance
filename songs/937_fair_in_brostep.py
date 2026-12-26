"""A tug of war in the mud.

One thick hemp rope lies along the top of the front with a red rag at its middle. Every growl of the
bass drags it a hand's width left, then right, and its strands roll as it goes. The two front posts
are the teams, digging in: they strain up a notch on each kick while mud creeps along the floor.

At the drop it snaps. Both halves whip back down their posts and clods of mud fly. Then the war is
on: ropes keep snapping down the posts, then the whole front is one rope hauled round in jerks,
then the teams shove a front line back and forth across the frame, then every post is wrung like a
wet rope. The snare is always a splash of mud from the floor.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "All Is Fair in Love and Brostep (with Ragga Twins)", "artist": "Skrillex, Ragga Twins",
        "bpm": 140.0, "seconds": 249}
SWATCHES = {"hemp": "#ffb43c", "rag": "#ff1408", "mud": "#8a3a08", "team": "#9ad600", "spark": "#fff0c8"}
CLODS = 26


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    side = np.abs(x) >= np.abs(y)
    # Distance along the rope from the middle of the top: 0 at the rag, 1 in the top corners, 3 at the feet
    down = np.where(side, 2 - y, np.where(y > 0, np.abs(x), 4 - np.abs(x))).astype(np.float32)
    lap = np.where(x < 0, -down, down).astype(np.float32)
    # strands wind round the beam, so they slant on every face
    wind = (0.9 * (x * np.where(side, 1, 0) + y * np.where(side, 0, 1)) * 3.3 + z * 1.6).astype(np.float32)
    return {
        "bass": Hero("bass", 45, 300), "score": Score(), "at": at, "x": x, "y": y, "z": z, "down": down, "lap": lap,
        "wind": wind, "near": np.where(z > 0.7, 1.0, np.where(z > -0.7, 0.8, 0.5)).astype(np.float32),
        "front": np.flatnonzero(z > 0.7), "is_front": z > 0.7, "side": side,
        "pull": 0.0, "to": 0.0, "way": 1, "roll": 0.0, "kick": 0.0, "snap": 0.0, "heave": 0.0, "sure": 0.0,
        "whip": 9.0, "haul": 0.0, "haul_to": 0.0, "line": 0.0, "clod": np.zeros((CLODS, 5), np.float32), "next": 0,
        "dice": cube.rng.random((97, 3)).astype(np.float32), "thrown": 0, "grain": at.grain,
    }


def throw(st, count, x, y, hard):
    for _ in range(count):
        a, b, d = st["dice"][st["thrown"] % 97]
        st["thrown"] += 1
        st["next"] = (st["next"] + 1) % CLODS
        st["clod"][st["next"]] = (x + 0.5 * (a - 0.5), y, 1.6 * (a - 0.5) * hard, (0.9 + 1.3 * b) * hard, 0.07 + 0.07 * d)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["bass"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["clod"][:] = 0
        st["whip"] = 9.0
    way = 0 if f.freeze else -1 if f.reverse else 1
    x, y, down, lap, near = st["x"], st["y"], st["down"], st["lap"], st["near"]
    alive = min(1.0, 3 * f.energy)
    song = f.track if f.track and f.track.phrase else None
    sure = bool(s.drops and song and song.phrase.kind == "chorus" and f.energy > 0.2)
    st["sure"] += (sure - st["sure"]) * (1 - float(np.exp(-beats / 0.3)))
    war = max(float(np.clip((s.storm - 0.6) / 0.25, 0, 1)), min(1.0, 1.02 * st["sure"]))
    scene = (s.scene + 2 * (s.drops >= 2) * (s.scene > 0)) % 4
    fell = float(np.exp(-beats / 0.45))
    st["kick"] = max(st["kick"] * fell, float(ear.kick or ear.beat) * s.drive)
    st["snap"] = max(st["snap"] * fell, float(ear.snap))

    # each growl is a heave, left then right
    if h.note:
        st["way"] = -st["way"]
        st["to"] = 0.20 * st["way"] * (1 + 0.8 * war)
        st["haul_to"] += 0.55 * st["way"]
        st["heave"] = 1.0
    st["heave"] *= float(np.exp(-beats / 0.6))
    quick = 1 - float(np.exp(-beats / 0.16))
    before = st["pull"]
    st["pull"] += way * (st["to"] * (0.55 + 0.45 * h.level) - st["pull"]) * quick
    st["haul"] += way * (st["haul_to"] - st["haul"]) * quick
    st["roll"] += (st["pull"] - before) * 9 + way * beats * (0.08 + 0.7 * h.level)
    pull = float(st["pull"])

    def strands(turn, gap=0.30):
        """The lay of the rope: fat strands with dark between them."""
        return np.where(((st["wind"] + float(turn)) % 1.0) > gap, 1.0, 0.10).astype(np.float32)

    hemp = np.zeros_like(x)
    red = np.zeros_like(x)
    team = np.zeros_like(x)
    mud = np.zeros_like(x)
    white = np.zeros_like(x)

    if war < 0.99:
        calm = 1 - war
        taut = float(np.clip(1 - s.togo / 16, 0, 1))
        top = st["is_front"] & (down < 1.0)
        hemp += top * strands(st["roll"]) * float(calm * (0.62 + 0.38 * st["heave"]))
        red += (st["is_front"] & (np.abs(lap - pull) < 0.13 + 0.03 * st["heave"])) * float(calm)
        # the teams: notches up each front post, higher on the side that's winning
        for sign in (-1, 1):
            won = float(np.clip(0.5 + sign * pull * 2.0, 0, 1))
            tall = -1 + 1.7 * (0.30 + 0.35 * won + 0.25 * st["kick"]) * (1 - 0.7 * taut)
            post = st["side"] & (x * sign > 0) & (y < tall) & (((y * 4) % 1.0) > 0.25)
            hemp += post * float(calm * (0.35 + 0.35 * st["kick"])) * near
        mud += (y < -0.75) * (np.abs(x) > 1 - 0.95 * ear.rumble) * float(calm * 0.8 * (1 - taut)) * near

    if war > 0.01:
        if s.drop or scene == 0 and ear.beat and ear.beats % 2 == 0 and st["whip"] > 1.2:
            st["whip"] = 0.0
            throw(st, 9 if s.drop else 5, 0.0, 0.9, 1.5 if s.drop else 1.1)
        st["whip"] += beats
        if scene == 0:
            # Snapped at the rag. The loose ends fly down the posts and lash as they go.
            end = 3.4 * float(np.clip(st["whip"] / 1.3, 0, 1)) ** 1.4
            lash = 0.12 * np.sin(6 * (down - end) + float(st["whip"]) * 9) * st["z"]
            tail = down - end + lash
            on = (tail > 0) & (tail < 1.7)
            hemp += on * strands(st["roll"] + st["whip"] * 1.2, 0.24) * near * float(war * (0.65 + 0.35 * h.level))
            red += (np.abs(tail) < 0.15) * near * float(war)
            # a new rope is pulled tight before the next one breaks
            fresh = (down < float(np.clip((st["whip"] - 1.2) * 2.2, 0, 1.0))) & st["is_front"]
            hemp = np.maximum(hemp, fresh * strands(st["roll"]) * float(war))
        elif scene == 1:
            # The whole front is one rope, hauled round in jerks: long lengths of it with rags between
            place = (lap + float(st["haul"])) % 2.0
            length = 0.62 + 0.24 * float(st["heave"])
            hemp += (place < 2 * length * 0.72) * strands(st["roll"], 0.22) * near * float(war * (0.6 + 0.4 * st["heave"]))
            red += (np.abs(place - 1.72) < 0.13 + 0.05 * float(st["kick"])) * near * float(war)
        elif scene == 2:
            # The front line. One side hemp, the other green, shoved across by every growl
            goal = 0.62 * st["way"] * (0.3 + 0.7 * h.level)
            st["line"] += way * (goal - st["line"]) * (1 - float(np.exp(-beats / 0.25)))
            gap = x - float(st["line"]) + 0.16 * np.sin(5 * y + 3 * st["z"])
            ranks = ((np.abs(gap) * 3.2 - float(0.5 * st["kick"])) % 1.0) < 0.62
            march = ((y * 2.6 + float(st["roll"])) % 1.0) < 0.62
            body = np.where(st["side"], march, ranks) * near * float(war * (0.55 + 0.45 * st["kick"]))
            hemp += body * (gap < -0.1)
            team += body * (gap > 0.1)
            red += (np.abs(gap) < 0.10) * near * float(war)
        else:
            # Wrung out: every post a wet rope, twisted opposite ways top and bottom
            turn = float(st["roll"]) * 1.6
            twist = (y * 2.2 + 0.55 * x * np.sign(y) + 0.35 * st["z"] - turn * np.sign(x)) % 1.0
            wring = st["side"] & (twist < 0.34 + 0.22 * float(h.level))
            hemp += wring * near * float(war * (0.65 + 0.35 * st["kick"]))
            red += (st["side"] & (np.abs(y - 0.8 * float(np.sin(st["haul"] * 2.5))) < 0.12)) * near * float(war)
            squeeze = ~st["side"] & (np.abs(x) < 0.25 + 0.65 * float(st["heave"])) & st["is_front"]
            hemp += squeeze * strands(st["roll"]) * float(war * (0.25 + 0.75 * st["heave"]))

    # --- mud: a splash on every snare, and clods that fly and fall --------------------------------
    if ear.snap and s.drive > 0.3:
        throw(st, 4, 0.75 * (1 if st["thrown"] % 8 < 4 else -1), -0.9, 1.25)
    splash = float(st["snap"] * (0.35 + 0.65 * war) * s.drive)
    if splash > 0.03:
        ragged = -0.98 + 0.62 * splash * (0.55 + 0.45 * np.sin(9 * x + 4 * st["z"] + st["thrown"]))
        mud = np.maximum(mud, (y < ragged) * near * (0.5 + 0.7 * splash))
    p = st["clod"]
    p[:, 0] += p[:, 2] * beats
    p[:, 1] += p[:, 3] * beats
    p[:, 3] -= 1.7 * beats
    live = p[(p[:, 4] > 0) & (p[:, 1] > -1.1)]
    if len(live):
        i = st["front"]
        fx, fy, side = x[i][:, None], y[i][:, None], st["side"][i][:, None]
        # seen on the post on its own side, and on the rails as it passes them
        off = np.abs(fy - live[:, 1]) + np.where(side, 2.0 * (fx * live[:, 0] < 0), np.abs(fx - live[:, 0]))
        hit = np.clip((live[:, 4] * 1.4 - off) * 25, 0, 1).max(axis=1)
        mud[i] = np.maximum(mud[i], hit * 1.15)
        hemp[i] *= 1 - 0.9 * np.minimum(hit, 1)

    red = np.minimum(red, 1.0)
    keep = (1 - red) * float(alive)
    rgb += c["hemp"] * (np.minimum(hemp, 1.1) * keep)[:, None]
    if war > 0.01 and scene == 2:
        rgb += c["team"] * (team * keep)[:, None]
    rgb += c["mud"] * (mud * keep)[:, None]
    rgb *= max(s.light, 0.35 * s.hero_light) if war < 0.5 else 1.0
    # the rag goes on last, and stays when the rest has faded
    glow = float(alive * (s.hero_light if war < 0.5 else 1.0) * (0.75 + 0.4 * st["heave"]))
    rgb += c["rag"] * (red * glow)[:, None]
    if s.since < 0.8:   # the crack as it parts
        crack = np.clip(1.5 - np.abs(down - 4 * s.since) * 7, 0, 1) * st["is_front"] * float(1 - s.since / 0.8)
        rgb += c["spark"] * crack[:, None]
