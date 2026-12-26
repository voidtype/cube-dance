"""A detective's desk at night. A torch hunts over the dark frame, and each sung or played note takes a
flash photo of the corner it lands on, which then fades to a sepia print. Red string is pulled tight from
photo to photo, more of it with every act. But it never goes to one corner: the picture is wrong. In the
breakdown light falls through window blinds and somebody's shadow walks past. The first drop strings up the
wrong story (string, instant photos, crossed torches, a tumbling print that later meets a second one). The
bridge is the interrogation: a lamp swings from the ceiling. The second drop is a strip of cold film negative
with its sprocket holes, reeled into the corner nobody looked at, and the torch stays there to the end."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, box, cone, inside, skin, turned

API = 1
CROWD_TURN = 3  # its best side faces the crowd
SONG = {"title": "Cover Story", "artist": "Cyantific/Matrix", "bpm": 174, "seconds": 396}
SWATCHES = {"torch": "#FFB04A", "string": "#FF0A12", "flash": "#FFF2DC", "sepia": "#A8480E",
            "blinds": "#2C50B0", "negative": "#00B8B0"}
KNOBS = {"torch size": Knob(0.42, 0.2, 0.8), "string": Knob(1.0, 0.3, 1.5)}
PADS = {"photo": Pad("fire", "flash"), "the truth": Pad("hold", "negative")}

CULPRIT = 7  # the corner that nothing points at until the second drop
WALK = [3, 1, 0, 4, 5, 1, 3, 2, 0, 4, 6, 2]  # a closed walk past the other seven
AIMS = np.array([0, 5, 2, 4, 3, 1, 6])  # where the torch looks, in turn


def setup(cube):
    at, corners = Place(cube), np.asarray(cube.corner_xyz)
    size = np.abs(cube.xyz).max(axis=0)
    off = np.sort(size - np.abs(cube.xyz), axis=1)
    thin = np.hypot(off[:, 0], off[:, 1]) < 0.10  # the outer line of each truss, thin like string
    legs = []
    for a, b in zip(WALK, WALK[1:] + WALK[:1]):
        pixels, far = cube.route(a, b)
        keep = thin[pixels]
        legs.append((pixels, far.astype(np.float32), np.where(keep, 1.0, 0.0).astype(np.float32)))
    # How far each light is from the culprit, walking along the frame: 0 to 3 edges
    to = np.abs(cube.xyz - corners[CULPRIT]).sum(axis=1) / 2.6
    faces = []
    for axis in range(3):  # the three sides that don't touch the culprit, as instant photos
        on = cube.xyz[:, axis] < -0.95
        a, b = [k for k in range(3) if k != axis]
        rim = np.maximum(np.abs(cube.xyz[:, a]) / size[a], np.abs(cube.xyz[:, b]) / size[b])
        base = cube.xyz[:, 1 if axis != 1 else 2]
        faces.append((on & ((rim > 0.95) | (base < -0.95)), (base / size[1] + 1) / 2))
    # Film: the rails of each truss with sprocket holes punched through it
    along = np.take_along_axis(cube.xyz, np.abs(cube.xyz / size).argmin(axis=1)[:, None], axis=1)[:, 0]
    film = (along / 0.29 % 1 < 0.62).astype(np.float32)
    return {"film": film, "tone": 0.5, "swell": 0.0, "hero": Hero("voice", 300, 1000), "score": Score(), "at": at, "legs": legs, "thin": thin,
            "corners": corners, "to": to.astype(np.float32), "faces": faces, "count": 0,
            "laid": np.zeros(12, np.float32), "glow": np.zeros(12, np.float32), "flash": np.zeros(8, np.float32),
            "print": np.zeros(8, np.float32), "aim": 0, "spot": corners[0].copy(), "clock": 0.0, "leg": 0,
            "tick": 9.0, "turn": 0.0, "snapped": 0.0, "last": 0, "gaze": 0.0}


def beam(xyz, start, end, spread):
    """A torch beam from one point through another, as metres to its side."""
    way = np.subtract(end, start) / np.linalg.norm(np.subtract(end, start))
    p = xyz - np.asarray(start)
    far = p @ way
    return np.where(far > 0, np.sqrt(np.maximum(np.square(p).sum(axis=1) - far * far, 0)) - spread * far, 9.0)


def render(f, rgb):
    st, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    ear, xyz, corners = s.ear, f.cube.xyz, st["corners"]
    if f.discontinuity:
        for name in ("glow", "laid", "flash", "print"):
            st[name][:] = 0
    b = 0.0 if f.freeze else f.dt / s.span
    st["clock"] += b
    st["tick"] += b
    clock, alive = st["clock"], min(1.0, 3 * f.energy)
    truth = s.drops >= 2 or f.pad["the truth"].held
    storm = max(s.storm, float(f.pad["the truth"].held))
    in_drop, scene = storm > 0.6, (int(s.scene) + 2 * max(s.drops - 2, 0)) % 4
    act = int(s.scene) // 4 if in_drop else s.opened // 32  # how far the story has got
    known = s.drops >= 2 and not in_drop  # afterwards everybody looks at the right corner
    quiet = 1 - float(np.clip((storm - 0.6) / 0.35, 0, 1))
    calm = float(np.clip((s.calm - 6) / 6, 0, 1)) * (1 - storm)
    lamp = float(np.clip(2.5 * s.drive - 1.25, 0, 1)) * quiet * (1 - calm) * (s.drops > 0)

    def paint(level, name, amount=1.0):
        if amount > 0.004:
            rgb[:] += np.multiply.outer(level * amount, c[name]).astype(np.float32)

    if s.drop:
        # The whole web snaps tight at once: a red cube with one corner missing
        st["print"][:] = st["laid"][:] = 0
        st["glow"][:] = 1.7
        st["tick"] = st["count"] = 0
    if ear.beat:
        st["count"] += 1
        st["tick"] = 0.0
    every = 1 if in_drop else 4
    # The beat thinned out but the song is still loud: the case goes on, with two whole strings pulled tight
    tense = quiet * (1 - lamp) * (1 - calm) * float(np.clip(4 * f.energy - 1, 0, 1)) * (s.drops == 1)
    if ear.beat and (s.drive > 0.4 or tense > 0.3) and st["count"] % every == 0 and (in_drop or act > 0 or s.drops):
        st["leg"] = leg = (st["leg"] + 1) % 12
        for k in (leg, (leg + 6) % 12) if in_drop or tense > 0.3 else (leg,):
            if st["glow"][k] < 1:
                st["laid"][k], st["glow"][k] = 0.0, 1.2
    st["laid"] += (1.02 - st["laid"]) * (1 - np.exp(-b / (0.22 if in_drop else 0.9)))
    st["glow"] *= np.exp(-b / (3.2 if in_drop else min(8 + 5 * act, 22)))
    at_beat = st["count"] + min(1.0, st["tick"])

    # The torch looks somewhere new every two bars, quickly, then lingers with a shaky hand
    st["gaze"] += b
    if st["gaze"] > 8:
        st["gaze"], st["aim"] = 0.0, (st["aim"] + 1) % len(AIMS)
    goal = corners[CULPRIT if known else AIMS[st["aim"]]].copy()
    goal[(1, 2, 0)[st["aim"] % 3]] *= 1 - (0.3 if known else 0.9) * np.sin(clock * 0.2) ** 2  # it follows an edge
    st["spot"] = st["spot"] + (goal - st["spot"]) * (1 - np.exp(-b / 1.3))
    big = f.knob["torch size"] * (1 + 0.12 * ear.thump)

    # --- before and between: the desk in the dark -----------------------------
    if quiet > 0.02:
        gap = ball(xyz - st["spot"], big * 1.45)
        paint(inside(gap, 0.03) * (0.45 + 0.55 * inside(gap + big * 0.7, 0.03)), "torch",
              (0.3 + 0.8 * alive) * quiet * (1 - 0.8 * calm))
    if lamp > 0.02:
        # The interrogation: a lamp on a wire swings over the floor, and closes to a pinpoint before the drop
        wide = 0.42 * min(1.0, s.togo / 14)
        swing = 0.62 * np.cos(at_beat * np.pi / 4)
        cast = cone(turned(xyz, (st["count"] // 16) * np.pi / 2, np.pi + swing, 0, (0, 1.6, 0)), wide)
        paint(inside(cast), "negative" if known else "torch", 0.45 * lamp)
        paint(skin(cast, 0.07), "flash", 0.8 * lamp)
    if known and alive > 0.05:
        # One short length of string after another creeps into the right corner
        tail = st["to"] - 2.2 * (1 - at_beat % 8 / 8)
        paint(st["thin"] * ((tail > 0) & (tail < 0.55)), "string", quiet * (1 - 0.6 * calm))
    if calm > 0.01:
        # Moonlight through blinds on two sides of the room, and a shadow that walks by
        slats = (g.up * 9 + 0.05 * clock) % 1 < 0.34
        wall = (g.x < -0.8) | (g.z < -0.8)
        who = (clock / 24 % 1) * 5.2 - 2.6
        along = np.where(g.x < -0.8, g.z + 1, -g.x - 1) * 1.3
        shadow = np.abs(along - who) < 0.42
        paint((slats & wall & ~shadow).astype(np.float32), "blinds", 1.1 * calm * (0.4 + 0.6 * alive))
        paint(((np.abs(np.abs(along - who) - 0.46) < 0.04) & wall).astype(np.float32), "torch", 0.5 * calm)

    # --- the wrong story --------------------------------------------------------
    hit = float(np.exp(-st["tick"] / 0.7))
    string = float(not known) if not in_drop else 0.0 if truth else (1.0, 0.0, 0.0, 0.0)[scene]
    if in_drop and s.since < 4:
        string = float(not truth)
    if in_drop and not truth:
        if scene == 1:  # the whole side is an instant photo, sliding out on every bar
            on, height = st["faces"][st["count"] // 4 % 3]
            age = st["count"] % 4 + min(1.0, st["tick"])
            out = on & (height > 1 - age * 1.6)
            if st["count"] >= 36:  # the photo before stays on the desk, already brown
                before = st["faces"][(st["count"] // 4 - 1) % 3][0] & ~out
                paint(before.astype(np.float32), "sepia", 0.5 * storm)
            paint(out.astype(np.float32), "flash", 0.75 * np.exp(-age / 1.2) * storm)
            paint(out.astype(np.float32), "sepia", 0.75 * storm)
            if act:  # later a second one drops from above, red, and they burn white where they meet
                on, height = st["faces"][(st["count"] // 4 + 1) % 3]
                other = on & (height < age * 1.6 - 1)
                paint((other & ~out).astype(np.float32), "string", storm)
                paint((other & out).astype(np.float32), "flash", (0.4 + 0.6 * hit) * storm)
        elif scene == 2:  # two torches cross. Only what both can see is bright
            low = 1 if act % 2 else -1  # from the ceiling, and the second time from the floor
            sweep = 1.3 * np.sin(at_beat * np.pi / 8)
            beams = [beam(xyz, (way * 1.3, -1.7 * low, -1.3), (-way * sweep, 1.3 * low, 1.3), 0.3 + 0.05 * ear.thump)
                     for way in (1, -1)]
            both = inside(np.maximum(*beams))
            paint(inside(np.minimum(*beams)) * (1 - both), "torch", 0.8 * storm)
            paint(both, "string" if act % 2 else "flash", (0.55 + 0.45 * hit) * storm)
        elif scene == 3:  # a print tumbles through the room, a quarter turn a beat
            st["turn"] += (st["count"] * np.pi / 4 - st["turn"]) * (1 - np.exp(-b / 0.2))
            p = turned(xyz, st["turn"] * 0.5, st["turn"], 0.4)
            card = box(p, 2.4, 0.22, 2.4)
            paint(inside(card), "sepia", 0.9 * storm)
            if act:  # two versions of the story, turning against each other
                other = box(turned(xyz, 0.7 - st["turn"], 0.5 * st["turn"], 1.2), 2.4, 0.22, 2.4)
                paint(inside(np.maximum(other, -card)), "string", storm)
                paint(inside(np.maximum(other, card)), "flash", storm)
            paint(skin(card, 0.05), "flash", (0.4 + 0.6 * hit) * storm)

        if act and s.since > 4:  # something is off: the empty corner glints cold, once every two bars
            paint(st["thin"] * (st["to"] < 0.55), "negative", storm * np.exp(-((at_beat + 2) % 8) / 0.8))

    # --- the truth: film negative, and everything leads to one corner -------------
    if in_drop and truth:
        to = st["to"]
        fall = st["count"] % 2 + min(1.0, st["tick"])
        opening = truth and s.drops > 1 and s.since < 4
        if opening:
            # The mirror of the first drop: that one lit everything but this corner. Now it's all there is,
            # with a strip of film around it that's reeled in, and the far side of the cube is black
            reel = 2.25 - 1.25 * float(np.clip((s.since - 1) / 2.6, 0, 1)) ** 1.5
            paint((to < 1.0) * (0.85 + 0.15 * hit), "string")
            paint((to >= 1.0) * (to < reel) * st["film"], "negative")
            paint((np.abs(to - (1.0 if s.since < 1 else reel)) < 0.07).astype(np.float32), "flash")
        elif scene in (0, 2):  # strings pulled in from the far corner, two beats a run
            front = 3.1 - 1.7 * fall
            tail = to - front
            lit = (tail > 0) & (tail < 0.85)
            paint(lit.astype(np.float32), "string", storm)
            if scene == 0:  # the film stays threaded on one side, a frame further on every beat
                strip = (to > 1) & (to < 2) & (g.edge % 3 == st["count"] // 8 % 3)
                paint(strip * st["film"], "negative", storm)
            paint(((np.abs(tail) < 0.05)).astype(np.float32), "flash", storm)
        if scene in (1, 3):  # the search closes in, a circle that shrinks over a bar
            age = st["count"] % 4 + min(1.0, st["tick"])
            shell = ball(xyz - corners[CULPRIT], 0.35 + 3.4 * (1 - age / 4) ** 1.3)
            paint(skin(shell, 0.16), "string", storm)
            if scene == 3:
                paint(((g.up * 9 - clock / 4) % 1 < 0.3) * inside(-shell), "negative", 0.45 * storm)
        if scene in (1, 2):  # the old photos as negatives: the rails lit, the corner cut out
            on, _ = st["faces"][st["count"] // 4 % 3]
            paint(on * st["film"], "negative", storm)
        # The voice speaks out of that corner: three thin white lines that reach as far as it's loud
        st["swell"] += (h.level * h.shine - st["swell"]) * (1 - np.exp(-b / 0.12))
        paint(st["thin"] * (to < 0.22 + 0.7 * st["swell"]), "flash", storm)
        near = inside(ball(xyz - corners[CULPRIT], 0.5))
        paint(near, "string", (0.35 + 0.65 * hit) * storm)

    # --- red string -----------------------------------------------------------
    if string:
        for k, ((pixels, far, fine), laid, glow) in enumerate(zip(st["legs"], st["laid"], st["glow"])):
            if glow > 0.12:
                level = (far < laid) * min(1.0, glow * 1.5) * string * f.knob["string"] * (1 - 0.35 * lamp) * (1 - 0.75 * calm)
                # Fresh string glows across the whole truss, old string is one thin line
                wide = storm * np.clip(6 * glow - 2.2 if in_drop else 1.6 * glow - 0.7, 0, 1)
                if k % 6 == st["leg"] % 6:
                    wide = max(wide, tense)
                level = level * np.maximum(fine, wide)
                rgb[pixels] += np.multiply.outer(level, c["string"]).astype(np.float32)
                if laid < 0.97:
                    rgb[pixels] += np.multiply.outer(np.abs(far - laid) < 0.05, c["flash"] * string).astype(np.float32)
    rgb *= s.light

    # --- the hero: each note is a photo, a white flash that fades to a print --------
    if h.note and alive > 0.2 or f.pad["photo"].pressed:
        if truth and in_drop:
            who = CULPRIT
        elif in_drop:
            who = WALK[(st["leg"] + 1) % 12]
        else:
            who = AIMS[(st["aim"] + st["last"]) % len(AIMS)]
            st["last"] = (st["last"] + 1) % 3
        if known:
            who = CULPRIT
        elif not (truth and in_drop):  # high notes are photographed at the top, low ones at the bottom
            who = int(who) & 5 | (2 if h.pitch > st["tone"] else 0)
            who = 6 if who == CULPRIT else who
            st["tone"] += 0.15 * (h.pitch - st["tone"])
        st["flash"][who] = st["print"][who] = 1.0
    st["flash"] *= np.exp(-f.dt / (0.45 * s.span))
    st["print"] *= np.exp(-b / 3.5)
    keep = max(s.hero_light, float(f.pad["photo"].pressed))
    for i in np.flatnonzero(st["print"] > 0.08):
        idx = f.cube.corner[i]
        cold = truth and in_drop or known
        tone = c["string"] if cold else c["sepia"]
        rgb[idx] *= 1 - 0.8 * st["print"][i]
        rgb[idx] += (c["flash"] * st["flash"][i]
                     + np.multiply.outer(np.where(f.cube.diagonals[idx], 1.0, 0.15), tone * st["print"][i])) .astype(np.float32) * keep
    np.clip(rgb, 0, 1, out=rgb)
