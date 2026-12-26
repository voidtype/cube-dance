"""One post has lost its bones. Three uprights stand to attention in hard cold white and the fourth, front left,
is a rubbery salmon pink rope on a spring. It buckles on the bass and spills along the floor, props itself up,
and slumps again a bit lower, while a dark slit in the white post across from it follows every move. By the
build it's a heap in the corner with one end still trying. The drop whips it upright so fast that it overshoots
round the corner and along the top. Then the floppiness jumps to its neighbours, one per wobble, until the pink
is the only stiff thing left. Later they whip in turn, or the front pair fight over the floor.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Flacid", "artist": "AC Slater & Chris Lorenzo", "bpm": 128.0, "seconds": 272}
SWATCHES = {"salmon": "#ff3a3c", "blush": "#ffb09a", "guard": "#d6e6ff", "floor": "#1b2a8a"}
KNOBS = {"bounce": Knob(1.0, 0.3, 1.6), "wobble": Knob(1.0, 0.0, 1.8)}
PADS = {"whip": Pad("fire", "salmon")}
TALL = 2.7
# Each rope: which sides its post stands on, and which way it falls. The first is the pink one.
ROPES = ((-1, 1, "x"), (1, 1, "x"), (1, -1, "z"), (-1, -1, "z"))


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    parts = []
    for sx, sz, way in ROPES:
        # How far along the rope each light is: up the post, and round the corner onto the top rail
        out = (1.35 - sx * x) if way == "x" else (1.35 - sz * z)
        other = (sz * z > 0.95) if way == "x" else (sx * x > 0.95)
        post = np.flatnonzero((sx * x > 0.95) & (sz * z > 0.95))
        top = np.flatnonzero(other & (y > 0.95) & (out > 0.4))
        low = np.flatnonzero(other & (y < -0.95) & (out > 0.4))
        side = (sx * x[post] - 1.17) if way == "x" else (sz * z[post] - 1.17)
        parts.append({"post": post, "up": y[post] + 1.35, "side": side,
                      "top": top, "over": TALL - 0.35 + out[top], "top_side": y[top] - 1.17,
                      "low": low, "spill": out[low] - 0.35, "low_side": y[low] + 1.17})
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "ropes": parts,
            "h": np.full(4, TALL), "v": np.zeros(4), "limp": np.array([0.5, 0.0, 0.0, 0.0]),
            "phase": 0.0, "slit": 1.8, "buzz": np.zeros(4), "low": 0.0, "turn": 0, "loose": False,
            "amp": 0.0, "full": 1e-3, "lull": 0.0}


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["h"][:], st["v"][:], st["buzz"][:] = TALL, 0, 0
        st["limp"][:] = (0.5, 0, 0, 0)
        st["loose"], st["amp"], st["lull"] = False, 0.0, 0.0
    drive, storm, limp, tall, fast = s.drive, s.storm, st["limp"], st["h"], st["v"]
    squeeze = float(np.clip(1 - s.togo / 16, 0, 1)) if s.togo < 90 else 0.0
    # The sub comes and goes in this one, so judge how full it is by how loud it is
    if f.audio.wave is not None and len(f.audio.wave):
        loud = float(np.sqrt(np.square(np.asarray(f.audio.wave)).mean()))
        st["amp"] += (loud - st["amp"]) * (1 - np.exp(-beats / 2.0))
        st["full"] = max(st["amp"], st["full"] * np.exp(-f.dt / 300), 1e-3)
        drive = max(drive, float(np.clip((st["amp"] / st["full"] - 0.55) / 0.2, 0, 1)))
    st["lull"] = st["lull"] + beats if drive < 0.4 else 0.0
    if s.drop:
        st["loose"] = True
    elif st["lull"] > 6 or squeeze > 0.05 and s.since > 8:
        st["loose"] = False
    loose = st["loose"]
    scene = s.scene % 4 if loose else -1

    # --- who has bones at the moment ---
    if scene == 0:
        # Once round the cube, one neighbour per wobble, and the pink stiffens
        want = np.array([0.0] + [float(s.since > 2 * i) for i in (1, 2, 3)]) if s.since < 32 else np.array([0.0, 1, 1, 1])
        want[0] = 1.0 if s.since < 4 else 0.0
    elif scene > 0:
        want = np.ones(4)
    else:
        want = np.array([min(1.0, 0.55 + s.opened / 260), 0.0, 0.0, 0.0])
    if squeeze > 0:
        want = np.array([1.0, 0, 0, 0])
    limp += (want - limp) * (1 - np.exp(-beats / 0.3))

    # --- where each rope wants to be, and what the drums do to it ---
    hit = ear.beat or ear.kick and not st["low"] > 0.6
    st["low"] = 1.0 if hit else st["low"] * np.exp(-beats / 0.5)
    if hit:
        st["turn"] += 1
    turn = st["turn"]
    sag = 0.55 + 0.45 * limp[0]
    rest = np.full(4, TALL)
    if scene == -1:
        # Down on the bass, up again in the gaps
        rest[0] = TALL - (1.9 * sag) * (0.35 + 0.65 * h.level) * max(drive, 0.45) * alive
        if hit and drive > 0.4:
            fast[0] += (7.0 if turn % 4 else 13.0) * k["bounce"]
    elif scene == 0:
        for i in (1, 2, 3):
            rest[i] = TALL - 1.9 * limp[i] * ((turn + i) % 2)
        if ear.snap:
            fast[0] += 5.0 * k["bounce"]  # standing straight, with the odd shiver over the top
    elif scene == 1:
        for i in range(4):
            rest[i] = 0.9 + 0.9 * h.level
        if hit:
            for i in (turn % 4, (turn + 2) % 4):
                fast[i] += 26.0 * k["bounce"]
    elif scene == 2:
        # The front pair fight over the floor and the top rail. The back pair copy them.
        up = turn % 2
        rest[:] = [3.7 if up else 0.7, 0.7 if up else 3.7, 3.4 if up else 0.8, 0.8 if up else 3.4]
    elif scene == 3:
        rest[:] = 1.0 + 0.5 * h.level
        if hit:
            fast += (24.0 if turn % 2 else 12.0) * k["bounce"]
    if squeeze > 0:
        # A heap in the corner, with one end still trying
        rest[0] = TALL - (TALL - 0.55) * min(1.0, 2.5 * squeeze)
        if hit:
            fast[0] += 5.0 * squeeze
    if s.drop or f.pad["whip"].pressed:
        tall[0] = min(tall[0], 1.0)
        fast[0] = 44.0 if s.drops < 2 else 58.0
        if s.drops >= 2:
            tall[1], fast[1] = 0.6, 30.0
    left = min(beats, 1.0)
    while left > 1e-6:
        step = min(left, 0.02)
        pull, drag = 20 + 160 * (1 - limp), 3.2 + 14 * (1 - limp)
        fast += ((rest - tall) * pull - fast * drag) * step
        tall += fast * step
        left -= step
    over = tall > TALL + 2.6
    fast[over] *= -0.2
    np.clip(tall, 0.35, TALL + 2.6, out=tall)

    st["phase"] += beats * (1.0 + 2.2 * ear.rumble) * (-1 if f.reverse else 1)
    st["slit"] += (np.clip(tall[0] - 0.35, 0.5, 2.3) - st["slit"]) * (1 - np.exp(-beats / 0.25))
    calm = alive * (1 - 0.72 * squeeze)
    kick = ear.thump * drive

    # The ground they stand on: a dark blue line that every kick dents outward from the pink foot
    for r, far in ((st["ropes"][0], 1.0), (st["ropes"][1], -1.0)):
        for name, power in (("low", 1.0), ("top", 0.8 if loose else 0.0)):
            if power:
                dist = r["spill"] if name == "low" else r["over"] - TALL
                wave = np.abs(dist - 2.6 * (1 - ear.thump)) < 0.22
                rgb[r[name]] += (c["floor"] * 0.30 + c["guard"] * (0.9 * wave * kick)[:, None]) * (calm * s.light * power * 0.7)

    for i, r in enumerate(st["ropes"]):
        pink = i == 0
        soft, high = float(limp[i]), float(tall[i])
        tone = c["salmon"] if pink else c["guard"]
        tip = c["blush"] if pink else c["salmon"]
        level = ((0.95 + 0.35 * max(h.level, kick)) if pink else (0.30 if i > 1 else 0.42) + (0.25 + 0.25 * loose) * kick + 0.12 * loose) * calm
        if pink:
            level = max(level, 0.45 * alive) * s.hero_light
        else:
            level *= s.light
        bend = 0.10 * soft * k["wobble"]

        def draw(where, along, side, end):
            # A stiff one fills its post. A soft one snakes from strip to strip.
            snake = bend * np.sin(4.2 * along - 5.0 * st["phase"] + i)
            body = (along < end) & (np.abs(side - snake) < 0.24 - 0.07 * soft)
            shine = 1.0 - 0.35 * soft * (np.sin(4.2 * along - 5.0 * st["phase"] + i + 1.2) > 0.3)
            head = body & (along > end - 0.28) & (soft > 0.3)
            if len(where):
                rgb[where] *= 1 - body[:, None]
                rgb[where] += tone * (body * ~head * shine * level)[:, None] + tip * (head * level * 1.2)[:, None]
            return body

        if not pink and soft < 0.5:
            # On guard: solid, but the one across from the pink has a slit that watches it
            shut = 0.16 if i == 1 else 0.10
            eye = np.abs(r["up"] - (st["slit"] if i == 1 else 2.0)) < shut
            if i == 1:
                fill = ~eye & (r["up"] < high) & ((np.abs(r["side"]) > 0.10) | (r["up"] < 0.4) | (r["up"] > 2.3))
            else:
                fill = ~eye & (r["up"] < high) & (np.abs(r["side"]) > 0.10) & (loose | (np.abs(r["up"] - 1.35) > 0.45))
            rgb[r["post"]] += tone * (fill * level)[:, None]
            stamp = (r["up"] < 0.45) * ear.crack * drive
            rgb[r["post"]] += c["guard"] * (stamp * 0.5 * calm * s.light)[:, None]
        else:
            draw(r["post"], r["up"], r["side"], high)
            if high > TALL:
                draw(r["top"], r["over"], r["top_side"], high)
        # What isn't standing up is lying on the floor
        slack = (TALL - high) * 0.95
        if slack > 0.05 and soft > 0.2:
            draw(r["low"], r["spill"], r["low_side"], slack)

    f.light("whip", c["salmon"], 0.3 + 0.7 * squeeze)
