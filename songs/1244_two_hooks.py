"""An astronaut on a handrail, seen only as his two safety hooks: one scarlet, one white. In the intro
they hang from the top front rail with a long shank down each front post. Unclip one, clip it ahead, unclip the other:
one, two, one, two, a click of light every time and never both off. Each hauls a rope behind it that gets longer and
longer as they step round the front square in opposite directions and pass each other.

The counting gets cocky, both let go, and for a moment there's only a speck falling through the dark. On the
drop he grabs the bottom rail with both hands and the shock runs up the posts. Then he goes hand over hand
right round the frame, the tether between the hooks plucked by the bass. Every other eight bars the hooks turn
into two great jaws that bite in from the sides, scarlet on the kick and white on the snare. After the second
drop a mirror twin climbs the other way.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "i just 1 2", "artist": "Buunshin, Posij", "bpm": 170.08, "seconds": 135}
SWATCHES = {"scarlet": "#ff1414", "white": "#f4f6ff", "space": "#1420a0"}
START = (0.045, 0.205)  # near the two ends of the top rail, as part of the way round the face


def setup(cube):
    at = Place(cube)
    x, y = at.x, at.y
    # Once round a face, clockwise from the top left corner: top, right post, bottom, left post
    top, right = np.abs(y) >= np.abs(x), x > 0
    u = np.where(top, np.where(y > 0, (x + 1) / 8, 0.5 + (1 - x) / 8), np.where(right, 0.25 + (1 - y) / 8, 0.75 + (y + 1) / 8))
    ring = np.flatnonzero(np.abs(at.z) > 0.74)
    side = np.flatnonzero(np.abs(at.z) <= 0.74)
    corner = np.where(y[side] > 0, np.where(x[side] > 0, 0.25, 0.0), np.where(x[side] > 0, 0.5, 0.75))
    return {"hero": Hero("bass", 45, 400), "score": Score(), "ring": ring, "side": side,
            "u": (u[ring] % 1).astype(np.float32), "front": at.z[ring] > 0, "corner": corner.astype(np.float32),
            "deep": ((1 - at.z[side]) / 2).astype(np.float32), "x": x.astype(np.float32), "y": y.astype(np.float32),
            "z": at.z.astype(np.float32), "lane": at.run[ring] % 2 == 0, "ink": np.zeros((cube.n, 3), np.float32),
            "star": np.flatnonzero(at.grain > 0.985), "grain": at.grain,
            "goal": np.array(START), "at": np.array(START), "click": np.zeros(2),
            "busy": False, "climb": False, "count": 0, "bite": np.zeros(2), "wob": 0.0, "wait": 9.0, "fall": 0.0, "lull": 9.0}


def far(u, place):
    """Distance round the ring, at most half of it."""
    return np.abs((u - np.float32(place) + 0.5) % 1.0 - 0.5)


def render(f, rgb):
    st, h = f.state, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(goal=np.array(START), at=np.array(START), click=np.zeros(2), busy=False, climb=False,
                  count=0, bite=np.zeros(2), wait=9.0, fall=0.0)
    alive = min(1.0, 3 * f.energy)
    goal, click = st["goal"], st["click"]
    was = st["busy"]
    st["busy"] = busy = bool(s.since < 16 or s.drops > 0 and ear.drive > (0.25 if was else 0.5)) and s.togo > 6
    roam = bool(s.drops and not busy and s.togo > 6)  # between drops he keeps climbing, a shorter reach at a time
    climbing, st["climb"] = st["climb"], busy or roam
    big = busy or roam
    if climbing and not big:  # back up to the rail
        goal[:] = st["at"][:] = START
        st["count"] = 0
    if s.drop or big and not climbing:  # both hands on the bottom rail
        goal[:] = (0.565, 0.685)
        st["at"][:] = goal
        click[:] = 1.0
        st["count"], st["wait"] = 0, 0.0
    st["wait"] += beats

    # --- one, two -------------------------------------------------------------------
    hit = ear.kick or ear.snap or ear.beat or h.note and not busy
    cocky = s.togo < 16
    hit = hit or cocky and st["wait"] > max(0.25, s.togo / 24)  # counting faster and faster
    if hit and alive > 0.1 and st["wait"] > (0.4 if busy else 0.22) and s.since > 1:
        st["wait"] = 0.0
        st["count"] += 1
        if big:
            back = int(goal[1] < goal[0])
            goal[back] = goal[1 - back] + (0.42 if busy and ear.kick else 0.35 if busy else 0.24)
        else:
            back = st["count"] % 2
            goal[back] += (0.0625, -0.0625)[back]
        click[back] = 1.0
    if big and goal.min() > 4:
        goal -= 4
        st["at"] -= 4
    st["at"] += (goal - st["at"]) * (1 - np.exp(-beats / (0.13 if big else 0.08)))
    click *= np.exp(-beats / 0.42)
    st["wob"] += beats * (0.5 + 2.5 * h.pitch)

    ink, ring, side, u, front = st["ink"], st["ring"], st["side"], st["u"], st["front"]
    ink.fill(0)
    st["lull"] = 0.0 if busy else st["lull"] + beats  # a gap in the drums doesn't open the jaws
    scene = s.scene % 2 if big and st["lull"] < 6 and s.drops else 0
    twin = s.drops >= 2 or s.scene >= 2  # a second climber, going the other way
    marks = np.zeros((len(ring), 3), np.float32)
    now = st["at"]

    # --- hand over hand ---------------------------------------------------------------
    if scene == 0:
        places = []
        if not big:  # one goes clockwise, one the other way, each with its rope; the far side does the same, dimly
            face = np.where(front, 1.0, 0.34).astype(np.float32)
            rope = min(0.30, 0.13 + 0.0045 * st["count"])
            strand = np.where((u * 32) % 1 < 0.72, 0.42 + 0.38 * h.level, 0.0)
            for k, way in ((0, 1), (1, -1)):
                behind = ((np.float32(now[k]) - u) * way + 0.06) % 1.0 - 0.06
                loose = np.clip(np.abs(goal[k] - now[k]) / 0.04, 0, 1)  # open in flight
                size = 0.036 + 0.012 * click[k]
                hook = (np.abs(behind) < size) * (np.abs(behind) > 0.45 * size * loose) * (0.72 + 0.45 * click[k])
                shank = (behind >= size) * (behind < size + 0.07) * 0.72
                marks[:, k] = np.maximum(np.maximum(hook, shank), (behind >= size + 0.07) * (behind < size + rope) * strand) * face
            marks[:, 0] *= marks[:, 1] < 0.6  # where they pass, the white one is in front
        if big:  # the back face runs half a lap behind
            places = [(np.where(front, u, (u + 0.5) % 1), None, 1.0)]
            if twin:
                places.append(((1 - np.where(front, u, (u + 0.5) % 1)) % 1, st["lane"], 0.8))
        for road, only, power in places:
            sheet = np.zeros((len(ring), 2), np.float32)
            if big:  # the tether, shaken by the bass
                first = int(now[1] < now[0])
                long = now[1 - first] - now[first]
                along = (road - np.float32(now[first])) % 1.0 / max(long, 1e-3)
                on = along < 1
                shake = np.sin(np.pi * along * (2 + int(5 * h.pitch)) + np.float32(3 * st["wob"]))
                rope = on * np.where(np.abs(shake) > 0.50 - 0.45 * h.level, 0.45 + 0.4 * h.level, 0.10)
                near = along < 0.5
                sheet[:, first] = rope * near
                sheet[:, 1 - first] = rope * ~near
            for k in (0, 1):
                gap = far(road, now[k])
                loose = np.clip(np.abs(goal[k] - now[k]) / 0.05, 0, 1)  # open in flight
                size = 0.040 + 0.020 * click[k]
                body = (gap < size) * (gap > 0.45 * size * loose)
                sheet[:, k] = np.maximum(sheet[:, k] * (gap > size * 1.35), body * (0.62 + 0.45 * click[k] - 0.25 * loose))
            if only is not None:
                sheet *= only[:, None]
            marks[:, :2] = np.maximum(marks[:, :2], sheet * power)
        ink[ring] = marks
        if big:  # a click runs back along the side rails from the corner nearest the hook
            deep, corner = st["deep"], st["corner"]
            for k in (0, 1):
                if click[k] > 0.04:
                    reach = 1.15 * (1 - click[k]) + 0.1
                    ink[side, k] = (far(corner, goal[k]) < 0.17) * (np.abs(deep - reach) < 0.17) * click[k] ** 0.5
    else:
        # --- the jaws ---------------------------------------------------------------------
        bite = st["bite"]
        if ear.kick or ear.beat and ear.beats % 2 == 0:
            bite[0] = 1.0
        if ear.snap:
            bite[1] = 1.0
        x = st["x"]
        tilt = 0.32 * st["y"] * (1 if s.scene % 4 == 1 else -1)
        for k, way in ((0, 1), (1, -1)):
            tip = -1.0 + 1.0 * bite[k] ** 0.6 + 0.08 * h.level
            edge = x * way - tilt * way - tip
            teeth = np.abs((st["y"] * 3 + st["z"] * 3) % 1 - 0.5) * 0.35 * bite[k]
            ink[:, k] = np.maximum((edge < 0) * (edge > -0.22) * (0.5 + 0.5 * bite[k]),
                                   (edge <= -0.22) * (teeth < 0.115) * (0.16 + 0.5 * bite[k]))
        bite *= np.exp(-beats / 0.75)

    # --- the grab: a shock up the posts, scarlet on his left, white on his right --------------
    if s.since < 6 and s.drops:
        left = st["x"] < 0
        high = -1.0 + 0.75 * s.since
        shock = (np.abs(st["y"] - high) < 0.16) * max(0.0, 1 - s.since / 5)
        rail = (st["y"] < -0.78) * max(0.0, 1 - s.since / 3)
        both = np.maximum(shock, rail)
        ink[:, 0] = np.maximum(ink[:, 0], both * left)
        ink[:, 1] = np.maximum(ink[:, 1], both * ~left)

    # Stars, only where he isn't
    star = st["star"]
    ink[star, 2] += 0.8 * np.square(np.sin(f.t * (0.5 + 90 * (st["grain"][star] - 0.985)) + 400 * st["grain"][star]))
    lamp = alive * (s.light if big or s.togo < 2 else max(s.light, s.hero_light))
    if not big and s.drops:  # in a breakdown the rail itself glimmers
        ink[ring, 2] += 0.35 * (front & (u < 0.25)) * (0.6 + 0.4 * h.level)
    ink *= np.float32(lamp)

    # Both off: a speck falls past the front left post
    if s.togo < 2.5:
        st["fall"] = 1 - s.togo / 2.5
        speck = (np.abs(st["y"] - (0.7 - 1.4 * st["fall"])) < 0.05) & (st["x"] < -0.7) & (st["z"] > 0.7)
        ink[:, 1] += speck * np.float32(0.55 * alive)
    rgb += ink @ np.stack([f.colour[k] for k in ("scarlet", "white", "space")]).astype(np.float32)
