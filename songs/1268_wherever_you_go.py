"""The mileage counter of a car on a night drive, one kilometre short of a new thousand.

Four wide drums sit side by side in the frame, turning about an axle that runs left to right; their figures are
off-white bars with black gaps. In the intro only the last drum creeps, while one green dash lamp in a near
corner glows with the melody. The drop is the rollover: all four tip together, the old figures fall away down
the front and a clean mint row comes over the top. From then on every note clicks one drum round. In between,
the carry ripples from the last drum to the first, or the counter dims and road markings fly by underneath and
overhead. The second rollover goes the other way, with the outside drums turning against the inside ones.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "2999 - Wherever You Go", "artist": "Logistics", "bpm": 174, "seconds": 318}
SWATCHES = {"paper": "#ffeed2", "mint": "#4dffb0", "lamp": "#12ff48", "dusk": "#2b3f8c", "white": "#ffffff"}
KNOBS = {"figures": Knob(1.0, 0.2, 1.3), "road": Knob(1.0, 0, 2.5)}
PADS = {"click": Pad("fire", "paper"), "roll over": Pad("fire", "mint")}
ROWS = 8        # places on a drum, an eighth of a turn apart: every other one carries a figure
#        the figures 2 9 9 9 are one short bar and three long ones, then whatever comes next
WIDTHS = np.array([[0.5, 1.0, 0.7, 0.85], [1.0, 0.6, 0.8, 0.5], [1.0, 0.75, 0.5, 0.9], [1.0, 0.5, 0.85, 0.65]])


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    drum = np.clip(((x + 1) * 2).astype(int), 0, 3)
    across = (x + 1) * 2 - drum - 0.5                       # -0.5 to 0.5 over one drum
    row = np.arctan2(y, z) / TAU * ROWS                     # -4 to 4: 0 is the front, 2 the top
    lane = np.flatnonzero((np.abs(x) > 0.68) & (np.abs(y) > 0.68))
    lamp = np.asarray(cube.corner[1])                       # near, low, on the left
    return {"hero": Hero("lead", 330, 1000), "score": Score(), "drum": drum, "across": np.abs(across).astype(np.float32),
            "row": row.astype(np.float32), "z": z, "y": y, "lane": lane, "lamp": lamp,
            "near": np.flatnonzero((at.gaps[:, 1] < 0.42) & ~at.corner),
            "far": at.gaps[:, 1].astype(np.float32), "goal": np.zeros(4), "at": np.zeros(4), "warm": np.zeros(4),
            "roll": 99.0, "way": np.ones(4), "road": 0.0, "next": 0, "mint": 0.0, "lit": 0.0, "pulse": 0.0, "owed": 0.0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats, alive = s.ear, f.dt / s.span, min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["goal"][:] = st["at"][:] = st["warm"][:] = 0
        st.update(roll=99.0, mint=0.0, lit=0.0, owed=0.0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    storm, raging, second = s.storm, s.storm > 0.5, s.drops > 0 and s.drops % 2 == 0
    scene = s.scene % 4 if raging else -1
    goal, turn, warm = st["goal"], st["at"], st["warm"]

    # --- what turns the drums
    st["roll"] += beats
    if s.drop or f.pad["roll over"].pressed:
        goal[:] = np.round(goal / 2) * 2
        turn[:] = goal
        st["roll"], st["way"] = 0.0, np.array([-1, 1, 1, -1]) if second else np.ones(4)
        warm[:] = 1
    rolling = st["roll"] < 6
    if rolling:
        u = min(1.0, st["roll"] / 5)
        tip = ROWS * (1 - (1 - u) ** 2.4)      # tips on the beat, then settles
    else:
        tip = ROWS if st["roll"] < 90 else 0.0
    click = h.note and st["pulse"] < 0.75 or f.pad["click"].pressed
    st["pulse"] = 1.0 if click else st["pulse"] * np.exp(-beats / 0.45)
    if not rolling and way:
        if raging and scene != 1 and click:
            k = (st["next"] * 3 + int(h.pitch * 4)) % 4
            st["next"] += 1
            goal[k] += 2 * way * st["way"][k]
            warm[k] = 1.0
        elif scene == 1:                        # the carry: last drum first, one a beat
            if ear.beat:
                k = 3 - st["next"] % 4
                st["next"] += 1
                goal[k] += 2 * way * st["way"][k]
                warm[k] = 1.0
        elif not raging:                        # only the last one creeps, a little on each beat
            goal[3] += way * beats / 16 if s.calm > 4 else way * 0.125 * ear.beat
            if s.drops and s.calm < 4 and ear.beat and s.opened % 8 == 0:
                goal[2] += 2 * way
    turn += (goal - turn) * (1 - np.exp(-beats / 0.22))
    warm *= np.exp(-beats / 0.9)
    st["mint"] += ((s.since < 999 and s.calm < 8) - st["mint"]) * (1 - np.exp(-beats / (0.1 if s.drop else 4)))

    # --- the figures: long and short bars with black between them
    drum, row = st["drum"], st["row"]
    spin = turn + tip * st["way"]
    place = row + spin[drum].astype(np.float32) - 1        # at rest the figures sit on the four long rails
    which = np.round(place / 2)
    off = np.abs(place - 2 * which)
    width = WIDTHS[drum, which.astype(int) % 4]
    ink = np.clip((0.36 - off) * 12, 0, 1) * np.clip((0.44 * width - st["across"]) * 30, 0, 1)
    shown = np.array([0.52, 0.52, 0.52, 0.95]) * (0.45 + 0.55 * s.drive)
    shown[3] = 0.9
    if s.drops == 0:
        shown[:3] *= min(1.0, 0.35 + s.opened / 90)
    shown = shown + (0.80 - shown) * storm
    if scene == 2:
        shown = shown * (1 - 0.72 * storm)
    shown = np.minimum(1.15, shown + 0.45 * warm * storm)
    front = 1.0 if raging else np.clip(0.35 + 1.3 * st["z"], 0, 1)  # a counter is read from the front
    level = ink * shown[drum] * front * alive * f.knob["figures"]
    if rolling:                                 # the clean row arrives behind the old one
        fresh = np.where(st["way"][drum] > 0, row, -row) + tip > 4
        level = level * np.where(fresh, 1.15, 0.45 + 0.4 * (1 - st["roll"] / 6))
        edge = np.where(st["way"][drum] > 0, row, -row) + tip - 4
        level = np.maximum(level, np.clip((0.30 - np.abs(edge - 0.15)) * 9, 0, 1) * (st["roll"] < 5) * 1.1)
    else:
        fresh = np.full(len(row), st["mint"], np.float32)
    fresh = fresh[:, None]
    rgb += (c["paper"] * (1 - fresh) + c["mint"] * fresh) * (level)[:, None]
    if raging and warm.max() > 0.3:             # the figure that has just clicked over shows white
        rgb += c["white"] * (ink * (warm[drum] ** 2) * 0.35 * (not rolling))[:, None]

    # --- the road: dashes along the four edges that run from front to back
    st["road"] += way * beats * f.knob["road"] * (0.12 + 0.55 * storm)
    drive = max(storm * (scene == 2), 0.55 * (s.calm > 8) * (1 - storm))
    if drive > 0.02:
        idx = st["lane"]
        dash = np.clip((0.19 - np.abs((st["z"][idx] * 1.1 - st["road"]) % 1.0 - 0.5)) * 14, 0, 1)
        tone = c["dusk"] * (1 - storm) + c["white"] * storm
        rgb[idx] = np.maximum(rgb[idx], tone * (dash * drive * alive * (0.75 + 0.25 * ear.thump))[:, None])
    rgb *= s.light

    # --- the dash lamp keeps it company
    st["lit"] += (max(h.level * h.on, 0.30) - st["lit"]) * (1 - np.exp(-beats / (0.06 if h.on else 0.6)))
    glow = alive * s.hero_light * (1 - 0.35 * storm)
    rgb[st["lamp"]] = c["lamp"] * (glow * (0.45 + 0.55 * st["lit"]))
    near = st["near"]
    halo = np.clip((0.10 + 0.32 * st["lit"] - st["far"][near]) * 9, 0, 1) * glow * (0.3 + 0.7 * st["lit"])
    rgb[near] = rgb[near] * (1 - halo[:, None]) + c["lamp"] * (0.85 * halo[:, None])
    np.clip(rgb, 0, 1, out=rgb)
