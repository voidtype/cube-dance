"""Dinner rush: order tickets, heat lamps and the chef's spike.

White slips chatter out along the top edge, one for each stab that's heard, and hang there in a
crooked fringe over red heat-lamp pools on the pass below. The snare makes the whole rail jump.
The drop is the spike: steel needles shoot up the front posts and on every beat a ticket is torn
off the rail and slammed down on them, until eight are stacked and the pile is swept away. Then
the slips run laps of the front like a conveyor, and later drops come in carbon-copy yellow and
pink, slammed left and right by turns.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Get Busy - Original Mix", "artist": "Slynk/WBBL", "bpm": 120, "seconds": 321}
SWATCHES = {"paper": "#fff6e6", "lamp": "#ff1c08", "steel": "#3f8cff", "yellow": "#ffd21a", "pink": "#ff4f9a"}
SLOTS = 9
STACK = 8


def setup(cube):
    g, rng = Place(cube), cube.rng
    near = np.clip(0.30 + 0.9 * (g.z + 0.5), 0.0, 1.0).astype(np.float32)
    # Slots along the front top edge, carried on round the sides in the same steps
    along = np.where(g.z > 0.6, g.x, np.where(np.abs(g.x) > 0.6, np.sign(g.x) * (1 + 0.999 * (0.6 - g.z)), 9.0))
    place = (along + 1) / 2 * SLOTS
    slot = np.floor(place).astype(int) % SLOTS
    # Laps of the front, clockwise from its top left corner. The sides follow the nearest part.
    flat = np.abs(g.x) < np.abs(g.y)
    lap = np.where(flat, np.where(g.y > 0, (g.x + 1) / 2, 2 + (1 - g.x) / 2),
                   np.where(g.x > 0, 1 + (1 - g.y) / 2, 3 + (g.y + 1) / 2))
    return {"hero": Hero("stab", 300, 1800), "score": Score(), "at": g, "near": near,
            "top": g.y > 0.6, "floor": g.y < -0.6, "slot": slot, "in_slot": (place % 1.0).astype(np.float32),
            "side_x": g.x - np.sign(g.x) * 0.85, "side_z": g.z - np.sign(g.z) * 0.85,
            "pillar": (np.abs(g.x) > 0.6) & (np.abs(g.z) > 0.6), "lap": lap.astype(np.float32),
            "long": rng.uniform(0.0, 0.16, SLOTS), "lean": rng.uniform(-0.45, 0.45, (STACK, 2)), "tint": rng.integers(0, 3, 32),
            "hang": np.zeros(SLOTS), "next": 0, "clock": 0.0, "from": 0, "jump": 0.0, "kick": 9.0,
            "order": rng.permutation(SLOTS), "thin": (g.x * np.sign(g.x) < 0.85) & (g.z > 0)}


def render(f, rgb):
    st, c, g, h, dt = f.state, f.colour, f.state["at"], f.state["hero"], f.dt
    s = st["score"].follow(f, h)
    ear, near, beats = s.ear, st["near"], dt / s.span
    if f.discontinuity:
        st["hang"][:], st["jump"] = 0, 0.0
    st["clock"] += beats
    st["clock"] += ((f.audio.beat - st["clock"] + 0.5) % 1.0 - 0.5) * min(1.0, 8 * dt)
    if s.drop:  # the first slam is on the drop itself
        st["clock"] = round(st["clock"]) + 0.0
        st["from"] = int(st["clock"])
    count = int(np.floor(st["clock"] + 0.02))
    phase = float(np.clip(st["clock"] - count, 0, 1))
    alive, drive, storm = min(1.0, 3 * f.energy), s.drive, s.storm
    st["kick"] = 0.0 if ear.kick or ear.beat and drive > 0.5 else st["kick"] + beats
    thump = np.exp(-st["kick"] / 0.4)
    if ear.snap:
        st["jump"] = 1.0
    st["jump"] *= np.exp(-beats / 0.3)
    scene = (s.scene + (s.drops >= 2)) % 4
    slam = storm > 0.35
    copies = slam and (s.drops >= 2 or scene == 3)
    paper = np.stack((c["paper"], c["yellow"], c["pink"]))
    lift = ear.lift * (1 - min(1.0, storm))
    beat_in = count - st["from"]
    k = beat_in % STACK                                         # tickets on the spike, less one

    # --- the rail ---------------------------------------------------------------------
    conveyor = slam and scene == 1
    if h.note and not slam:
        st["next"] += 1
        if st["hang"].min() > 0.5 and st["next"] % 4 == 0:       # full, so somebody grabs a handful
            st["hang"][st["order"][:5]] = 0
            st["order"] = np.roll(st["order"], 2)
        free = np.flatnonzero(st["hang"][st["order"]] < 0.1)
        if len(free):
            st["hang"][st["order"][free[0]]] = 0.12
    if slam:                                                     # one fewer with every slam
        goal = (st["order"].argsort() >= k).astype(float)
        st["hang"] += (goal - st["hang"]) * (1 - np.exp(-beats / 0.12))
    else:
        st["hang"] = np.where(st["hang"] > 0.05, np.minimum(1.0, st["hang"] + beats * 1.6), 0.0)
    out = np.floor(st["hang"] * 5 + 0.01) / 5                    # it prints in jerks
    slot = st["slot"]
    wiggle = 0.10 * st["jump"] * np.where(slot % 2, 1, -1)
    here = np.abs(st["in_slot"] - 0.5 + wiggle) < 0.37
    drop_to = 1.02 - out[slot] * (0.30 + st["long"][slot])
    slip = st["top"] & here & (g.y > drop_to) & (out[slot] > 0)
    newest = np.exp(-h.since / 0.25)
    level = (0.42 + 0.35 * newest + 0.45 * st["jump"] * drive) * near * (1 - 0.65 * lift)
    if not conveyor:
        rgb += (paper[st["tint"][slot]] if copies else c["paper"]) * (slip * level * alive * (0.8 if slam else 1.0))[:, None]

    # --- the heat lamps on the pass ------------------------------------------------------
    wide = (0.15 + 0.10 * ear.rumble + 0.12 * thump * max(drive, 0.3)) * (1 - 0.5 * lift)
    pool = np.abs((g.x * 1.5 + 0.5) % 1.0 - 0.5) / 1.5 < wide
    hot = (0.28 + 0.45 * thump * drive + 0.25 * ear.rumble) * alive * (1 - 0.6 * lift)
    rgb += c["lamp"] * (pool * st["floor"] * near * hot)[:, None]
    if not slam:                                                 # their glow climbs the posts with the bass
        high = -1.0 + (0.35 + 0.75 * ear.rumble * drive + 0.45 * thump * drive) * (1 - 0.6 * lift)
        rgb += c["lamp"] * ((g.y < high) * st["pillar"] * near * hot * 0.8)[:, None]

    # --- the spike ----------------------------------------------------------------------
    if slam and not conveyor:
        show = alive * min(1.0, storm * 1.3)
        by_turns = scene in (2, 3)
        right = g.x > 0
        shoot = -1 + 2.2 * min(1.0, s.since * 2.5)
        needle = st["pillar"] & st["thin"] & (g.y < shoot)
        rgb += c["steel"] * (needle * near * show * (0.75 + 0.45 * thump))[:, None]
        thick = 2.0 / STACK
        fan = np.where(st["pillar"], g.y + 1, 9.0)
        for side in (0, 1):
            mine = right == bool(side)
            # By turns, each side lands on every other beat and stacks in twos
            landed = k + 1 if not by_turns else 2 * ((k + 2 - side) // 2)
            lean = st["lean"][:, side]
            y = fan + 0.0
            n = np.clip((y / thick).astype(int), 0, STACK - 1)
            y = y + lean[n] * st["side_x"] * 0.7
            n = np.clip((y / thick).astype(int), 0, STACK - 1)
            within = y / thick - n
            pile = mine & (n < landed) & (within > 0.34) & (within < 0.96) & (fan < 3)
            glow = 0.42 + 0.65 * (n >= landed - (2 if by_turns else 1)) * np.exp(-phase / 0.35)
            if k == STACK - 1 and phase > 0.5:                   # order up: the pile goes
                pile &= fan > 4 * (phase - 0.5)
            tint = paper[st["tint"][(n + 8 * side + beat_in // STACK) % 32]] if copies else c["paper"]
            rgb *= (1 - 0.85 * pile)[:, None]
            rgb += tint * (pile * glow * near * show)[:, None]
            # The next one on its way down, faster and faster
            due = not by_turns or (k + 1) % 2 == side
            if phase > 0.45 and due and k < STACK - 1:
                fall = ((phase - 0.45) / 0.55) ** 2
                there = 2.0 - (2.0 - landed * thick) * fall
                tick_ = mine & (np.abs(fan - there - 0.12) < 0.12)
                rgb += c["paper"] * (tick_ * near * show)[:, None]
        # The bang runs in along the pass from the foot of each spike
        front = np.abs(1 - np.abs(g.x) - 1.1 * min(1.0, phase * 1.8))
        rgb += c["paper"] * ((front < 0.13) * st["floor"] * near * show * np.exp(-phase / 0.35))[:, None]

    # --- the conveyor ---------------------------------------------------------------------
    if conveyor:
        step = count + min(1.0, phase * 3) ** 2                  # a shove on each beat
        gap = (st["lap"] * 2.5 - step * 0.5) % 1.0               # ten slips round the front
        which = np.floor(st["lap"] * 2.5 - step * 0.5).astype(int) % 10
        belt = (np.abs(gap - 0.5) < 0.31) * near * alive * min(1.0, storm * 1.3)
        belt *= 0.55 + 0.55 * thump + 0.35 * st["jump"] * (which % 2)
        rgb *= (1 - 0.8 * np.clip(belt, 0, 1))[:, None]
        rgb += paper[which % 3] * belt[:, None]
        rgb += c["steel"] * ((np.abs(gap - 0.5) > 0.42) * near * alive * storm * 0.35)[:, None]
    rgb *= max(s.light, 0.0)
