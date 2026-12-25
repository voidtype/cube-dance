"""The last night bus across town, and the cube is the bus. Its square windows are the bass: every
bass note switches on one window, amber when it's closed and hot white when it growls, stepping down one
side of the bus and back up the other. Neon signs are flat sheets standing on the pavement. They fly
past outside and show only as hard bars where the frame cuts them.

Intro and breakdown: stopped at the lights. One post is a traffic light, red, then amber as the drop
nears. Slow streetlamps slide over the roof, and a passenger sleeps against one post: a small
warm head that sinks as it breathes and jerks awake on a bump. The drop: green, the doors part from
the middle of the cube, and the city goes. Every eight bars the street changes: neon strip, a hard
right turn, a tunnel of sodium lamps, then a wet road with the signs running upside down below. The
second drop starts with the turn, the third in the tunnel. Kicks are headlights, snares are brake lights.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "basstripper - in the city (flozone flip)", "artist": "", "bpm": 160, "seconds": 149}
SWATCHES = {"window": "#ffb040", "glare": "#fff2d8", "sodium": "#ff6a00", "pink": "#ff0a78",
            "cyan": "#00d8ff", "violet": "#6a18ff", "green": "#00ff50", "red": "#ff0800"}
NEON = ("pink", "cyan", "violet", "green")
# Which side of the street, and the bottom and top of each sign
SIGNS = ((-1, -.2, 1.2), (1, -1.2, 1.2), (-1, -1.2, .1), (1, .1, 1.2), (-1, -1.2, 1.2), (1, -.5, .6))


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1).astype(np.float32)
    # Six windows, down the left side and back up the right
    windows = []
    for side, slots in ((-1, (-.74, 0, .74)), (1, (.74, 0, -.74))):
        for z in slots:
            windows.append(((g.x * side > .8) & (np.abs(g.z - z) < .31)))
    lamp = (g.x > .8) & (g.z > .8)
    return {
        "bass": Hero("bass"), "voice": Hero("voice", 350, 1300), "score": Score(), "at": g, "p": p,
        "bus": np.flatnonzero(np.any(windows, axis=0)), "windows": [np.flatnonzero(w) for w in windows], "glow": np.zeros(6), "tone": np.zeros(6), "seat": 0,
        "signal": [lamp & (np.abs(g.y - y) < .17) for y in (.55, 0, -.55)],
        "sleeper": (g.x < -.8) & (g.z > .8),
        "front": (g.y < -.8) & (g.z > .8) & (np.abs(g.x) > .7),
        "back": (g.y < -.8) & (g.z < -.8) & (np.abs(g.x) > .7),
        "signs": [], "count": 0, "wait": 0.0, "yaw": 0.0, "turn": 0.0, "scene": None,
        "nod": 0.0, "breath": 0.0, "lamps": 0.0, "kick": 0.0, "brake": 0.0, "go": 0.0,
    }


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    bass, voice = st["bass"], st["voice"]
    s = st["score"].follow(f, bass)
    voice.hear(f.audio, s.ear, f.dt, s.span)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["signs"].clear()
        st["glow"][:] = 0
        st.update(turn=st["yaw"], scene=None, go=0.0, wait=0.0)
    alive = min(1.0, 3 * f.energy)
    storm = s.storm
    moving = storm > .4
    street = (s.scene + max(0, s.drops - 1)) % 4 if moving else 0

    # The turn: the whole street swings a quarter way round over three beats
    if (street, moving) != st["scene"]:
        if street == 1 and moving:
            st["turn"] += np.pi / 2
        st["scene"] = (street, moving)
    st["yaw"] += (st["turn"] - st["yaw"]) * (1 - np.exp(-beats / 1.1))
    p = turned(st["p"], yaw=st["yaw"])
    x, y, z = p.T

    # --- signs going past ----------------------------------------------------------
    st["wait"] -= beats
    due = voice.note or ear.snap or (ear.beat and moving)
    if due and st["wait"] <= 0 and alive > .3:
        n = st["count"]
        st["count"] += 1
        side, low, high = SIGNS[n % len(SIGNS)]
        st["signs"] = st["signs"][-5:] + [[1.45, side, low, high, c[NEON[(n * 3 + n // 4) % 4]]]]
        if moving:  # and a smaller one across the road, half a beat behind
            st["signs"].append([2.1, -side, -high * .6, -low * .6, c[NEON[(n * 3 + n // 4 + 2) % 4]]])
        st["wait"] = .9 if moving else 3.5
    pace = 1.45 if moving else .42  # half the bus is 1, per beat
    for sign in st["signs"]:
        sign[0] -= beats * pace
    st["signs"] = [q for q in st["signs"] if q[0] > -1.5]
    strength = (.95 if moving else .5 + .3 * voice.shine) * alive
    if street == 2:
        strength = 0.0
    for at, side, low, high, tint in st["signs"]:
        if abs(at) > 1.35 or strength <= 0:
            continue
        half = .30 if moving else .12
        sheet = (np.abs(z - at) < half) & (x * side > .12)
        lit = sheet & (y > low) & (y < high)
        if street == 3:  # wet road: the real sign up top, its reflection running back below
            lit = lit & (y > 0)
            mirror = (np.abs(z + at) < half) & (x * side < -.12) & (y < 0)
            rgb[mirror] += tint * (strength * .55)
        rgb[lit] += tint * strength

    # --- the tunnel: square hoops of sodium light, one a beat ------------------------
    st["lamps"] = (st["lamps"] + beats * (.5 if street == 2 else .25)) % 1.0
    if street == 2:
        for k in (0, .5):
            at = 1.3 - 2.6 * ((st["lamps"] + k) % 1.0)
            hoop = np.abs(z - at) < .11
            rgb[hoop] += c["sodium"] * (1.0 * storm * alive)
    elif not moving:  # stopped, or crawling: one streetlamp slides along one roof rail
        roof = (g.y > .85) & (g.x < -.8)
        rgb += c["sodium"] * (roof * np.clip(1 - np.abs(g.z - 1.3 + 2.6 * st["lamps"]) / .22, 0, 1)
                              * .9 * alive)[:, None]

    # --- headlights and brake lights ---------------------------------------------------
    fall = np.exp(-beats / .35)
    st["kick"] = 1.0 if ear.kick else st["kick"] * fall
    st["brake"] = 1.0 if ear.snap else st["brake"] * fall
    weight = alive * (.35 + .65 * s.drive)
    rgb[st["front"]] += c["glare"] * (.8 * st["kick"] * weight)
    rgb[st["back"]] += c["red"] * (st["brake"] * weight)

    # --- the passenger, asleep against the glass ------------------------------------------
    st["breath"] = (st["breath"] + beats / 8) % 1.0
    st["nod"] = min(1.0, st["nod"] + beats / 14)
    if st["nod"] > .75 and (ear.snap or ear.kick):
        st["nod"] = 0.0
    head = .25 - .75 * st["nod"] ** 2
    breath = .55 + .45 * np.sin(2 * np.pi * st["breath"])
    rest = max(.12, 1 - storm)
    rgb += c["window"] * (st["sleeper"] * np.clip(1.6 - np.abs(g.y - head) / .11, 0, 1)
                          * (.35 + .5 * breath) * rest)[:, None]

    rgb *= (1 - .45 * bass.shine * moving) * s.light

    # --- the doors ------------------------------------------------------------------------
    if s.since < 4:
        wide = 1.15 * (1 - (1 - min(1.0, s.since / 3)) ** 2)
        ends = np.abs(z) > .8
        leaf = ends & (np.abs(np.abs(x) - wide) < .22)
        step = ends & (y < -.8) & (np.abs(x) < wide)
        out = min(1.0, 4 - s.since)
        rgb *= 1 - .85 * out
        rgb[step] = c["sodium"] * (.8 * out)
        rgb[leaf] = c["glare"] * out

    # --- the bass switches the windows on ---------------------------------------------------
    # A growl that never lets go still moves on with the beat
    if bass.note or bass.on and ear.beat and bass.since > .9 * s.span:
        st["seat"] = (st["seat"] + 1) % 6
        st["tone"][st["seat"]] = bass.pitch
    st["glow"] *= np.exp(-beats / .3)
    if bass.on:
        i = st["seat"]
        st["glow"][i] = max(st["glow"][i], .35 + .65 * bass.level)
        st["tone"][i] += (bass.pitch - st["tone"][i]) * .3
    quiet = .3 + .7 * max(storm, .5 * s.drive)
    # The other windows stay faintly lit, so the bus is there in the dark
    rgb[st["bus"]] += c["window"] * (.07 * storm * alive * s.light)
    for hit, glow, tone in zip(st["windows"], st["glow"], st["tone"]):
        if glow > .03:
            tint = c["window"] + (c["glare"] - c["window"]) * .6 * np.clip(2 * tone - .8, 0, 1)
            rgb[hit] = rgb[hit] * (1 - glow) + tint * (glow * quiet * alive * s.hero_light)

    # --- the traffic light, last of all: it's what is left before a drop -------------------------
    if s.drop:
        st["go"] = 1.0
    st["go"] = max(0.0, st["go"] - beats / 8)
    red, amber, green = st["signal"]
    if st["go"] > 0:
        rgb[green] = c["green"] * min(1.0, 3 * st["go"])
    elif not moving:
        near = s.togo < 8 or ear.lift > .75
        rgb[amber if near else red] = c["sodium" if near else "red"] * (.25 + .75 * alive)
