"""The last night bus across town, and the cube is the bus. Its square windows are the bass: every
bass note opens one window, stepping down one side of the bus and back up the other. The blind rides
the growl: half open and amber when the bass is closed, right up and hot white when it snarls. Neon
signs are flat sheets on the pavement that show only as hard bars where the frame cuts them.

Intro: stopped at the lights. One post is a traffic light, red, then amber as the drop nears, then
nothing. A streetlamp slides over the roof and a passenger sleeps against one post: a small warm head
that sinks as it breathes and jerks awake on a bump. Between the choruses it's raining, and cyan
drops run down the posts and away along the floor, past shopfronts: a whole post and its awning in pink
or violet, a lower one with its doorstep across the road, and every bar the bus rolls on to the next. Each drop is its own event. First the lights go
green and the doors slam open. Then a hard right turn: an upright pink sheet swings through a banked cyan
one, white where they cross. Then a tunnel, with a second bus coming the other way. The street changes
every eight bars: neon strip, turn, leaning sodium lamps, a wet road with the signs upside down below.
Kicks send headlights down the road, snares send tail lights back.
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
    # The way a raindrop runs: down a post (0 to 2), then along a floor rail (2 to 4)
    gutters = []
    for sx, sz in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        way = np.full(cube.n, 99.0, np.float32)
        floor = (g.y < -.85) & ((g.z * sz > .8) if sx == sz else (g.x * sx > .8))
        way[floor] = (3 - (g.x * sx if sx == sz else g.z * sz))[floor]
        post = (g.x * sx > .8) & (g.z * sz > .8) & (g.y > -.85)
        way[post] = (1 - g.y)[post]
        wet = np.flatnonzero(way < 9)
        gutters.append((wet, way[wet]))
    lane = np.flatnonzero((g.y < -.8) & (np.abs(g.x) > .7))
    return {
        "bass": Hero("bass"), "voice": Hero("voice", 350, 1300), "score": Score(), "at": g, "p": p,
        "windows": [np.flatnonzero(w) for w in windows], "glow": np.zeros(6), "tone": np.zeros(6), "seat": 0,
        "signal": [lamp & (np.abs(g.y - y) < .17) for y in (.55, 0, -.55)],
        "sleeper": (g.x < -.8) & (g.z > .8),
        "shops": [[np.flatnonzero((g.x * way * sx > .8) & ((g.z * way * sz > .8) | (g.y * way > .85)) & (g.y < top))
                   for way, top in ((1, 9), (-1, .3))] for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1))],
        "shop": 0, "passed": 0.0,
        "gutters": gutters, "rain": [], "drip": 0, "lane": lane, "road": g.z[lane],
        "signs": [], "count": 0, "wait": 0.0, "yaw": 0.0, "turn": 0.0, "scene": None,
        "nod": 0.0, "breath": 0.0, "lamps": 0.0, "kick": 9.0, "brake": 9.0, "go": 0.0,
    }


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    bass, voice = st["bass"], st["voice"]
    s = st["score"].follow(f, bass)
    voice.hear(f.audio, s.ear, f.dt, s.span)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["signs"].clear()
        st["rain"].clear()
        st["glow"][:] = 0
        st.update(turn=st["yaw"], scene=None, go=0.0, wait=0.0, kick=9.0, brake=9.0)
    alive = min(1.0, 3 * f.energy)
    storm = s.storm
    moving = storm > (.4 if st["scene"] and st["scene"][1] else .62)
    raining = bool(s.drops) and not moving
    street = (s.scene + max(0, s.drops - 1)) % 4 if moving else 0
    late = s.drops > 2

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
        st["wait"] = .9 if moving else 6 if raining else 3.5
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
    # Late in the song other hoops come the other way, and it's white where two meet
    st["lamps"] = (st["lamps"] + beats * (.5 if street == 2 else .25)) % 1.0
    if street == 2:
        lean = z + y  # steep enough that a hoop always has hold of some post
        ahead = np.zeros(len(z), bool)
        for k in (0, .5):
            ahead |= np.abs(lean - 1.95 + 3.9 * ((st["lamps"] + k) % 1.0)) < .36
        rgb[ahead] += c["sodium"] * (max(.75, storm) * alive)
        if late:
            against = np.abs(z - y + 1.95 - 3.9 * st["lamps"]) < .26
            rgb[against] = c["cyan"] * (storm * alive)
            rgb[against & ahead] = c["glare"] * (storm * alive)
    elif not moving:  # stopped, or crawling: one streetlamp slides along one roof rail
        roof = (g.y > .85) & (g.x < -.8)
        rgb += c["sodium"] * (roof * np.clip(1 - np.abs(g.z - 1.3 + 2.6 * st["lamps"]) / .22, 0, 1)
                              * .9 * alive)[:, None]

    # --- shops in the rain: a tall front and a low one across the road, a corner further each bar ---
    st["passed"] += beats
    if st["passed"] > 3.5 and ear.beat or st["passed"] > 4.5:
        st["passed"], st["shop"] = 0.0, st["shop"] + 1
    if raining and s.togo > 8:  # the last two bars belong to the traffic light
        tall, short = st["shops"][st["shop"] % 4]
        one, other = ("pink", "violet") if st["shop"] % 2 else ("violet", "pink")
        rgb[tall] = c[one] * (.9 * alive)
        rgb[short] = c[other] * (.9 * alive)

    # --- rain on the glass: each drop runs down a post and off along the floor -----------
    if raining and alive > .3 and len(st["rain"]) < 6 and (voice.note or ear.snap or ear.beat and s.drive > .5):
        st["rain"].append([0.0, st["drip"] * 3 % 4, .5 + .25 * (st["drip"] % 3)])
        st["drip"] += 1
    for run in st["rain"]:
        run[0] += beats * run[2]
        wet, way = st["gutters"][run[1]]
        behind = run[0] - way
        rgb[wet[(behind > 0) & (behind < .42)]] = c["cyan"] * (.45 * alive)
        rgb[wet[(behind > 0) & (behind < .13)]] = c["cyan"] * alive
    st["rain"] = [q for q in st["rain"] if q[0] < 4.4]

    # --- traffic: headlights run away down the road, tail lights come back ----------------
    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    st["brake"] = 0.0 if ear.snap else st["brake"] + beats
    weight = alive * (.35 + .65 * s.drive)
    for gone, way, tint in ((st["kick"], 1, c["glare"]), (st["brake"], -1, c["red"])):
        if gone < 1.2:
            car = np.abs(st["road"] * way - .9 + 2 * gone) < .17
            rgb[st["lane"][car]] = tint * weight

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

    # --- the drops: the doors, the turn, the tunnel -------------------------------------------
    if s.since < 4:
        rgb *= .04 + .96 * max(0.0, s.since - 3)
        now, act = s.since, (s.drops - 1) % 3 if s.since < 3 else None  # the last beat is the street coming back
        if act == 0:  # green light: the front doors slam open, and the green clears from the middle
            wide = 1.1 - .45 * max(0.0, 1 - now / .5) ** 2
            clear = 1.1 * np.clip((now - 1) / 1.6, 0, 1)
            ends, across = np.abs(g.z) > .8, np.abs(g.x)
            rgb[ends & (across < wide) & (across >= clear)] = c["green"]
            rgb[(g.z > .8) & (np.abs(across - max(.2, min(.86, wide))) < .2)] = c["glare"]
        elif act == 1:  # hard right: an upright sheet swings through a banked one
            swing = np.pi / 4 + np.pi / 2 * (1 - (1 - min(1.0, now / 2.6)) ** 2)
            wall = np.abs(g.x * np.cos(swing) + g.z * np.sin(swing)) < .36
            bank = np.abs(g.y - .55 * (g.x * np.sin(swing) - g.z * np.cos(swing))) < .3
            rgb[wall] = c["pink"]
            rgb[bank] = c["cyan"]
            rgb[wall & bank] = c["glare"]
        elif act == 2:  # the tunnel mouth goes back over the bus as another bus comes through it
            mouth = .85 - 1.8 * min(1.0, now / 2)
            tail = 1.2 - 2.3 * np.clip((now - .4) / 2.4, 0, 1)
            rgb[(g.z > max(-.7, mouth)) & (g.z < tail)] = c["sodium"]
            rgb[(np.abs(g.z + 1.5 - 1.1 * now) < .2) & (g.x < 0) & (g.y < .35)] = c["cyan"]
            rgb[np.abs(g.z - mouth) < .2] = c["glare"]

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
    for i, (hit, glow, tone) in enumerate(zip(st["windows"], st["glow"], st["tone"])):
        if glow <= .03:
            continue
        open_ = np.clip(2 * tone - .3, 0, 1)
        tint = c["window"] + (c["glare"] - c["window"]) * np.clip(2 * tone - .5, 0, 1) * quiet ** 2  # amber when it's quiet
        if i % 3 != 1:  # the blind. The middle windows have no posts, so they keep both rails
            hit = hit[g.y[hit] < -.1 + 1.25 * open_]
        shine = glow * quiet * alive * s.hero_light
        rgb[hit] = rgb[hit] * (1 - glow) + tint * shine
        if late and moving and s.since > 4:  # the other bus: the same note, across the aisle, blinds hung upside down
            hit = st["windows"][(i + 3) % 6]
            hit = hit[g.y[hit] > .1 - 1.1 * open_]
            rgb[hit] = rgb[hit] * (1 - glow) + c["pink"] * shine

    # --- the traffic light, last of all: it's what is left before a drop -------------------------
    if s.drop:
        st["go"] = 1.0
    st["go"] = max(0.0, st["go"] - beats / 8)
    red, amber, green = st["signal"]
    if st["go"] > 0:
        rgb[green] = c["green"] * min(1.0, 3 * st["go"])
    elif not moving and s.togo > .5:  # and even that goes out for the last half beat
        near = s.togo < 8 or ear.lift > .75
        rgb[amber if near else red] = c["sodium" if near else "red"] * (.25 + .75 * alive)
