"""One week in seven frosted doors. The street runs round the cube, a door as wide as each side, and today's
stands in front of the crowd: ribbed glass in its own shade of evening. A figure passes behind Monday's, two
stand in Tuesday's, and from Wednesday they lean into one while the lamp sinks lower night by night.

The guitar is a cream square of lamplight that hops to one of seven places round today's door. The bass drum
spills light under the door and the snare raps on its jambs. In the chorus the street runs, Monday to Sunday,
and rests. The drop is all the doors rushing by and skidding to a stop on Sunday: plain warm cream, two pairs
of feet up, nobody going anywhere. Later the top and bottom halves of the street run opposite ways.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "7 Days", "artist": "Craig David", "bpm": 165.98, "seconds": 237}
SWATCHES = {"mon": "#2f62c8", "tue": "#a3168a", "wed": "#ff5a12", "thu": "#d81f3c", "fri": "#00937f",
            "sat": "#5a22e0", "sun": "#ffc673", "lamp": "#fff0cf"}
DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
LAMP = np.array([1.2, 1.2, 1.2, 0.62, 0.15, -0.40, 1.2], np.float32)  # how high the light stands in each door
STOPS = ((-.86, -.35), (-.86, .42), (-.40, .88), (.40, .88), (.86, .42), (.86, -.35), (0, -.86))


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    ax, az = np.maximum(np.abs(x), 1e-3), np.maximum(np.abs(z), 1e-3)
    # Along the street: 0 in the middle of the front, 1 in the middle of the right side, -1 of the left
    street = np.where(az >= ax, np.where(z > 0, x / az, 4 - x / az), np.where(x > 0, 2 - z / ax, 6 + z / ax)) / 2
    street = np.where(street >= 2, street - 4, street).astype(np.float32)
    front = z > 0.68
    stops = [np.flatnonzero(front & (np.abs(x - a) < 0.21) & (np.abs(y - b) < 0.21)) for a, b in STOPS]
    return {"hero": Hero("lead", 330, 760), "score": Score(), "y": y, "street": street, "front": front,
            "side": np.abs(street), "stops": stops, "glow": np.zeros(7), "stop": 0,
            "to": 0.0, "pos": 0.0, "skid": 99.0, "walk": 0.0, "sway": 0.0, "feet": 0.0, "began": 0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, y = s.ear, dt / s.span, st["y"]
    alive = min(1.0, 0.12 + 3 * f.energy)
    storm, drive = s.storm, s.drive
    if f.discontinuity:
        st["glow"][:] = 0
        st["skid"], st["pos"] = 99.0, st["to"]

    # --- which day it is ---
    if s.drop:
        st["to"] += (6 - st["to"]) % 7  # it ends on Sunday
        st["pos"], st["skid"], st["began"] = st["to"], 0.0, ear.beats + 8  # and starts again after two bars
    st["skid"] = min(99.0, st["skid"] + beats)
    act = s.scene % 3
    if ear.beat and st["skid"] > 7.5:
        n = ear.beats - st["began"]
        if storm > 0.6 and act < 2:
            k = n % 16  # seven days, then Sunday goes on
            if k % 2 == 0 and k <= 12:
                st["to"] += (k // 2 - st["to"]) % 7
        elif n % (4 if storm > 0.6 else 8 if drive > 0.5 else 16) == 0:
            st["to"] += 1
    st["pos"] += (st["to"] - st["pos"]) * (1 - np.exp(-beats / 0.28))
    b = st["skid"]
    skid = 0.0
    if b < 12:
        skid = 10.0 * max(0.0, 1 - b / 3.2) ** 2.2 - (0.30 * np.exp(-(b - 3.2) / 1.6) * np.sin(2.0 * (b - 3.2)) if b > 3.2 else 0.0)
    pos = st["pos"] - skid

    # --- the doors ---
    street = st["street"]
    if storm > 0.6 and act == 1:  # the lower half of the street runs the other way
        street = np.where(y < 0, -street, street)
    q = street + np.float32(pos)
    d = np.floor(q + 0.5)
    v = (q - d) * 2  # across each door, -1 to 1
    day = d.astype(int) % 7
    av = np.abs(v)
    here = st["side"] < 0.5
    jamb = (av > np.where(here, 0.66, 0.82)) & (av < 0.93)
    fine = np.where(here, 0.62, 0.26)
    glass = jamb | ((av <= 0.66) & ((v * 6.5) % 1.0 < fine))

    # --- who's behind the glass ---
    st["walk"] = (st["walk"] + beats / 8) % 1.0
    st["sway"] += beats * np.pi / 4
    lean = 0.26 * np.sin(st["sway"])
    apart = 0.46 - 0.10 * ear.thump
    one = np.array([-1.3 + 2.6 * st["walk"], -apart, lean - .1, lean - .1, -lean - .1, lean - .1, 9], np.float32)
    two = np.array([9, apart, lean + .1, lean + .1, -lean + .1, lean + .1, 9], np.float32)
    shade = np.minimum(np.abs(v - one[day]), np.abs(v - two[day]))
    clear = np.clip((shade - 0.17) / 0.04, 0.04, 1)
    level = (LAMP[day] if b > 3.5 else 1.2) - y  # every lamp is up while they rush by
    lit = np.clip(level / 0.05, 0.03, 1)

    paint = np.stack([c[k] for k in DAYS])
    paint[6] = paint[6] * (1 + 0.15 * storm)
    away = np.where(here, 1.0, np.where(st["side"] < 1.5, 0.20 + 0.45 * storm, 0.12 + 0.28 * storm))
    pulse = 0.48 + 0.25 * (b < 3.5) + 0.22 * ear.rumble * drive + 0.30 * storm * (0.6 + 0.4 * ear.thump)
    rgb += paint[day] * (glass * clear * lit * away * pulse * alive)[:, None]
    # the lamp's own edge, where it's been turned down
    edge = (np.abs(level) < 0.05) & here
    rgb += c["lamp"] * (edge * (0.55 * alive))[:, None]

    # --- the drums: light under the door, a rap on the jambs ---
    spill = np.clip((-1 + 0.95 * ear.thump - y) / 0.05, 0, 1) * (av < 0.93) * ear.thump
    rgb += c["wed"] * (spill * drive * alive * np.where(here, 0.9, 0.35 + 0.3 * storm))[:, None]
    rap = jamb * ear.crack * drive * alive
    rgb += c["lamp"] * (rap * np.where(here, 0.45, 0.22))[:, None]

    # --- Sunday: two pairs of feet up on the front rails, tapping ---
    st["feet"] += ((ear.beats // 2 % 2) - st["feet"]) * (1 - np.exp(-beats / 0.2))
    tap = 0.09 * (2 * st["feet"] - 1)
    feet = np.minimum(np.abs(np.abs(v + 0.40 - tap) - 0.12), np.abs(np.abs(v - 0.40 + tap) - 0.12)) < 0.065
    feet = feet & here & (day == 6)
    rgb[feet] = c["sat"] * (0.9 * alive)

    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the guitar ---
    glow = st["glow"]
    glow *= np.exp(-beats / 1.1)
    if h.note:
        st["stop"] = (st["stop"] + (1 if h.pitch < 0.5 else 2)) % 7
        glow[st["stop"]] = 1.0
    elif h.on:
        glow[st["stop"]] = max(glow[st["stop"]], 0.75)
    for idx, g in zip(st["stops"], glow):
        if g > 0.04:
            rgb[idx] = rgb[idx] * (1 - g) + c["lamp"] * (1.15 * g * alive * s.hero_light)
