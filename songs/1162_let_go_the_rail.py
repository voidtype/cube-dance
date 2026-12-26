"""The stairwell shot: the camera pulls back while the lens pushes in. Square flights of chalk green
treads wind down the cube, and with every growl of the bass the whole well stretches: the bottom
rushes away while the top never moves an inch. Two white fists hold the front top rail all song long.
At the drop the banister lets go. Whole floors come loose on the kick, fall faster and faster down
the posts and slam into the bottom, and every other eight bars a red flight winds back up through
the green one. The fists stay put.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Abyss - VIP", "artist": "The Prototypes", "bpm": 175, "seconds": 285}
SWATCHES = {"chalk": "#7dffad", "well": "#0a7a48", "red": "#ff1420", "bone": "#f6fff0"}


def setup(cube):
    at = Place(cube)
    # Depth down the well: nothing at the front top rail, so stretching never moves it
    deep = ((1 - at.y) / 2 + 0.22 * (1 - at.z) / 2).astype(np.float32)
    tread = np.floor(at.around * 24) / 24
    gap = (at.around * 24 % 1 > 0.2) | at.post          # a riser between the treads of a flight
    front_rail = (at.z > 0.75) & (at.y > 0.78)
    finger = (np.abs(at.x) - 0.24) / 0.105              # four fingers a hand
    fists = front_rail & (finger > 0) & (finger < 4) & (finger % 1 < 0.72)
    return {"hero": Hero("bass"), "score": Score(), "at": at, "deep": deep,
            "turn": tread.astype(np.float32), "gap": gap.astype(np.float32),
            "fists": np.flatnonzero(fists), "rail": np.flatnonzero(front_rail & ~at.corner),
            "drop_y": ((1 - at.y) / 2).astype(np.float32), "floor": np.flatnonzero((at.y < -0.7) & (at.z > 0.6) & ~at.post & (np.abs(at.x) < 0.75)),
            "long": 2.2, "wind": 0.0, "wide": 0.2, "crack": 0.0, "falls": [], "torch": ((at.z > 0.6) * (0.4 + 0.6 * at.post)).astype(np.float32), "posts": at.post, "slam": 0.0, "red": 0.0, "lurch": 0.0}


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        m["falls"].clear()
        m["slam"] = m["crack"] = 0.0
    storm = s.storm * s.drive if s.since > 8 else s.storm
    hold = float(np.clip((14 - s.togo) / 10, 0, 1))      # the held breath before a drop

    def ease(name, to, up, down=None):
        m[name] += (to - m[name]) * (1 - np.exp(-beats / (up if to > m[name] else down or up)))

    # --- the lens: the well stretches with the bass and recovers
    ease("lurch", h.level * s.drive, 0.5, 2.0)
    ease("long", 1.7 + 0.8 * s.drive + (0.9 + 0.7 * storm) * m["lurch"] + 3.0 * hold, 0.5, 1.2)
    m["wind"] += beats * (0.03 + 0.10 * s.drive + 0.16 * storm) * (1 - 0.8 * hold)
    ease("wide", (0.10 + (0.05 + 0.07 * min(1, s.opened / 48)) * s.drive + 0.05 * m["lurch"] * s.drive) * (1 - 0.65 * hold), 0.2, 0.5)
    m["crack"] = 1.0 if ear.snap else m["crack"] * np.exp(-beats / 0.4)
    down = m["deep"] * m["long"]
    phase = (down + m["turn"] - m["wind"]) % 1.0
    flight = (phase < m["wide"]) * m["gap"]
    rate = alive * (0.42 + 0.4 * s.drive) * (1 - 0.6 * hold)
    # The far end of the well is in shadow; the front edge of each flight is chalk
    lip = phase < m["wide"] * 0.4
    shade = flight * rate
    rgb += (shade * ~lip)[:, None] * c["well"] * 1.3
    rgb += (shade * lip)[:, None] * c["chalk"]
    # The snare rakes the next flight down with a torch
    if m["crack"] * s.drive > 0.04:
        torch = ((phase > 0.5) & (phase < 0.5 + 0.55 * m["wide"])) * m["gap"] * m["torch"]
        rgb += (torch * (m["crack"] * s.drive * (1 - hold)))[:, None] * c["bone"]

    # --- a red flight winding the other way, every other scene of a drop
    ease("red", float(storm > 0.6 and (s.scene + s.drops) % 2 == 0), 0.5)
    if m["red"] > 0.03:
        back = (down - m["turn"] + 1.4 * m["wind"]) % 1.0
        up = (back < 0.20) * m["red"] * (0.55 + 0.45 * m["lurch"])
        rgb *= (1 - 0.9 * (up > 0.03))[:, None]
        rgb += up[:, None] * c["red"]

    # --- floors come loose and fall
    if s.drop:
        m["falls"] = [0.0, -0.35, -0.7]                  # three that weren't there before
    elif ear.kick and s.drive > 0.5 and s.togo > 2 and (s.opened > 32 or storm > 0.5) and len(m["falls"]) < 3:
        m["falls"].append(0.0)
    left = []
    for age in m["falls"]:
        age += beats / (1.6 if storm > 0.5 else 2.2)
        if age < 0:
            left.append(age)
        elif age < 1:
            left.append(age)
            far = 0.13 + age * age * 0.76               # clear of the top rail and the floor
            sheet = (np.abs(m["drop_y"] - far) < 0.03 + 0.05 * age) & m["posts"]
            rgb[sheet] = c["bone"] * (0.55 + 0.45 * storm)
        else:
            m["slam"] = max(m["slam"], 0.75)
    m["falls"] = left
    m["slam"] *= np.exp(-beats / 1.1)
    if m["slam"] > 0.04:
        rgb[m["floor"]] += m["slam"] * (0.35 + 0.35 * storm) * c["chalk"]
    rgb *= s.light

    # --- the banister, until it goes, and the hands that don't
    holding = alive * (1 - s.storm) * (0.16 + 0.12 * h.level)
    rgb[m["rail"]] = rgb[m["rail"]] * 0.35 + holding * c["chalk"] * s.hero_light
    rgb[m["fists"]] = c["bone"] * alive * (0.55 + 0.45 * max(m["lurch"], hold)) * max(0.35, s.hero_light)
    np.clip(rgb, 0, 1, out=rgb)
