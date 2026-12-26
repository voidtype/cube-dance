"""A swollen red sun goes down behind a dead mill. The frame cuts a huge flat disc on the crowd's side, and it
sinks a notch on every beat: across the top rail, down both front posts, into the floor. Tall chimneys stand in its
light, so copper only gets through between their shadows, and each snare throws the shadows over to a new slant.
The lead throws gold hoops off the sun's rim. Before the drop only a last red rim is left on the floor. It slips
under, and one sharp green flash races from there round the front. Then whole days go by in four bars each: one sun,
a sun meeting its reflection in the mill pond, suns on all four sides, a sun cut into slats."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mystic Sunset", "artist": "DJ Marky/S.P.Y", "bpm": 174.0, "seconds": 325}
SWATCHES = {"sun": "#ff1c08", "rim": "#ffb030", "copper": "#d8541c", "plum": "#5a0f4e", "green": "#18ff58"}
SIZE = 1.05  # the sun's radius, where the cube is 2 wide


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    # how far the green flash has to run, from the middle of the front floor rail, up the posts, to the top
    path = np.where(y > 0.78, 3 + (1 - np.abs(x)), np.abs(x) + (y + 1)) + 1.2 * (1 - z)
    side = np.where(np.abs(z) >= np.abs(x), x, z)
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "at": g, "x": x, "y": y, "z": z, "path": path,
            "side": side, "wall": 0.8 * x + 0.6 * z, "near": np.where(z > 0.7, 1.0, np.where(z > -0.7, 0.55, 0.35)).astype(np.float32),
            "clock": 0.0, "sun": 0.9, "slant": 0.4, "goal": 0.4, "flip": 1,
            "drift": 0.0, "hoops": [], "glint": 9.0, "kick": 0.0, "snare": 0.0, "low": False}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["hoops"], st["glint"], st["clock"] = [], 9.0, 0.0
    if s.drop:
        st["clock"], st["glint"], st["hoops"] = 0.0, 0.0, []
    st["clock"] += beats
    st["glint"] += beats
    alive = min(1.0, 3 * f.energy)
    storm, drive = s.storm, s.drive
    st["kick"] = 1.0 if ear.kick else float(st["kick"] * np.exp(-beats / 0.45))
    st["snare"] = 1.0 if ear.snap else float(st["snare"] * np.exp(-beats / 0.5))
    raging = storm > 0.6
    scene = (s.scene + 2 * (s.drops > 1)) % 4 if raging else 0

    # --- how high the sun is ---
    day = 16 if raging else 32
    now = st["clock"] % day
    if s.togo < 48:  # the last evening: down to a rim by the drop
        goal = 0.7 - 2.62 * (1 - s.togo / 48) ** 0.8
    elif now < 2:  # up it comes again
        goal = -2.2 + 3.2 * now / 2
    else:
        goal = 1.0 - 2.9 * (np.floor(now) - 1) / (day - 2)
    st["sun"] += (goal - st["sun"]) * (1 - np.exp(-beats / 0.12))
    sun = st["sun"] = float(st["sun"])
    low = sun < -1.75
    if low and not st["low"] and raging and s.since > 8:
        st["glint"] = 0.4  # every day ends with a smaller green one
    st["low"] = low

    # --- light between the chimneys ---
    if ear.snap and drive > 0.4:
        st["flip"] = -st["flip"]
        st["goal"] = st["flip"] * (0.45 + 0.4 * ((st["clock"] // 8) % 3) / 2)
    elif drive <= 0.4:
        st["goal"] = 0.7 * np.sin(f.t * 0.35)
    st["slant"] += (st["goal"] - st["slant"]) * (1 - np.exp(-beats / (0.22 if drive > 0.4 else 2)))
    st["slant"] = float(st["slant"])
    st["drift"] += beats * (0.03 + 0.09 * drive)
    lane = (1.35 * (st["wall"] + st["slant"] * (y + 1)) + st["drift"]) % 1.0
    wide = float(0.15 + 0.05 * storm + 0.06 * st["snare"])
    gap = np.clip((wide / 2 - np.abs(lane - 0.5)) * 25, 0, 1)
    dusk = 1.0 if s.togo > 48 else 0.15 + 0.85 * s.togo / 48  # shadows swallow the build
    lit = gap * (0.20 + 0.35 * drive + 0.40 * st["snare"] * drive) * dusk * st["near"]
    rgb += c["copper"] * (lit * alive)[:, None]
    rgb += c["plum"] * ((1 - gap) * alive * dusk * 0.17 * (1 - y) * 0.7)[:, None]

    # --- the sun ---
    size = SIZE + 0.09 * st["kick"] * drive
    across = st["side"] if scene == 2 else x
    far = np.sqrt(across * across + np.square(y - sun))
    disc = np.clip((size - far) * 22, 0, 1)
    if scene == 1:  # its reflection comes up to meet it
        far2 = np.sqrt(across * across + np.square(y + sun))
        disc2 = np.clip((size - far2) * 22, 0, 1)
        both = disc * disc2
        disc = np.maximum(disc, 0.6 * disc2)
    else:
        both = None
    # the frame is deep: the bass pushes the glow back along the side rails
    depth = float(1 - 1.0 * (0.2 + 0.8 * ear.rumble * max(drive, 0.3)))
    reach = np.where(z > 0.72, 1.0, np.where(z > depth, 0.5, 0.0)) if scene != 2 else 0.55 + 0.45 * (z > 0.72)
    slats = 3.2 if scene == 3 else 5.5
    cut = (sun - y > 0.08) & ((sun - y) * slats % 1.0 < (0.45 if scene == 3 else 0.28)) & st["at"].post
    body = disc * reach * np.where(cut, 0.0, 1.0)
    hot = np.clip(1 - (size - far) / 0.55, 0, 1)[:, None] * (0.25 + 0.3 * st["kick"])
    power = (0.62 + 0.38 * st["kick"] * drive) * alive
    rgb *= (1 - 0.9 * disc * (reach > 0))[:, None]  # the sun hides what's behind it
    rgb += (c["sun"] * (1 - hot) + c["rim"] * hot) * (body * power)[:, None]
    if both is not None:
        rgb += c["rim"] * (both * reach * (0.35 + 0.5 * st["kick"]) * alive)[:, None]
    rgb *= s.light

    # --- the green flash ---
    g = st["glint"]
    if g < 5:
        great = s.since < 6
        head = g * (2.4 if great else 1.6)
        behind = head - st["path"]
        tail = 3.4 if great else 0.9
        flash = np.clip(behind * 9, 0, 1) * np.clip(1 - behind / tail, 0, 1) ** 0.7
        flash *= 1.0 if great else (st["path"] < 2.0) * 0.8
        flash *= np.clip((5 - g) / 2.5, 0, 1)
        rgb *= (1 - flash)[:, None]
        rgb += c["green"] * flash[:, None]

    # --- the lead throws hoops off the rim ---
    if h.note:
        st["hoops"] = st["hoops"][-3:] + [[0.0, sun, h.pitch]]
    front = (z > 0.7) + 0.1 * (z <= 0.7)
    skin = np.clip(1.5 - np.abs(far - size) / 0.05, 0, 1) * h.shine * 0.9
    for one in st["hoops"]:
        one[0] += beats
        r = size + 0.9 * one[0] + 0.05
        ring = np.clip(1.5 - np.abs(np.sqrt(across * across + np.square(y - one[1])) - r) / 0.07, 0, 1)
        skin = np.maximum(skin, ring * float(np.exp(-one[0] / 0.6)))
    st["hoops"] = [o for o in st["hoops"] if o[0] < 3]
    rgb += c["rim"] * (skin * front * alive * s.hero_light)[:, None]
