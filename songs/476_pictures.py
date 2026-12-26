"""A click-lever picture viewer. The lever is one front post: a white block that's pushed down on every clap and springs
back, and each push turns a reel of eight little windows one notch. Every picture is two flat layers, tangerine on the front
face and sea green on the back face, with nothing lit between them, and they slide apart sideways to give it depth.
The singer is the lamp behind the slide: two eyepieces that jump to the pitch of each word. In a breakdown the two layers
come off the reel and drift through the cube as thin sheets. At the drop the lever jams down and the reel riffles:
two upright drums turning against each other, and at the next drop two flat ones that post slides to each other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Pictures - Tonite Only Remix", "artist": "Sneaky Sound System", "bpm": 128, "seconds": 393}
SWATCHES = {"tangerine": "#ff6a00", "sea": "#00c48c", "lamp": "#fff2d8", "card": "#7a2600"}
KNOBS = {"depth": Knob(1.0, 0.0, 2.0), "voice": Knob(1.0, 0.0, 1.5)}
PADS = {"click": Pad("fire", "lamp"), "riffle": Pad("hold", "tangerine")}
ROOFS = np.array([-0.2, 0.55, 0.1, 1.2, -0.45, 0.8, 0.25, -0.1], np.float32)


def front(i, u, v):
    """What's in front in picture i, over one face of the cube."""
    if i == 0:
        return v < -0.35 + 0.45 * np.cos(2.4 * u)  # a hill
    if i == 1:
        return v < ROOFS[(np.floor(u * 2.4).astype(int)) % 8]  # a skyline
    if i == 2:
        return np.abs(v - 0.9 * u) < 0.34  # a road going up
    if i == 3:
        return np.abs(u - 0.75) + 0.12 * v < 0.42  # a tree
    if i == 4:
        return (v > 0.15) & (np.abs(u) < 1.25 - v)  # a roof
    if i == 5:
        return (v + 1.3) < 1.7 * (u + 0.7)  # a sail
    if i == 6:
        return np.hypot(u + 1.0, v + 1.0) < 1.15  # a boulder
    return ((v * 2.0 + 0.35 * np.sin(4 * u)) % 1.0 < 0.40) & (v < 0.2)  # the sea


def behind(i, u, v):
    if i == 0:
        return np.hypot(u - 0.2, v - 0.95) < 0.72  # the sun
    if i == 1:
        return np.hypot(u + 0.8, v - 0.8) < 0.55  # the moon
    if i == 2:
        return np.abs(v + 0.8 * u - 0.5) < 0.22  # another road
    if i == 3:
        return (v < -0.6) | (np.abs(v - 0.45) < 0.12)  # ground and a cloud
    if i == 4:
        return np.abs(u) < 0.45  # a chimney's smoke
    if i == 5:
        return v < -0.78 + 0.25 * np.sin(5 * u)  # water
    if i == 6:
        return np.abs(u - 0.85) < 0.30  # a waterfall
    return np.abs(v - 0.95) < 0.34 - 0.35 * np.abs(u + 0.2)  # a bird


def setup(cube):
    g = Place(cube)
    near, far = np.flatnonzero(g.z > 0.80), np.flatnonzero(g.z < -0.80)
    top, base = np.flatnonzero(g.y > 0.80), np.flatnonzero(g.y < -0.80)
    turn = np.arctan2(g.y, g.x) / 6.2832 % 1.0
    return {
        "hero": Hero("voice", 280, 1100), "score": Score(), "at": g,
        "near": near, "far": far, "top": top, "base": base,
        "uv": [(g.x[k], g.y[k]) for k in (near, far)], "turn": [turn[near], turn[far]],
        "drum": [(np.flatnonzero(half), turn[half]) for half in (g.z > 0.12, g.z < -0.12)],
        "flat": [g.around[top], g.around[base]],
        "lever": (g.x > 0.75) & (g.z > 0.75), "eyes": [(g.x < -0.75) & (g.z > 0.75), (g.x > 0.75) & (g.z < -0.75), (g.x < -0.75) & (g.z < -0.75)],
        "n": 0, "since": 0.0, "clicked": 9.0, "pic": 0, "reel": 0.0, "push": 0.0, "speed": 0.0, "slide": 0.0,
        "way": 1, "eye": 0.5, "flare": 0.0, "drift": 0.0, "calm": 0.0, "jam": 0.0, "free": 0.0,
    }


def put(rgb, much, tint):
    """Add light only where there is some, which is far quicker than touching the whole cube."""
    i = np.flatnonzero(much > 0.004)
    rgb[i] += tint * much[i, None]


def render(f, rgb):
    s, c, k = f.state, f.colour, f.knob
    g, h = s["at"], s["hero"]
    m = s["score"].follow(f, h)
    ear, beats = m.ear, f.dt / m.span
    lamp, orange, sea = c["lamp"], c["tangerine"], c["sea"]
    alive = min(1.0, 4 * f.energy)

    # A push of the lever: the clap if there is one, on the beat, at most every other beat
    s["since"] += beats
    s["clicked"] += beats
    if ear.beat:
        s["since"] = 0.0
        s["n"] += 1
    if m.drop:
        s["n"], s["jam"], s["calm"] = 0, 1.0, 0.0
    n = s["n"]
    moving = m.drive > 0.45
    on_beat = s["since"] < 0.3 or s["since"] > 0.85
    click = moving and (ear.snap and on_beat and s["clicked"] > 1.5 or ear.beat and s["clicked"] > 2.6)
    if click or f.pad["click"].pressed:
        s["clicked"], s["push"] = 0.0, 1.0
        s["pic"] += 1
        s["way"] = -s["way"]
        s["slide"] = 0.0
    s["push"] *= np.exp(-beats / 0.40)
    s["slide"] += beats
    s["jam"] = max(0.0, s["jam"] - beats / 40)
    s["calm"] += ((1.0 if not moving else 0.0) - s["calm"]) * (1 - np.exp(-beats / 1.5))
    dropped = m.storm > 0.6 and m.drops > 0
    scene = (n // 32 + (m.drops > 1) * (m.drops - 1)) % 4 if dropped else -1
    riffle = m.since < 32
    if riffle:  # every other drop riffles the reels lying flat instead
        scene = 0 if m.drops % 2 else 2
    if f.pad["riffle"].held:
        scene = 0

    # The reel goes one notch per push, with the overshoot of a cheap plastic one. The riffle lets it run.
    goal = s["pic"] / 8
    if scene == 0 or riffle:
        s["free"] += beats * (0.36 if m.since < 8 else 0.20)
    gap = goal - s["reel"]
    s["speed"] += (gap * 260 - s["speed"] * 15) * min(f.dt, 0.02)
    s["reel"] += s["speed"] * min(f.dt, 0.02)
    if abs(gap) > 0.6 or f.discontinuity:
        s["reel"], s["speed"] = goal, 0.0
    reel = s["reel"] + s["free"]

    show = alive * (1 - s["calm"])
    parts = ((s["near"], orange, 0), (s["far"], sea, 1))

    def windows(angle, turned, wide):
        """Eight little windows round a disc, one brighter than the rest."""
        a = (angle - turned) * 8
        cell = np.abs(a % 1.0 - 0.5) < wide / 2
        which = np.floor(a).astype(int) % 8
        return cell * np.where(which == 1, 1.0, np.where(which % 2 == 0, 0.0, 0.30))

    if show > 0.02:
        if scene == 0:
            # The riffle: front and back reels run opposite ways, and every window has a picture in it
            # and each reel is a whole drum, half the cube deep
            for tint, j, (idx, angle) in ((orange, 0, s["drum"][0]), (sea, 1, s["drum"][1])):
                a = (angle + (reel if j else -reel)) * 4 % 1.0
                lit = a < 0.52
                edge = lit & (a > 0.42 if j == 0 else a < 0.10)
                rgb[idx] += tint * (lit * (0.90 + 0.25 * ear.thump) * show)[:, None]
                rgb[idx] += lamp * (edge * 0.8 * show)[:, None]
        elif scene == 2:
            # The reel laid flat: one on the floor, one on the ceiling, clicking against each other
            for idx, tint, angle, way in ((s["top"], orange, s["flat"][0], 1), (s["base"], sea, s["flat"][1], -1)):
                a = (angle - way * reel) * 8
                which = np.floor(a).astype(int) % 8
                lit = (a % 1.0 < 0.72) * np.where(which % 4 == 0, 1.0, np.where(which % 2 == 0, 1.0 if riffle else 0.42, 0.0))
                rgb[idx] += tint * (lit * (0.80 + 0.25 * ear.thump) * show)[:, None]
            if riffle:  # and a slide is posted from one to the other down each post, a new one every beat
                at = 1.05 - 2.1 * s["since"]
                slide = g.post & (np.abs(g.y - np.where(g.x * g.z > 0, at, -at)) < 0.26)
                rgb += np.where((g.x * g.z > 0)[:, None], orange, sea) * (slide * show)[:, None]
        elif scene == 3:
            # One slide at a time: a card steps through the cube, tangerine half in front, green behind
            step = (n % 8 + 1 - np.exp(-s["since"] * 9)) / 8 * 2.2 - 1.1
            card = np.abs(g.x - step) < 0.13
            other = np.abs(g.x + step) < 0.13
            put(rgb, card * (g.z > -0.1) * 1.0 * show, orange)
            put(rgb, other * (g.z < 0.1) * 1.0 * show, sea)
            put(rgb, (card & other) * ear.thump * show, lamp)
        elif scene == 1 or not (m.drops == 0 and m.opened < 32):
            # A picture: two flat layers that slide apart sideways, then hang there
            i = s["pic"] % 8
            apart = s["way"] * k["depth"] * (0.10 + 0.42 * (1 - np.exp(-s["slide"] / 1.6)))
            enter = 2.6 * np.exp(-s["slide"] * 9)  # the new one snaps in from above
            power = (1.0 if dropped else 0.55) + 0.20 * ear.thump
            for (idx, tint, j), (u, v) in zip(parts, s["uv"]):
                seen = (behind if j else front)(i, u + (apart if j else -apart), v - enter)
                rgb[idx] += tint * (seen * power * show * (0.8 if j else 1.0))[:, None]
        if m.drops == 0 and m.opened < 32 or scene < 0 and m.drops > 0 and n // 32 % 2:
            # Only the reel
            for (idx, tint, j), angle in zip(parts, s["turn"]):
                rgb[idx] = np.maximum(rgb[idx] * 0.25, tint * (windows(angle, reel, 0.55) * 0.85 * show * (0.45 if j else 1.0))[:, None])

    # A breakdown: the two layers come off the reel and drift through each other, thin as film
    if s["calm"] > 0.03:
        s["drift"] += beats / 32
        sway = np.cos(6.2832 * s["drift"])
        for tint, way in ((orange, 1), (sea, -1)):
            d = np.abs(g.z - way * 0.95 * sway + 0.22 * way * g.x)
            put(rgb, (d < 0.075) * 0.70 * s["calm"] * alive, tint)
        rgb[s["near"]] += orange * (front(s["n"] // 16 % 8, *s["uv"][0]) * 0.10 * s["calm"] * alive)[:, None]

    # The lever, down on the clap. After the drop it's jammed at the bottom, rattling.
    down = max(s["push"], 1.0 if s["jam"] > 0.2 else 0.0)
    place = 0.62 - 1.35 * down + 0.05 * ear.thump * (s["jam"] > 0.2)
    arm = s["lever"] & (np.abs(g.y - place) < 0.17)
    rgb[s["lever"]] *= 0.12
    put(rgb, arm * (0.55 + 0.45 * down) * max(show, 0.25 * alive), lamp)
    rgb *= m.light * (1 - (0.22 if dropped else 0.45) * h.shine)

    # The singer: eyepieces at the height of the word, on the three other posts
    if h.note:
        s["flare"], s["eye"] = 1.0, h.pitch
    s["flare"] *= np.exp(-beats / 0.7)
    s["eye"] += (h.pitch - s["eye"]) * (1 - np.exp(-beats / 0.6))
    glow = max(h.shine * (0.45 + 0.55 * h.level), 0.0) * alive * k["voice"] * m.hero_light
    if glow > 0.03:
        high = -0.55 + 1.2 * min(1.0, s["eye"] * 1.2)
        size = 0.15 + 0.13 * s["flare"]
        for post, sees in zip(s["eyes"], (1.0, 0.7, 0.35)):
            off = np.abs(g.y - high)
            rgb[post & (off < size + 0.10)] *= 0.05  # a dark rim, so it stands clear
            put(rgb, post * (off < size) * min(1.0, glow * (0.75 + 0.5 * s["flare"])) * sees, lamp)
    f.light("click", lamp, 0.2 + 0.8 * s["push"])
