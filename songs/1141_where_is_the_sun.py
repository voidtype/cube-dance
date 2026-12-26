"""The stage sun has missed its cue. Black scenery flats slide across a slate-violet cube and a
stagehand's torch checks behind each one; a dull orange rim shows in a gap, and is hidden again.
Then the rope gives: a huge brass sun falls through the roof on the drop, thumps the floor and
swings across the front, throwing hard burnt-orange beams and knocking the flats down one post at a
time. Later it swings at the crowd, splits in two and rolls round the frame, or is crossed by a flat.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Where Is The Sun", "artist": "Joe Ford", "bpm": 172.0, "seconds": 259}
SWATCHES = {"slate": "#4a3f9e", "edge": "#a99cff", "torch": "#fff1cf", "rim": "#d9480a",
            "brass": "#ffae1a", "burn": "#ff5a08"}


def setup(cube):
    at = Place(cube)
    return {
        "hero": Hero("bass", 70, 300), "score": Score(), "at": at,
        "wide": (at.x + 0.62 * at.z).astype(np.float32),       # flats stand at a slant, so posts go one by one
        "face": np.where(at.z > 0.55, 1.0, 0.5).astype(np.float32),
        "front": at.z > 0.55, "stage": at.z > -0.55,
        "near": np.square((at.z - 0.8) * 0.55), "far": np.square((at.z + 0.85) * 0.55),
        "slide": 0.0, "goal": 0.0, "beam": 0.0, "aim": 0.0, "step": 0,
        "peek": 0.0, "side": 1.0, "spin": 0.0, "burn": 0.0, "clock": 0.0,
    }


def disc(g, x, y, r, z):
    """Distance inside a ball hung near one face, in half cube widths. Positive is inside.
    ``z`` is each light's squared distance from that face, worked out once."""
    return r - np.sqrt(np.square(g.x - x) + np.square(g.y - y) + z)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(goal=0.0, slide=0.0, peek=0.0, step=0, burn=0.0)
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    storm = float(np.clip(s.storm * 1.6 - 0.3, 0, 1))
    calm = 1 - storm
    # The nearer the cue, the less there is to see
    hold = float(np.clip((s.togo - 0.5) / 12, 0.10, 1)) if s.togo < 13 and s.since > 20 else 1.0

    # --- the search: flats shoved along on each beat, a torch on each snare --------------
    if ear.beat:
        st["step"] += 1
        st["goal"] += 0.30 if s.drive > 0.5 else 0.16
    if s.drive < 0.3:
        st["goal"] += 0.05 * beats
    st["slide"] += (st["goal"] - st["slide"]) * (1 - np.exp(-beats / 0.16))
    if ear.snap or ear.beat and s.drive < 0.5 and st["step"] % 2 == 0:
        st["aim"] = (-0.62, 0.30, -0.25, 0.70, 0.0)[st["step"] % 5]
    st["beam"] += (st["aim"] - st["beam"]) * (1 - np.exp(-beats / 0.22))
    if h.note and st["peek"] < 0.25:
        st["peek"], st["side"] = 1.0, -st["side"]
    st["peek"] *= np.exp(-beats / 1.3)
    if calm > 0.01:
        place = (st["slide"] + st["wide"]) / 0.95 % 1.0
        gap = (0.22 + 0.10 * s.drive) * (0.45 + 0.55 * hold)
        seen = place < gap
        lip = np.minimum(np.abs(place - gap), np.minimum(place, 1 - place)) < 0.035
        push = 0.34 + 0.42 * ear.thump * s.drive
        rgb += c["slate"] * (seen * st["face"] * push * calm * alive * hold)[:, None]
        rgb += c["edge"] * (lip * st["face"] * (0.30 + 0.35 * ear.thump) * calm * alive * hold)[:, None]
        # Something orange behind them. When the drums run on without the chorus it sinks, still lit.
        low = s.drive if s.drops and s.togo > 13 else 0.0
        glow = disc(g, 0.80 * st["side"] * (1 - low), 0.15 - 0.85 * low, 0.72 + 0.35 * low + 0.12 * ear.thump, st["near"])
        shown = (glow > 0) & seen & st["front"]
        ember = max(st["peek"], 0.95 * low)
        rgb[shown] = rgb[shown] * (1 - ember) + c["rim"] * (ember * calm * alive * hold)
        # The torch, held low in the middle of the stage: one hard thin wedge
        lean = np.arctan2(g.x, g.y + 1.25)
        ray = np.abs(lean - st["beam"]) < 0.135
        lamp = (0.75 + 0.25 * ear.crack) * calm * alive
        rgb[ray & st["front"]] = c["torch"] * (lamp * (0.5 + 0.5 * hold))
        spare = np.abs(lean + st["beam"]) < 0.09
        rgb += c["torch"] * (spare * ~st["front"] * 0.35 * lamp * hold)[:, None]

    # --- the sun ----------------------------------------------------------------------------
    if storm > 0.01:
        turn = s.since
        first = {1: 0, 0: 2}.get(s.drops % 2, 0) + (s.drops > 2)
        mode = (first + s.scene) % 4
        fall = min(1.0, turn / 0.75)
        growl = float(np.clip(h.level, 0, 1))
        st["spin"] += beats * (0.05 + 0.16 * growl) * (1 if mode % 2 == 0 else -1)
        st["burn"] += (growl - st["burn"]) * (1 - np.exp(-beats / 0.12))
        beat2 = np.pi * (turn - 0.75) / 2
        if turn < 0.75:                                        # through the roof
            suns = [(0.0, 1.35 - 1.95 * fall**2, 1.0)]
        elif mode == 0:                                        # swinging side to side on its rope
            suns = [(1.08 * np.sin(beat2), -0.62 + 0.60 * np.sin(beat2) ** 2, 0.86)]
        elif mode == 1:                                        # at the crowd and back
            suns = [(0.0, -0.10, 1.08 + 0.24 * np.sin(beat2))]
        elif mode == 2:                                        # two halves rolling round the frame
            a = np.pi * turn / 4
            sx, sy = 1.35 * np.cos(a), 1.35 * np.sin(a)
            sx, sy = np.clip(sx, -1, 1), np.clip(sy, -1, 1)
            suns = [(sx, sy, 0.66), (-sx, -sy, 0.66)]
        else:                                                  # all of it, and a flat sent across
            suns = [(0.0, 0.0, 1.24)]
        puff = 0.10 * ear.thump
        x0, y0, _ = suns[0] if len(suns) == 1 else (0.0, 0.0, 0.0)
        depth = np.max([disc(g, x, y, r + puff, st["near"]) for x, y, r in suns], axis=0)
        back = np.max([disc(g, -x, y, 0.80 * r + puff, st["far"]) for x, y, r in suns], axis=0)
        # The flats left standing go down post by post, a bar each, then the crew stands them up again
        place0 = (st["slide"] + st["wide"]) / 0.95 % 1.0
        order = np.array([2, 0, 1, 3])[g.quarter]
        down = np.clip((turn % 32) / 4 - order - 0.3, 0, 1) ** 2
        tall = 1 - 2 * down
        flats = ~st["front"] & (place0 < 0.36)
        rgb += c["slate"] * (flats * (g.y < tall) * (0.32 + 0.35 * ear.crack) * storm)[:, None]
        rgb += c["edge"] * ((np.abs(g.y - tall) < 0.07) * (down > 0) * (down < 1) * ~st["front"] * 0.9 * storm)[:, None]
        # Beams with hard sides, wider the more the bass opens, longer on every kick
        angle = np.arctan2(g.y - y0, g.x - x0) / (2 * np.pi)
        beam = (angle * 7 + st["spin"] * 7) % 1.0 < 0.14 + 0.22 * st["burn"]
        reach = -depth < 0.35 + 1.3 * max(ear.thump, 0.5 * growl)
        rgb += c["burn"] * (beam * reach * st["stage"] * (0.42 + 0.35 * st["burn"]) * st["face"] * storm)[:, None]
        body, behind = depth > 0, np.abs(back - 0.10) < 0.10
        if mode == 3 and turn > 0.75:                          # the flat crosses, and the sun comes back
            cross = -1.7 + 3.4 * (turn / 4 % 1.0)
            body &= np.abs(g.x - cross) > 0.42
        rgb[behind] = c["burn"] * (0.62 * storm)
        core = depth[body] > 0.24
        heat = 0.80 + 0.20 * ear.thump
        rgb[body] = np.where(core[:, None], c["brass"] * heat, c["burn"] * 0.95) * storm
        # Every snare throws a ring off its edge
        ring = 0.12 + 0.5 * (1 - ear.crack)
        rgb += c["torch"] * ((np.abs(depth + ring) < 0.07) * ear.crack * 0.8 * storm)[:, None]
        # It hits the floor: a bar of light runs out both ways along the boards and up the posts
        if 0.7 < turn < 3:
            out = (turn - 0.7) * 1.6
            far = np.abs(g.x) + np.maximum(g.y + 1, 0) + 0.6 * (1 - g.z)
            rgb += c["torch"] * ((np.abs(far - out) < 0.22) * max(0.0, 1.0 - 0.35 * turn))[:, None]
    rgb *= max(s.light, 0.0)
