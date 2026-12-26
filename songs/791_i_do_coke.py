"""One white line on the top front edge, on a cube made of black mirror. Loose powder is tapped neat by a razor, a
rolled green note hoovers it up from left to right, and it's laid out again, shorter and sooner each time.

At the drop there's no waiting: the line, gone, the line, gone. The snare chops it into pieces, and what goes up at
the right-hand end comes back as the rush: rings of icy glare growling out from that corner over the whole frame with
the bass. The line moves to the two front posts, then all round the front square, then down the rails from the back.
Afterwards, in the comedown, a single red drip creeps down the front right post."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "I Do Coke", "artist": "Kill The Noise/Feed Me", "bpm": 107, "seconds": 226}
SWATCHES = {"powder": "#fbfdff", "ice": "#38b6ff", "glare": "#0a48e0", "note": "#4dff62", "tip": "#d8ff9a",
            "blood": "#ff0820"}
TOP, FOOT, LEFT, RIGHT = (3, 7), (1, 5), (1, 3), (5, 7)
SQUARE = ((1, 3), (3, 7), (7, 5), (5, 1))  # the front, clockwise from the bottom left
DEPTH = ((2, 3), (6, 7), (0, 1), (4, 5))  # from the back towards the crowd
QUIET = (8, 8, 6, 4, 4, 3)  # beats from one line to the next in a breakdown, then two


def setup(cube):
    at = Place(cube)
    lanes = {}
    for a, b in {TOP, FOOT, LEFT, RIGHT, *SQUARE, *DEPTH, (3, 1), (7, 3)}:
        idx, along = cube.route(a, b)
        clump = np.floor(along * 40).astype(int)
        lanes[a, b] = (idx, along.astype(np.float32), at.grain[idx], cube.rng.random(41).astype(np.float32)[clump])
    return {
        "hero": Hero("bass"), "score": Score(), "at": at, "lanes": lanes,
        "rush": np.linalg.norm(cube.xyz - cube.corner_xyz[7], axis=1).astype(np.float32),
        "front": at.z > 0.8, "nose": np.linalg.norm(cube.xyz - cube.corner_xyz[7], axis=1) < 0.42,
        "clock": 0.0, "round": 0, "length": 2.0, "neat": 0.0, "chop": 0.0, "blade": 0.0, "spot": 0.3, "wave": 0.0,
        "hit": 0.0, "drip": 0.0, "bled": False, "dust": 0.0, "loud": False, "high": 0.0,
    }


def _lay(rgb, lane, tint, start, end, gain=1.0, rough=0.0, chop=0.0):
    """Powder on one edge between two places along it. Rough is loose and clumpy, chopped has gaps cut through it."""
    idx, along, grain, clump = lane
    on = (along >= start) & (along <= end)
    if rough > 0.01:
        on = on & (0.5 * grain + 0.5 * clump > 0.62 * rough)
    if chop > 0.05:
        on = on & ((along * 5 + 0.12) % 1.0 > 0.42 * min(1.0, 1.6 * chop))
    rgb[idx] += tint * (on * gain)[:, None]


def _snort(f, rgb, s, pair, u, end, gain=1.0, rough=0.0, chop=0.0, back=0.0, tint="powder"):
    """One line, u of the way through being hoovered. Under zero it just lies there."""
    c, lane = f.colour, s["lanes"][pair]
    head = u * (end + 0.1)
    _lay(rgb, lane, c[tint], max(0.0, head), end, gain, rough, chop)
    if back > 0:  # the mirror's cold ghost of where it was
        _lay(rgb, lane, c["glare"], 0.0, end, back)
    if 0 <= u < 1:
        idx, along = lane[:2]
        behind = head - along
        rgb[idx] *= 1 - ((behind > 0) & (behind < 0.24))[:, None]
        rgb[idx] += c["note"] * ((behind > 0) & (behind < 0.24))[:, None] * (0.95 * gain)
        rgb[idx] += c["tip"] * (np.abs(behind) < 0.035)[:, None] * (1.0 * gain)


def render(f, rgb):
    s, c, at = f.state, f.colour, f.state["at"]
    bass = s["hero"]
    song = s["score"].follow(f, bass)
    ear, beats = song.ear, f.dt / song.span
    if f.discontinuity:
        s.update(clock=0.0, round=0, length=2.0, neat=0.0, chop=0.0, blade=0.0, hit=0.0, drip=0.0, bled=False, loud=False, high=0.0)
    alive = min(1.0, 3 * f.energy)
    for name, fall in (("blade", 0.35), ("hit", 0.6), ("chop", 1.3)):
        s[name] *= np.exp(-beats / fall)
    intro = f.track is not None and f.track.phrase is not None and f.track.phrase.kind == "intro"
    loud = song.drive > 0.5 and not intro or song.since < 20
    if loud != s["loud"] or song.drop:
        s.update(loud=loud, clock=0.0, round=0, neat=0.0, chop=0.0)
    s["high"] += (loud - s["high"]) * (1 - np.exp(-beats / (0.05 if loud else 1.5)))
    high = s["high"]
    # Before a drop there's less and less left on the mirror
    left = float(np.clip((song.togo - 0.5) / 9, 0, 1))
    s["clock"] += beats
    scene = (song.scene + (song.drops > 1)) % 4 if song.drops else 0

    if loud:
        # Laid on the beat, gone by the next one
        length = 2.0 if scene in (0, 2) else 1.0
        if (ear.beat and s["clock"] > length - 0.35) or s["clock"] > length + 0.3:
            s["clock"], s["round"], s["chop"] = 0.0, s["round"] + 1, 0.0
        if ear.kick:
            s["hit"] = 1.0
        if ear.snap and s["blade"] < 0.2:
            s["blade"], s["chop"], s["spot"] = 1.0, 1.0, 0.5 * (-1) ** s["round"]
        s["wave"] += beats * (0.7 + 1.5 * bass.level + 0.8 * bass.pitch)
        u = (s["clock"] - 0.40 * length) / (0.55 * length)  # still for a moment, then up it goes

        # --- the rush: rings of glare out of the corner where the line ends
        far = s["rush"]
        ring = (far * 1.15 - s["wave"]) % 1.0
        reach = np.clip((0.5 + 3.6 * bass.level - far) * 3, 0, 1)
        glow = (ring < 0.17 + 0.15 * bass.level) * reach
        crest = (ring > 0.93) * reach
        power = (0.20 + 0.70 * bass.level) * high * alive * (1 - 0.6 * s["front"] * (scene != 1)) * (0.3 + 0.7 * left)
        rgb += (c["glare"] * (0.9 * glow * power)[:, None] + c["ice"] * (1.1 * crest * power)[:, None]
                + c["ice"] * (glow * power * 0.45 * bass.pitch)[:, None])
        rgb *= 1 - 0.35 * s["hit"] * s["front"][:, None]  # the front clears for each new line

        # --- the line
        show, cut = high * (0.6 + 0.4 * left), s["chop"]
        if scene == 0:
            _snort(f, rgb, s, TOP, u, 1.0, show, 0, cut, 0.09)
            _snort(f, rgb, s, FOOT, u, 1.0, 0.30 * show, 0, cut, 0, "ice")  # its reflection
        elif scene == 1:
            odd = s["round"] % 2
            _snort(f, rgb, s, RIGHT if odd else LEFT, u, 1.0, show, 0, cut, 0.09)
            _snort(f, rgb, s, (7, 3) if odd else TOP, u - 0.5, 1.0, show, 0, cut)
            _lay(rgb, s["lanes"][LEFT if odd else RIGHT], c["glare"], 0, 1, 0.12 * show)
        elif scene == 2:
            for k, pair in enumerate(SQUARE):
                _snort(f, rgb, s, pair, 4 * u - k if u > 0 else -1, 1.0, show, 0, cut, 0.10)
        else:
            _snort(f, rgb, s, TOP, u, 1.0, show, 0, cut, 0.09)
            _snort(f, rgb, s, (5, 1), u, 1.0, show, 0, cut, 0.09)
            for pair in DEPTH:
                _snort(f, rgb, s, pair, u, 1.0, 0.7 * show, 0, cut)
        s["drip"], s["bled"] = 0.0, True
    else:
        # --- laying one out properly: loose, tapped, neat, gone
        step = QUIET[s["round"]] if s["round"] < len(QUIET) else 2
        if s["clock"] > step - 0.3 and ear.beat or s["clock"] > step + 0.3:
            s["clock"], s["round"], s["neat"] = 0.0, s["round"] + 1, 0.0
        if (ear.snap or ear.beat) and s["blade"] < 0.3:
            s["blade"] = 1.0
            s["neat"] = min(1.0, s["neat"] + 0.34)
            s["spot"] = -0.75 + 1.5 * ((0.62 * ear.beats) % 1.0)
        u = (s["clock"] / step - 0.55) / 0.42
        neat = max(s["neat"], np.clip(3 * s["clock"] / step, 0, 1))
        end = (0.98 - 0.06 * min(5, s["round"])) * (0.12 + 0.88 * left)
        show = (1 - 0.7 * high) * alive
        _snort(f, rgb, s, TOP, u, end, show, 1.25 * (1 - neat), 0, 0.10)
        _snort(f, rgb, s, FOOT, u, end, 0.30 * show, 1.25 * (1 - neat), 0, 0, "ice")
        if s["round"] >= 3:  # impatient now: it's on the posts as well
            _snort(f, rgb, s, LEFT, u + 0.2, end, 0.8 * show, 1 - neat, 0)
            _snort(f, rgb, s, RIGHT, u - 0.2, end, 0.8 * show, 1 - neat, 0)
        # powder drifting off the edge, down the frame
        s["dust"] += beats * 0.10
        fall = (at.up + s["dust"] * (0.6 + at.lane)) * 9
        motes = (at.grain > 0.80) * ((fall + 7 * at.lane) % 1.0 < 0.45)
        rgb += c["ice"] * (motes * at.up * (0.28 + 0.5 * ear.air) * show * left)[:, None]
        # and the breath held at the far end
        shell = np.abs((s["rush"] * 0.45 - 0.16 * s["clock"]) % 1.0 - 0.5) < 0.10
        rgb += c["glare"] * (shell * (0.25 + 0.5 * ear.voice) * show * left)[:, None]
        if s["bled"]:
            s["drip"] = min(1.15, s["drip"] + beats / 26)
            idx, along = s["lanes"][7, 5][:2]
            gone = s["drip"] - along
            red = (gone > 0) * (0.30 + 0.9 * np.exp(-np.maximum(gone, 0) / 0.07))
            inner = at.x[idx] > 0.9  # a thin one, on the outside strips
            rgb[idx] *= 1 - 0.8 * (red * inner > 0)[:, None]
            rgb[idx] += c["blood"] * (red * inner * show)[:, None]

    # --- the razor: a thin upright sheet through the whole cube at each tap
    if s["blade"] > 0.03:
        cut = np.abs(at.x - s["spot"]) < 0.035
        rgb[cut] = np.maximum(rgb[cut], c["powder"] * s["blade"] * (0.4 + 0.6 * left))
    if song.since < 3:  # the first line of a drop lights up everything it touches
        flare = np.exp(-song.since / 0.9)
        shell = np.abs(s["rush"] - 5.0 * song.since) < 0.5
        rgb += c["ice"] * (shell * flare)[:, None]
        rgb[s["nose"]] += c["powder"] * flare
    rgb *= 0.25 * song.light + 0.75 * song.hero_light if not loud else max(song.light, 0.35)
