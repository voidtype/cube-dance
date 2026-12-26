"""A wheel of clasped hands. A green link and a gold link meet halfway up one post, then on the next, until
all four hold a pair and the circle is closed. On every off-beat the hands grip: the two colours slide into
each other, and the whole wheel rocks the other way. The singer goes round it, each word warming the next
pair to cream. A chorus adds red links and swings the ring down and up over everyone's heads, where it runs
right round the top; after eight bars it becomes two great hoops hooked through each other, then two rings
turning opposite ways. The bass rolls along the ground underneath.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Could You Be Loved", "artist": "Bob Marley & The Wailers", "bpm": 103.29, "seconds": 240}
SWATCHES = {"green": "#12d63c", "gold": "#ffbe14", "red": "#ff1a14", "cream": "#fff0c8", "ground": "#0b6b2a"}
KNOBS = {"singer": Knob(1.0, 0, 1.4), "rock": Knob(1.0, 0, 2)}
PADS = {"grip": Pad("fire", "gold"), "swing": Pad("fire", "red")}
LINKS = 18
JOIN = (0, 2, 1, 3)  # the order the pairs join in


def setup(cube):
    g = Place(cube)
    p = cube.xyz.astype(np.float32)
    level = np.abs(p[:, 1]) > 0.9
    middle = np.minimum(np.abs(p[:, 0]), np.abs(p[:, 2]))  # metres from the middle of its own side
    upright = np.abs(p[:, [0, 2]]).min(axis=1) > 0.9
    # which hand a strip belongs to: the two on each pole of the truss take one each, like fingers
    outer = (np.abs(p[:, 0]) > np.abs(p[:, 2])) ^ (np.abs(p[:, 0]) > 1.15)
    return {"voice": Hero("voice", 280, 1200), "stab": Hero("stab", 350, 1600), "bass": Hero("bass"),
            "score": Score(fade=False), "at": g, "p": p, "middle": middle, "outer": outer,
            "floor": level & (p[:, 1] < 0) & ~upright, "upright": upright & ~level,
            "a": np.array([0.0, 0.0]), "b": np.array([-1.1, 0.0]), "two": 0.0, "turn": 0.6, "grip": 0.0,
            "side": 1.0, "rock": 0.0, "phase": 0.0, "word": 0, "warm": np.zeros(4), "swing": 99.0, "shift": 0.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    voice, stab, bass, g, p = st["voice"], st["stab"], st["bass"], st["at"], st["p"]
    s = st["score"].follow(f, voice)
    ear, beats = s.ear, f.dt / s.span
    stab.hear(f.audio, ear, f.dt, s.span)
    bass.hear(f.audio, ear, f.dt, s.span)
    y = p[:, 1]
    chorus = s.drops > 0 and s.storm > 0.6

    # the off-beat: halfway between two beats, or a guitar chop away from the beat
    phase = float(f.audio.beat)
    off = st["phase"] < 0.5 <= phase < 0.8 and f.energy > 0.05
    st["phase"] = phase
    if off or f.pad["grip"].pressed:
        st["side"], st["grip"] = -st["side"], 1.0
        st["shift"] += -1.0 if f.reverse else 1.0
    st["grip"] *= np.exp(-beats / 0.38)
    st["rock"] += (st["side"] - st["rock"]) * (1 - np.exp(-beats / 0.16))
    st["turn"] += beats * TAU / (32 if chorus else 128)
    st["swing"] += beats
    if s.drop or f.pad["swing"].pressed:
        st["swing"] = 0.0

    # --- where the wheel goes: height and lean, for one ring or two
    mode = (s.drops - 1 + s.scene) % 3 if chorus else -1
    goal_a, goal_b, two = {-1: ((0, 0), (0, 0), 0), 0: ((1.12, 0.10), (1.12, 0.1), 0),
                           1: ((0, 0.72), (0, 0.72), 1), 2: ((0.55, 0.0), (-1.12, 0.0), 1)}[mode]
    if st["swing"] < 1.1:  # down first, then up
        goal_a = (-1.15, 0.45)
    ease = 1 - np.exp(-beats / 0.75)
    st["a"] += (np.array(goal_a) - st["a"]) * ease
    st["b"] += (np.array(goal_b) - st["b"]) * ease
    st["two"] += (two - st["two"]) * ease
    joined = min(4, 1 + s.opened // 8) if not s.drops else 4
    here = np.isin(g.quarter, JOIN[:joined])
    red = min(3, s.drops)  # one more red link in each group with every chorus

    grip, apart = st["grip"], 0.17 * (1 - st["grip"])
    thick = 0.46 + 0.75 * np.exp(-st["swing"] / 0.9)
    beat = min(1.0, 0.50 + 0.50 * grip + np.exp(-st["swing"] / 2))
    for j, (ring, on) in enumerate(((st["a"], 1.0), (st["b"], st["two"]))):
        if on < 0.03:
            continue
        way = st["turn"] if j == 0 else np.pi / 2 - st["turn"] * (1 if mode == 1 else -1)
        lean, sway = ring[1], 0.10 * st["rock"] * k["rock"]
        slope = (np.cos(way) * lean + sway) * p[:, 0] + (np.sin(way) * lean - sway) * p[:, 2]
        v = y - ring[0] - slope
        near = np.abs(v) < thick
        # On a post the hands reach from above and below, on different strips, and slide past each other
        up = st["upright"] & here
        top_hand = up & st["outer"] & (v > apart - 0.16) & (v < apart + thick)
        low_hand = up & ~st["outer"] & (v < 0.16 - apart) & (v > -apart - thick)
        # Along a side the same links lie end to end
        link = np.floor((g.around * LINKS - st["shift"] * 0.5 * (1 - 2 * j))).astype(int)
        held = ((g.around * LINKS - st["shift"] * 0.5 * (1 - 2 * j)) % 1.0) < 0.62 + 0.30 * grip
        flat = near & (np.abs(v) < 0.26) & ~st["upright"] & held & here
        reds = flat & (link % 6 < red) & (link % 2 == 0)
        power = beat * on
        rgb[top_hand | flat & (link % 2 == 0) & ~reds] += c["green" if j == 0 else "gold"] * power
        rgb[low_hand | flat & (link % 2 == 1)] += c["gold" if j == 0 else "red"] * power
        rgb[reds] += c["red"] * power
        if red and j == 0:  # the red pair: a clasp round the middle of the grip
            clasp = up & (np.abs(v) < 0.08 + 0.03 * red)
            rgb[clasp] = c["red"] * (0.35 + 0.65 * grip)
        # the singer warms one pair after another
        warm = st["warm"][g.quarter] * (top_hand | low_hand | flat) * on * k["singer"]
        rgb *= (1 - 0.75 * np.minimum(warm, 1))[:, None]
        rgb += c["cream"] * warm[:, None]

    st["warm"] *= np.exp(-beats / 0.5)
    if voice.note:
        st["word"] += 1
        st["warm"][st["word"] % 4 if joined == 4 else JOIN[st["word"] % joined]] = 1.0
    elif voice.on:
        at = st["word"] % 4 if joined == 4 else JOIN[st["word"] % joined]
        st["warm"][at] = max(st["warm"][at], 0.75 * voice.level)

    # --- the bass rolls along the ground, out from the middle of each side
    if joined > 1 or s.opened > 4:
        roll = st["floor"] & (st["middle"] < 0.12 + 0.62 * bass.level)
        rim = roll & (st["middle"] > 0.02 + 0.62 * bass.level)
        rgb += c["ground"] * (roll * (0.35 + 0.5 * bass.level))[:, None]
        rgb += c["gold"] * (rim * 0.6 * bass.level)[:, None]

    np.clip(rgb, 0, 1, out=rgb)
    f.light("grip", c["gold"], 0.2 + 0.8 * grip)
    f.light("swing", c["red"], 0.2 + 0.8 * s.storm)
