"""A small lime gecko on the wrong side of the ceiling. Four sticky toe-pads cling to the front of the frame, and
each note of the riff peels one off and slaps it down further along: plip, plip. Its wet footprints stay behind in
violet and jump on every kick, a pink tongue flicks out on the claps, and when the music stops it freezes. At the
drop something grabs it. It bolts to the back and leaves its tail, and the banded coral tail thrashes about on the
front by itself, whipped by every note. Later the gecko creeps back to look, and the second drop has two tails."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Gecko", "artist": "Oliver Heldens", "bpm": 125.0, "seconds": 282}
SWATCHES = {"lime": "#8cff00", "leaf": "#00b43c", "coral": "#ff3a22", "peach": "#ffb08a",
            "violet": "#5a14ff", "tongue": "#ff1e8c"}
RIM = 8.0  # once round the front: each side is 2 long, from the top left corner clockwise


def fade(beats, length):
    return float(np.exp(-beats / length))


def gap(p, q):
    """Signed way round from q to p, -4 to 4."""
    return (p - q + RIM / 2) % RIM - RIM / 2


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    p = np.where(np.abs(y) >= np.abs(x), np.where(y > 0, x + 1, 5 - x), np.where(x > 0, 3 - y, 7 + y)) % RIM
    front, back = np.flatnonzero(z > 0.7), np.flatnonzero(z < -0.7)
    mid = np.flatnonzero(np.abs(z) <= 0.7)
    # From the front corners along the side rails, then in from the back corners
    deep = np.where(z > -0.7, 1 - z, 2 + np.minimum(1 - np.abs(x), 1 - np.abs(y)))
    rest = np.concatenate((mid, back))
    return {"hero": Hero("stab", 180, 900), "score": Score(), "at": at,
            "front": front, "pf": p[front].astype(np.float32), "back": back, "pb": p[back].astype(np.float32),
            "mid": mid, "pm": p[mid].astype(np.float32), "zm": (0.5 + z[mid] / 1.4).astype(np.float32),
            "rest": rest, "deep": deep[rest].astype(np.float32),
            "pads": np.array([0.0, 0.78, 1.56, 2.34]), "from": np.array([0.0, 0.78, 1.56, 2.34]), "age": np.full(4, 9.0),
            "next": 3, "way": 1, "prints": [], "kick": 0.0, "clap": 0.0, "clap_age": 9.0, "waves": [],
            "tail": 1.0, "speed": 0.0, "home": 1.0, "wag": 0.0, "whip": 1, "hurt": 0.0, "lost": 0.0, "scene": 0}


def toes(gaps, size):
    """A fat round pad with a thin toe either side."""
    g = np.abs(gaps) / size
    return np.clip((1 - g) * 6, 0, 1) + np.clip(1 - np.abs(g - 1.5) / 0.17, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["prints"], st["waves"] = [], []
        st.update(lost=0.0, hurt=0.0, scene=0, tail=1.0, speed=0.0)
    alive, drive = float(min(1.0, 3 * f.energy)), float(s.drive)
    storm = float(np.clip((s.storm - 0.45) / 0.3, 0, 1))
    light, hero_light = float(s.light), float(s.hero_light)
    hold = 0.55 + 0.45 * float(np.clip(s.togo / 6, 0, 1))
    if s.drop:
        st["hurt"], st["home"], st["tail"] = 1.0, 1.0, 1.0
        st["prints"] = []
        st["speed"] = 5.0
    st["hurt"] *= fade(beats, 2.0)
    grabbed = s.drops > 0 and (s.since < 32 or storm > 0.5 and s.scene % 2 == 0)   # only the tail is left on the front
    st["lost"] += (float(grabbed) - st["lost"]) * (1 - fade(beats, 0.15 if grabbed else 1.5))
    away = st["lost"]
    if s.scene != st["scene"]:
        st["scene"], st["way"] = s.scene, -st["way"]

    st["kick"] = 1.0 if ear.kick or (ear.beat and drive > 0.6) else st["kick"] * fade(beats, 0.35)
    st["clap_age"] = 0.0 if ear.snap and st["clap_age"] > 0.8 and drive > 0.4 else st["clap_age"] + beats

    # --- a note: one foot lets go and slaps down further along
    st["age"] += beats
    if h.note:
        k = st["next"] if st["way"] > 0 else 3 - st["next"]
        st["prints"] = st["prints"][-6:] + [[float(st["pads"][k]) % RIM, 1.0]]
        st["from"][k] = st["pads"][k]
        st["pads"][k] += 0.78 * st["way"] * (2 if away > 0.5 else 1)
        st["age"][k] = 0.0
        st["next"] = (st["next"] - 1) % 4
        st["speed"] += (3.4 + 3.0 * h.level) * st["whip"]
        st["whip"] = -st["whip"]
        # nobody gets left behind
        middle = st["pads"].mean()
        st["pads"] += np.clip(middle + (np.arange(4) - 1.5) * 0.78 - st["pads"], -0.12, 0.12)

    # --- the hall behind: each kick runs from the front corners to the back
    if (ear.beat or ear.kick) and drive > 0.4 and (not st["waves"] or st["waves"][-1] > 0.6):
        st["waves"] = st["waves"][-2:] + [0.0]
    st["waves"] = [w + beats * 2.2 for w in st["waves"] if w < 4]
    rest = np.zeros(len(st["rest"]), np.float32)
    for w in st["waves"]:
        back = w - st["deep"]
        rest += np.where(back > 0, np.clip(1 - back / 0.8, 0, 1), np.clip(1 + back / 0.08, 0, 1))
    rgb[st["rest"]] += (c["violet"] + (c["coral"] - c["violet"]) * 0.7 * away) * (rest * (0.45 + 0.4 * storm) * drive * alive)[:, None]

    pf = st["pf"]
    front = np.zeros((len(pf), 3), np.float32)
    # --- wet footprints, jumping on the kick
    mark = np.zeros(len(pf), np.float32)
    for one in st["prints"]:
        one[1] *= fade(beats, 9.0)
        g = np.abs(gap(pf, one[0]))
        size = 0.13 + 0.22 * st["kick"]
        mark = np.maximum(mark, np.clip((size - g) * 14, 0, 1) * one[1])
    front += c["violet"] * (mark * (0.16 + 0.95 * st["kick"] * drive) * (1 - away) * alive)[:, None]

    # --- the tail, thrashing on its own
    st["home"] += beats * 0.12 * st["way"]
    st["speed"] += (-14.0 * (st["tail"] - st["home"])) * min(beats, 0.1)
    st["speed"] *= fade(beats, 1.1)
    st["tail"] += st["speed"] * min(beats, 0.1)
    st["wag"] += beats * (0.5 + 1.3 * drive)
    twitch = max(away, 0.0 if not s.drops else 0.5 * (1 - drive))
    if twitch > 0.02:
        tails = 2 if s.drops > 1 else 1
        long = (1.75 if tails == 1 else 1.35) * (0.6 + 0.4 * away)

        def tail(p, hot):
            q = gap(p, st["tail"]) / long
            if tails == 2:
                q2 = gap(RIM - p + 6.0, st["tail"]) / long     # the other one lies along the bottom, whipping the other way
                q = np.where(np.abs(q) < np.abs(q2), q, q2)
            bent = q + 0.24 * np.sin(3.2 * q - 6.283 * st["wag"])
            on = np.clip((1 - np.abs(bent)) * 12, 0, 1)
            band = np.clip(0.6 + 5 * np.sin(11 * bent), 0.06, 1)
            tip = np.clip(1 - np.abs(np.abs(bent) - 0.92) / 0.10, 0, 1)
            return on * band * hot, tip * hot

        hot = twitch * alive * (0.62 + 0.38 * st["kick"] * drive + 0.5 * st["hurt"])
        body, tip = tail(pf, hot)
        front += c["coral"] * body[:, None] + c["peach"] * (tip * 0.9)[:, None]
        body, tip = tail(st["pm"], hot)
        rgb[st["mid"]] += c["coral"] * (body * np.clip(st["zm"] * 1.3 - 0.2, 0, 1) * 0.9 * away)[:, None]

    # --- the tongue, out and back on a clap
    out = st["clap_age"] / 0.7
    if out < 1 and drive > 0.3:
        reach = 2.6 * np.sin(np.pi * out) ** 0.7
        nose = st["pads"][3 if st["way"] > 0 else 0] if away < 0.5 else st["tail"] + 4.0
        for way in ((st["way"],) if away < 0.5 else (-1, 1)):
            g = gap(pf, nose) * way
            line = (g > 0.2 if away < 0.5 else g > 0) * np.clip((reach - g) * 12, 0, 1)
            front += c["tongue"] * (line.astype(np.float32) * 0.85 * drive * alive)[:, None]

    front *= light * hold
    rgb *= light * hold

    # --- the gecko, last. On the front, or hiding round the back
    air = np.clip(st["age"] / 0.28, 0, 1)
    where = st["from"] + (st["pads"] - st["from"]) * air
    slap = np.exp(-np.maximum(st["age"] - 0.28, 0) / 0.35) * (air >= 1)
    breath = 0.72 + 0.12 * float(np.sin(1.2 * f.t))
    for place, much, into in ((pf, 1 - away, None), (st["pb"], away, st["back"])):
        if much < 0.03:
            continue
        green, white = np.zeros(len(place), np.float32), np.zeros(len(place), np.float32)
        for k in range(4):
            pad = toes(gap(place, float(where[k])), 0.17 + 0.09 * float(slap[k])) * (0.25 if air[k] < 1 else 1.0)
            green = np.maximum(green, pad * (breath + 0.4 * float(slap[k])))
            white = np.maximum(white, pad * float(slap[k]))
        tone = c["lime"] * (green * much * alive * hero_light)[:, None] + c["peach"] * (white * 0.35 * much * alive * hero_light)[:, None]
        if into is None:
            front *= (1 - 0.8 * np.clip(green, 0, 1) * much)[:, None]
            front += tone
        else:
            rgb[into] += tone * 0.8
    rgb[st["front"]] += front
