"""Five stools and one key change. Five slim cool-white figures sit in a row along the front: the two outer ones
are the front posts, the three between them stand as blocks on the lower and upper front rails, and they sway
together. Each gets his own line under a small pale-gold spotlight on the top rail, and his voice fills him up
from the floor. A wind machine sends ripples of blue shirt back along the deep edges. In a chorus all five sing and
step from side to side, then in canon. They all know what's coming: on the key change everything goes up a
shade to hot ivory, five arms rise one after another, and five fists close and pull right down to the floor.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "I Want It That Way", "artist": "Backstreet Boys", "bpm": 99.03, "seconds": 213}
SWATCHES = {"white": "#c9dcff", "gold": "#ffb63c", "ivory": "#ffdf9c", "hot": "#ffd07a", "sky": "#2f62ff"}
SEATS = np.array([-0.92, -0.46, 0.0, 0.46, 0.92], np.float32)
SOLOS = (2, 0, 3, 1, 4)


def setup(cube):
    at = Place(cube)
    front = at.z > 0.70
    post = front & (np.abs(at.x) > 0.70)
    return {
        "hero": Hero("voice", 280, 1200), "score": Score(), "at": at, "front": front, "post": post,
        "rows": np.flatnonzero(front), "deep": np.flatnonzero(~front & (np.abs(at.x) > 0.7) & (np.abs(at.y) > 0.7)),
        "rear": np.flatnonzero(at.z < -0.7),
        "clock": 0.0, "beat": 0, "hit": 0.0, "tick": 0.0, "wild": 0.0, "voice": np.zeros(5), "wind": 0.0, "last": False,
        "lift": np.full(5, 0.3), "since": 0.0, "step": 0.0,
    }


def add(rgb, idx, tone, amount):
    on = np.flatnonzero(amount > 0.004)
    if len(on):
        rgb[idx[on]] += np.outer(amount[on].astype(np.float32), tone)


def render(f, rgb):
    s, c, h = f.state, f.colour, f.state["hero"]
    m = s["score"].follow(f, h)
    ear, at = m.ear, s["at"]
    if f.discontinuity:
        s["voice"][:] = 0
        s["lift"][:] = 0.3
        s.update(clock=0.0, beat=0, hit=0.0, tick=0.0, wild=0.0, last=False, since=0.0, step=0.0)
    step = f.dt / m.span
    s["clock"] += step
    s["since"] += step
    alive = min(1.0, 3 * f.energy)
    s["hit"] = 1.0 if ear.beat else s["hit"] * np.exp(-step / 0.45)
    s["tick"] = 1.0 if ear.snap else s["tick"] * np.exp(-step / 0.35)
    hit, tick = s["hit"], s["tick"]
    s["beat"] += ear.beat
    if m.drop:
        # The key change is the third chorus, or any that lands in the last part of the song
        far = f.track.elapsed / max(1.0, f.track.duration) if f.track and f.track.duration else 0.0
        s["last"] = m.drops >= 3 or far > 0.62
        s["since"], s["beat"], s["clock"] = 0.0, 0, 0.0
    s["wild"] += ((m.storm > 0.6) - s["wild"]) * (1 - np.exp(-step / (0.07 if m.storm > 0.6 else 1.5)))
    wild, calm = s["wild"], 1 - s["wild"]
    key = s["last"] and wild > 0.3
    scene = m.scene % 2 if m.drops else 0

    # --- who's singing. Each man's line lasts two bars.
    solo = SOLOS[s["beat"] // 8 % 5]
    want = np.zeros(5)
    want[solo] = h.level
    if wild > 0.5:
        want[:] = h.level
    s["voice"] += (want - s["voice"]) * (1 - np.exp(-step / np.where(want > s["voice"], 0.05, 0.5)))
    voice = s["voice"]

    # --- how tall each one is, and the fists
    fist = None
    if wild > 0.5:
        s["lift"][:] = 1.15
        turn = np.arange(5)
        low = np.zeros(5)
        bright = np.full(5, 0.55 + 0.35 * hit)
        if key:
            t = s["since"] % 16
            if t < 6:                                     # five arms, one after another
                s["lift"] = 0.42 + 0.73 * np.clip((t - 0.9 * turn) / 0.7, 0, 1)
                bright = 0.65 + 0.35 * np.clip(1.6 - np.abs(t - 0.9 * turn - 0.7), 0, 1)
            elif 12 <= t:                                 # five fists: close, hold, and pull down
                fist = 1.0 if t < 13.5 else 1.0 - 1.02 * min(1.0, (t - 13.5) / 1.2) ** 1.5
                bright[:] = 0.24
        elif scene == 1:                                  # in canon, there and back
            at_ = s["clock"] * 2 % 8
            now = at_ if at_ < 4 else 8 - at_
            bright = 0.30 + 0.70 * np.clip(1.3 - np.abs(turn - now), 0, 1)
            low = 0.0 * turn
    else:
        goal = 0.30 + 0.04 * hit + 0.80 * voice
        s["lift"] += (goal - s["lift"]) * (1 - np.exp(-step / 0.12))
        low = np.zeros(5)
        bright = 0.26 + 0.12 * hit * m.drive + 0.55 * voice
        if m.togo < 5:                                    # they sit back and wait for it
            bright = bright * (0.35 + 0.13 * m.togo)

    # --- the five, swaying. In a chorus they step to one side and back.
    sway = 0.10 * np.sin(np.pi * s["clock"] / 2)
    aim = 0.0 if wild < 0.5 or key and fist is not None else (0.16, 0.0, -0.16, 0.0)[s["beat"] % 4]
    s["step"] += (aim - s["step"]) * (1 - np.exp(-step / 0.12))
    idx = s["rows"]
    x, up, post = at.x[idx], at.up[idx], s["post"][idx]
    lean = x - s["step"] - sway * (up - 0.15)
    who = np.clip(np.rint(lean / 0.46) + 2, 0, 4).astype(int)
    who = np.where(post, np.where(x > 0, 4, 0), who)
    away = np.where(post, 0.0, np.abs(lean - SEATS[who]))
    slim = 0.075 + 0.03 * hit * m.drive + 0.025 * wild + 0.03 * key
    body = (away < slim) & (up < s["lift"][who]) & (up >= low[who])
    tone = c["ivory"] if key else c["white"]
    # Shirts: ripples run up the standing ones while the wind blows
    s["wind"] += step * (0.5 + 0.7 * m.drive)
    ripple = 0.72 + 0.28 * np.sin(14 * up - 5 * s["wind"] + 1.3 * who)
    # and in a chorus they billow: dark folds with hard sides roll up the two front posts
    fold = post & ((up * 2.5 - 0.5 * s["clock"]) % 1.0 < 0.34 * (wild > 0.5))
    ripple = np.where(fold, 0.10, ripple)
    add(rgb, idx, tone, body * bright[who] * ripple * alive)
    # Between the two outer men's shoulders, their open collars: gold on the beat
    if wild > 0.02:
        add(rgb, idx, c["hot"] if key else c["gold"], (body & (np.abs(up - 0.62) < 0.10)) * hit * 0.8 * wild)
        gaps = ~post & (away > slim + 0.05) & (up > 0.9)
        add(rgb, idx, c["gold"], gaps * tick * 0.75 * wild)   # the snare lights the space between them
        floor = ~post & (away > slim + 0.05) & (up < 0.1)
        add(rgb, idx, c["sky"], floor * (0.35 + 0.4 * hit) * wild)
    else:
        # Fingers click on the snare: a glint at every seat
        add(rgb, idx, c["gold"], (~post & (away < 0.05) & (up < 0.1)) * tick * 0.6)

    # --- the wind machine: shirt-blue ripples blown to the back
    deep = s["deep"]
    gust = np.sin(7 * at.z[deep] + 5 * s["wind"] + 2 * at.lane[deep]) > (0.72 - 0.17 * wild)
    add(rgb, deep, c["ivory"] if key else c["sky"], gust * (0.28 + 0.35 * wild + 0.3 * hit * wild) * alive)
    rear = s["rear"]
    add(rgb, rear, c["sky"], (np.abs((at.x[rear] / 0.46 + 0.5) % 1.0 - 0.5) < 0.12) * (0.25 + 0.3 * wild) * alive)
    rgb *= m.light

    # --- the hero: the voice under its own small spotlight
    glow = m.hero_light * alive
    if calm > 0.02:
        there = SEATS[solo] * 0.96
        lamp = (up > 0.90) & (np.abs(x - there) < 0.13 + 0.10 * h.level)
        add(rgb, idx, c["gold"], lamp * (0.55 + 0.45 * h.level) * calm * glow)
        pool = (up < 0.09) & (np.abs(x - there) < 0.10 + 0.24 * voice[solo])
        add(rgb, idx, c["gold"], pool * (0.25 + 0.6 * voice[solo]) * calm * glow)
        # Whoever sings, the outer two hum along with him, soft gold up the inside of the posts
        hum = post & (np.abs(up - 0.10 - 0.80 * h.level) < 0.05)
        add(rgb, idx, c["gold"], hum * h.shine * 0.9 * calm * glow)
    if wild > 0.02:
        # All five together: heads thrown back, a gold crown on each that opens with the line
        crown = (up > 0.86) & (away < 0.06 + 0.12 * h.level) & (s["lift"][who] > 0.9)
        add(rgb, idx, c["hot"] if key else c["gold"], crown * (0.3 + 0.7 * h.level) * wild * glow)
    if fist is not None:
        grip = 0.17 - 0.08 * min(1.0, (s["since"] % 16 - 12) / 1.2)
        hand = (np.abs(up - fist) < 0.09) & (away < grip)
        trail = post & (up > fist) & (up < fist + 0.5)
        add(rgb, idx, c["hot"], trail * 0.6 * glow)
        add(rgb, idx, c["ivory"], hand * 1.3 * glow)
    np.clip(rgb, 0, 1, out=rgb)
