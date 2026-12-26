"""One big sneaker. A fat fluoro-orange lace is threaded eyelet by eyelet up the two front posts, left, right,
left, floppy while the bass is loose, over a white rubber sole on the floor rails that stomps left foot, right
foot with the kick. The drop yanks both ends: the crosses zip taut from the toe up and a big loopy bow flops out
over the top rail and down the posts, bouncing on its own weight. The second time the two laces run opposite ways."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sneakers", "artist": "Opiuo", "bpm": 110.0, "seconds": 316}
SWATCHES = {"lace": "#ff5a00", "under": "#ff0f6a", "rubber": "#fff1d8", "canvas": "#007a86", "metal": "#8ff6ff"}
ROWS = 5  # eyelets up each side


def setup(cube):
    g = Place(cube)
    left = np.where(g.x < 0, -1.0, 1.0)
    slant = np.clip((g.x - left * 0.885) / 0.115, -1, 1) * left * 0.32  # each cross leans into the shoe
    upright = (np.abs(g.x) > 0.75) & (np.abs(g.z) > 0.75)
    knot = np.abs(g.x) + 0.55 * (1 - g.z) + (1 - g.y)  # how far along the bow, from its knot over the DJ
    top = g.y > 0.75
    return {
        "hero": Hero("bass"), "score": Score(), "upright": upright.astype(np.float32),
        "row": (g.up * ROWS - slant).astype(np.float32), "side": (g.x > 0).astype(int), "up": g.up.astype(np.float32),
        "knot": knot.astype(np.float32), "bow": (top | upright).astype(np.float32),
        "sole": (g.y < -0.75).astype(np.float32), "y": g.y.astype(np.float32),
        "tread": (((np.abs(g.x) + np.abs(g.z)) * 5) % 1 < 0.72).astype(np.float32),
        "weave": ((knot * 7) % 1).astype(np.float32),
        "front": (0.55 + 0.45 * (g.z > 0)).astype(np.float32),
        "fore": (g.z > 0).astype(np.float32),
        "thread": 0.0, "haul": 0.0, "goal": 0.0, "wob": 0.0, "reach": 0.0, "speed": 0.0, "foot": 0,
        "stomp": np.zeros(2), "glint": 0.0, "taut": 0.0,
    }


def paint(rgb, mask, tone):
    rgb += np.multiply.outer(mask.astype(np.float32), tone)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, min(0.25, f.dt / s.span)
    if f.discontinuity:
        st.update(thread=0.0, haul=0.0, goal=0.0, reach=0.0, speed=0.0, glint=0.0)
        st["stomp"][:] = 0
    alive = min(1.0, 3 * f.energy)
    big = s.storm > 0.5
    second = s.drops >= 2
    scene = s.scene % 4 if big else 0
    beat_on = float(np.clip(1.6 * s.drive, 0, 1))
    pinch = float(np.clip((6 - s.togo) / 6, 0, 1))  # the breath before the yank

    # --- hands on the laces
    if ear.beat:
        st["thread"] += 1.0 if s.drive > 0.4 else 0.5
        if s.drive > 0.4:
            st["foot"] ^= 1
            st["goal"] += 2.0 if scene == 2 else 1.0
    if ear.kick and s.drive > 0.3:
        st["stomp"][st["foot"]] = 1.0
        st["speed"] += 3.2  # the bow is thrown up by every step
    if ear.snap:
        st["glint"] = 1.0
    st["stomp"] *= np.exp(-beats / 0.38)
    st["glint"] *= np.exp(-beats / 0.22)
    st["haul"] += (st["goal"] - st["haul"]) * (1 - np.exp(-beats * 5))
    st["wob"] += beats * (0.35 + 0.5 * h.level)
    if s.drop:
        st["taut"], st["reach"], st["speed"] = 1.0, 0.0, 0.0
    st["taut"] += ((0.7 if big else 0.0) - st["taut"]) * (1 - np.exp(-beats / 2.5))
    zipped = float(np.clip(s.since / 0.8, 0, 1)) if s.since < 40 else 1.0

    # --- the laces, on all four posts so the shoe is solid, brightest at the front
    slack = (0.25 + 0.85 * ear.rumble) * (1 - st["taut"])
    sag = slack * np.sin(5.0 * st["up"] - 6.283 * st["wob"] + 2.4 * st["side"])
    moving = big or s.drops > 0 and s.drive > 0.4
    haul = st["haul"] if moving else 0.0
    width = (0.70 if big else 0.62) * (1 - 0.55 * pinch)
    if moving:
        reach_a = reach_b = 1.05
    else:  # threading: up with one end, then up with the other, then start again
        n = st["thread"] % (3 * ROWS)
        reach_a, reach_b = min(n, ROWS + 0.4) / ROWS, np.clip(n - ROWS, 0, ROWS + 0.4) / ROWS
    lit = []
    for k, (way, reach) in enumerate(((1, reach_a), (-1 if second and big else 1, reach_b))):
        phase = st["row"] + sag - way * haul
        row = np.floor(phase)
        on = (phase - row < width) & ((row.astype(int) + st["side"] + k) % 2 == 0) & (st["up"] < reach)
        lit.append(on * st["upright"] * st["front"])
    if big and s.since < 1.6:
        lit = [one * (st["up"] < zipped) for one in lit]
    a, b = lit
    b = b * st["fore"]  # the back posts carry one lace only
    step = np.ones(len(a), np.float32)
    if scene == 1:  # a tap dance: only the foot that's down is lit
        step = np.where(st["side"] == st["foot"], 1.0, 0.22).astype(np.float32)
    power = alive * (0.55 + 0.45 * max(h.level, ear.thump))
    paint(rgb, a * step, c["lace"] * (1.15 * power))
    under = c["under"] if scene != 3 else c["metal"]
    paint(rgb, b * step * (1 - 0.8 * a), under * (0.95 * power))
    gap = st["upright"] * (1 - np.maximum(a, b)) * st["front"] * (st["up"] < zipped + 0.01)
    paint(rgb, gap, c["canvas"] * (alive * (0.19 if big else 0.12 * beat_on) * (1 - pinch)))
    # the end of the lace being pushed through, bright and hard
    if not moving:
        n = st["thread"] % (3 * ROWS)
        tip = n % ROWS if n < 2 * ROWS else ROWS - 0.5
        here = (np.abs(st["row"] - tip) < 0.45) & ((st["side"] + int(tip)) % 2 == 0)
        paint(rgb, here * st["upright"], c["rubber"] * (0.9 * alive))
    # the snare catches every metal eyelet at once
    eye = np.abs((st["row"] % 1.0) - 0.82) < 0.17
    paint(rgb, eye * st["upright"], c["metal"] * (st["glint"] * beat_on * (0.9 if big else 0.6)))

    # --- the sole: two feet
    foot = st["stomp"][st["side"]]
    rubber = st["sole"] * st["tread"] * (0.16 + 0.95 * foot)
    toe = (st["y"] < -0.75 + 0.55 * foot) * st["upright"] * foot
    paint(rgb, np.maximum(rubber, 0.8 * toe) * st["front"], c["rubber"] * (alive * max(0.25, beat_on) * (1 - 0.7 * pinch)))

    # --- the bow
    out = big and s.since > 0.7 and scene != 2
    goal = (1.35 + 0.4 * h.level) if out else 0.0
    st["speed"] += (38 * (goal - st["reach"]) - 4.2 * st["speed"]) * beats
    st["reach"] = float(np.clip(st["reach"] + st["speed"] * beats, 0, 2.6))
    rgb *= s.light * (1 - 0.55 * pinch)
    if st["reach"] > 0.05:
        far = st["reach"] - st["knot"]
        loop = (far > 0) * st["bow"]
        stripe = np.where((st["weave"] - 0.5 * st["wob"]) % 1.0 < 0.72, 1.0, 0.25)
        rgb *= (1 - 0.85 * loop)[:, None]  # it lies on top of everything
        paint(rgb, loop * stripe, c["lace"] * (1.25 * s.hero_light * alive * (0.7 + 0.3 * h.level)))
        paint(rgb, loop * ((far < 0.16) | (st["knot"] < 0.16)), c["rubber"] * (0.9 * s.hero_light * alive))
    if scene == 2:  # both ends loose, whipping round the top rails
        whip = ((st["knot"] * 1.5 - st["haul"] * 0.5) % 1.0 < 0.42) & (st["y"] > 0.75)
        paint(rgb, whip, c["lace"] * (1.1 * alive * s.hero_light))
