"""The cloth that stops a bullet. Threads of electric violet and ice are strung tight across the front face,
over, under, over, so all you see on the frame is where each thread is tied, and the weave swaps on the beat.
A hot copper slug flies up from the back and hits. The blow shows at the four ends of the two threads it struck,
then runs away along the frame to the corners and dies, shoving the knots aside. Her voice strums single threads.
The chorus is a volley, a hit on every kick from a new place, and each snare spits squashed copper pennies down
the posts. Then the whole cloth is driven through to the back, trembles, and snaps flat. The second chorus
fires in pairs, in white-hot copper, and a last spray walks right across the cloth.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bulletproof", "artist": "La Roux", "bpm": 122.99, "seconds": 206}
SWATCHES = {"violet": "#7a14ff", "ice": "#8fe6ff", "copper": "#ff5a1c", "hot": "#ffd9b0", "dusk": "#2a0a78"}
# Where the slugs strike, across and up. Neighbours in the list are far apart.
HITS = np.array([(-0.45, 0.35), (0.5, -0.4), (0.1, 0.6), (-0.6, -0.5), (0.6, 0.45), (-0.15, -0.1), (0.35, 0.1), (-0.3, -0.65)])
THREADS = 9


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front = z > 0.70
    rail, post = front & (np.abs(y) > 0.7), front & (np.abs(x) > 0.7)
    ways = np.zeros((len(HITS), cube.n), np.float32)
    for i, (a, b) in enumerate(HITS):
        along, tall = np.abs(x - a), np.abs(y - b)
        d = np.where(rail & post, np.minimum(along, tall), np.where(rail, along, tall))
        back = 0.5 * (np.abs(np.sign(x) - a) + np.abs(np.sign(y) - b)) + 3 * (1 - z)
        ways[i] = np.where(front, d, back)
    knot = np.where(rail & ~post, x, np.where(post & ~rail, y, np.where(np.abs(x) > np.abs(y), y, x)))
    push = np.where(rail, x, y)
    return {
        "hero": Hero("voice", 330, 1300), "score": Score(), "at": at, "front": front, "ways": ways, "knot": knot, "push": push,
        "rail": rail, "post": post, "depth": ~front & (np.abs(x) > 0.7) & (np.abs(y) > 0.7) & (z > -0.75),
        "over": (z > 0.93).astype(np.float32),            # outer strips and inner strips take turns: over, under
        "blows": [], "shots": 0, "flip": 0, "strum": [], "pennies": [], "clock": 0.0, "hit": 0.0, "dent": 0.0, "speed": 0.0,
        "chorus": 0.0, "side": 1,
    }


def add(rgb, tone, amount):
    on = np.flatnonzero(amount > 0.004)
    if len(on):
        rgb[on] += np.outer(amount[on].astype(np.float32), tone)


def render(f, rgb):
    s, c, h = f.state, f.colour, f.state["hero"]
    m = s["score"].follow(f, h)
    ear, at, front = m.ear, s["at"], s["front"]
    if f.discontinuity:
        for name in ("blows", "strum", "pennies"):
            s[name].clear()
        s.update(clock=0.0, hit=0.0, dent=0.0, speed=0.0, chorus=0.0)
    step = f.dt / m.span
    s["clock"] += step
    alive = min(1.0, 3 * f.energy)
    s["chorus"] += ((m.storm > 0.6) - s["chorus"]) * (1 - np.exp(-step / (0.08 if m.storm > 0.6 else 1.5)))
    wild = s["chorus"]
    s["hit"] = 1.0 if ear.beat else s["hit"] * np.exp(-step / 0.4)
    hit = s["hit"]
    scene = m.scene % 4 if m.drops else 0
    second = m.drops > 1 or m.drops > 0 and m.scene >= 4
    beating = m.drive > 0.4
    slack = float(np.clip((6 - m.togo) / 5, 0, 1)) if m.togo < 90 else 0.0

    # --- who gets hit, and when
    def fire(power):
        i = s["shots"] % len(HITS)
        s["shots"] += 1
        s["blows"] = s["blows"][-5:] + [[0.0, i, power]]
    if ear.beat:
        s["flip"] += 1
        if m.drop:
            s["shots"] = 0
        if wild > 0.5:
            fire(1.0)
            if second or scene == 1:
                fire(0.9)
        elif beating and s["flip"] % 2 == 0:
            fire(0.6)
        if wild > 0.5 and scene == 2 and s["flip"] % 4 == 0 or m.drop:
            s["speed"] += 5.5                             # the whole cloth takes it
    elif wild > 0.5 and scene == 3 and ear.kick:
        fire(0.7)
    # The cloth as a spring: driven back, trembling, flat again
    s["speed"] += (-9 * s["dent"] - 1.5 * s["speed"]) * min(step, 0.1)
    s["dent"] = float(np.clip(s["dent"] + s["speed"] * min(step, 0.1), -0.3, 1.75))

    # --- the blow, running out along the threads
    wave = np.zeros(f.cube.n, np.float32)
    for one in s["blows"]:
        one[0] += step
        reach = 1.35 * one[0]
        wide = 0.13 + 0.06 * one[0]
        wave = np.maximum(wave, np.clip(1.5 - np.abs(s["ways"][one[1]] - reach) / wide, 0, 1) * (one[2] * np.exp(-one[0] / 1.1)))
    s["blows"] = [one for one in s["blows"] if one[0] < 3]

    # --- the cloth: knots along the front, over and under
    sag = (0.05 + 0.10 * (1 - m.drive)) * np.sin(3 * s["push"] + 0.8 * s["clock"])
    place = (s["knot"] + sag + 0.16 * wave * np.sign(s["push"]) + 1) * THREADS / 2
    thread = np.floor(place).astype(int)
    tied = np.abs(place - thread - 0.5) < 0.27
    odd = (thread + s["flip"]) % 2 == 0
    shown = tied & front & (np.abs(s["push"]) < 1.2 - 0.95 * slack)
    base = (0.24 + 0.14 * hit * m.drive + wild * (0.26 + 0.24 * hit)) * alive
    over = np.where(odd, s["over"], 1 - s["over"])
    violet = shown * odd * base * (0.45 + 0.75 * over)
    ice = shown * ~odd * base * (0.25 + 0.65 * over)
    away = 1 - 0.65 * min(1.0, max(0.0, s["dent"]))       # the front dims while the cloth is away at the back
    add(rgb, c["violet"], violet * away)
    add(rgb, c["ice"], ice * away)
    # Loose ends hang back along the four deep edges
    ends = s["depth"] & ((at.z * 4 + 0.5 * s["clock"]) % 1.0 < 0.25)
    add(rgb, c["dusk"], ends * (0.35 + 0.5 * wild) * alive)

    # --- the sheet itself, when the whole cloth is driven through the cube
    if abs(s["dent"]) > 0.06:
        sheet = 1 - s["dent"]
        add(rgb, c["ice"], np.clip(1.5 - np.abs(at.z - sheet) / 0.11, 0, 1) * 0.9)
        cone = (at.z > sheet) & s["depth"]
        add(rgb, c["violet"], cone * ((at.z * 5) % 1.0 < 0.5) * 0.8 * alive)

    # --- the slug, seen coming for half a beat before it lands
    phase = f.audio.beat if f.audio.bpm else s["clock"] % 1.0
    coming = beating and (wild > 0.5 or s["flip"] % 2 == 1)
    if coming and not (scene == 2 and wild > 0.5 and s["dent"] > 0.3):
        nose = -1.1 + 2.1 * phase
        tail = nose - at.z
        slug = (tail > 0) * np.clip(1 - tail / 0.4, 0, 1) * s["depth"]
        add(rgb, c["copper"], slug * (0.5 + 0.6 * wild) * alive)

    # --- impact: hot at the head, copper behind
    rgb *= (1 - 0.8 * np.clip(wave, 0, 1))[:, None]
    add(rgb, c["copper"], wave * 1.25)
    add(rgb, c["hot"], np.clip(wave - 0.55, 0, 1) * (1.6 if second else 1.0))

    # --- pennies: squashed flat, spat out by the snare, down the posts and off along the floor
    if ear.snap and (wild > 0.5 or beating and s["flip"] % 2):
        s["side"] = -s["side"]
        s["pennies"] = s["pennies"][-5:] + [[0.0, s["side"]]]
    for one in s["pennies"]:
        one[0] += step
        t = one[0]
        fall = 0.75 - 1.9 * t * t
        on = s["post"] & (np.sign(at.x) == one[1]) & (np.abs(at.y - fall) < 0.10)
        if t > 0.85:                                      # it lands and skids to the middle
            skid = 0.9 - 1.1 * (t - 0.85)
            on = s["rail"] & (at.y < 0) & (np.abs(at.x * one[1] - skid) < 0.11)
        add(rgb, c["copper"], on * np.clip(2.0 - t, 0, 1) * (0.7 + 0.6 * wild))
    s["pennies"] = [one for one in s["pennies"] if one[0] < 2]
    rgb *= m.light * (1 - 0.2 * h.shine)

    # --- the hero: her voice strums one thread at a time, both ends of it at once
    if h.note:
        s["strum"] = s["strum"][-3:] + [[0.0, float(np.clip(1.7 * h.pitch - 0.85, -0.8, 0.8))]]
    for one in s["strum"]:
        newest = one is s["strum"][-1]
        one[0] += 0.0 if newest and h.on else step
        glow = np.exp(-one[0] / 0.35)
        if glow < 0.03:
            continue
        shake = 0.02 * np.sin(40 * s["clock"]) * glow
        half = 0.08 + 0.05 * h.level * newest
        up_down = s["rail"] & (np.abs(np.abs(at.x) - abs(one[1]) - shake) < half)
        across = s["post"] & (np.abs(at.y - one[1] - shake) < half)
        add(rgb, c["ice"], (up_down | across) * glow * (0.5 + 0.6 * h.level) * m.hero_light * alive)
    np.clip(rgb, 0, 1, out=rgb)
