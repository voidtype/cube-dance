"""Ski jumping at dusk. On the ramp, pairs of frost-white grooves lie across the cube on a steep slope and slide
by a notch each beat, while a crouched coral dot rushes down one front post and along the floor, then the other way.
The drop is the take-off: one white line in the middle of the front opens into a wide V of two skis that cuts
across the frame, leans with the wind and flexes on every kick, with lavender air streaming up under it. Behind,
the hill keeps falling away. She never lands: later the skis scissor, become a flight of chevrons, then roll right
over. The melody is the coral body, a block that hangs on the front top edge where each note is."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Fly While You're Still Free", "artist": "Mat Zo", "bpm": 124.04, "seconds": 316}
SWATCHES = {"frost": "#e8f6ff", "ice": "#5ea8ff", "wind": "#9a6cff", "dusk": "#2c3a9c", "coral": "#ff5a3c"}


def setup(cube):
    x, y, z = (v.astype(np.float32) for v in cube.xyz.T)
    g = Place(cube)
    ax, front = np.abs(x), z > 1.0
    stands = (ax > 1.0) & (np.abs(z) > 1.0)
    # the run: down the front left post, then along the front floor. Metres from its top, 99 elsewhere
    run = np.full((2, cube.n), 99.0, np.float32)
    for i, side in enumerate((-1, 1)):
        post = front & stands & (x * side > 0)
        run[i, post] = 1.35 - y[post]
        floor = front & (y < -1.0) & ~post
        run[i, floor] = 2.6 + 1.3 - side * x[floor]
        rise = front & stands & (x * side < 0)      # and off the lip at the far end
        run[i, rise] = 5.0 + (y[rise] + 1.35)
    streak = np.where(stands, y, np.where(np.abs(z) > 1.0, ax, z)).astype(np.float32)
    return {"hero": Hero("lead", 360, 1000), "score": Score(), "at": g, "x": x, "y": y, "ax": ax, "front": front,
            "right": x > 0, "run": run, "slope": (y + 0.42 * x + 0.22 * z).astype(np.float32),
            "streak": streak, "lane": g.lane.astype(np.float32), "grain": g.grain,
            "beam": front & (y > 1.0) & ~stands, "sill": front & (y < -1.0) & ~stands,
            "deep": np.where(front, 0.0, 1.0).astype(np.float32),
            "hill": np.log2(1.75 - y).astype(np.float32),
            "loud": 0.0, "slow": 0.35, "peak": 0.4, "power": 0.0, "air": 999.0, "beats": 0.0, "notch": 0.0,
            "slid": 0.0, "riders": [], "count": 0, "kick": 0.0, "flex": 0.0, "blow": 0.0, "falls": 0.0,
            "body": 0.0, "roll": 0.0, "notes": []}


def weigh(f, v, dt):
    """How hard the song is playing against its own loudest. True when it bursts out of a quieter stretch."""
    w = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(w).mean(axis=1)).mean())) if w is not None and len(w) >= 32 else 0.2 * f.energy
    v["loud"] += (now - v["loud"]) * (1 - float(np.exp(-dt / 0.12)))
    v["slow"] += (v["loud"] - v["slow"]) * (1 - float(np.exp(-dt / 4.0)))
    v["peak"] = max(v["peak"] * float(np.exp(-dt / 300)),
                    v["peak"] + (v["loud"] - v["peak"]) * (1 - float(np.exp(-dt / 1.5))), 0.15)
    ratio = v["loud"] / v["peak"]
    goal = float(np.clip((ratio - 0.45) / 0.3, 0, 1))
    v["power"] += (goal - v["power"]) * (1 - float(np.exp(-dt / (0.08 if goal > v["power"] else 0.8))))
    return ratio > 0.75 and v["loud"] > 1.4 * v["slow"] and v["air"] > 32


def ski(v, lean, half, wide, pivot):
    """One ski each side of the middle: brightness, and how far each light is below it."""
    right = v["right"]
    a, b = np.radians(np.clip(wide + lean, 2, 82)), np.radians(np.clip(wide - lean, 2, 82))
    ca, cb = float(np.cos(a)), float(np.cos(b))
    sa, sb = float(np.sin(a)), float(np.sin(b))
    off = v["ax"] * np.where(right, np.float32(ca), np.float32(cb)) - (v["y"] - pivot) * np.where(right, np.float32(sa), np.float32(sb))
    return np.clip((half - np.abs(off)) * 25, 0, 1), off


def render(f, rgb):
    v, c, dt = f.state, f.colour, f.dt
    h, g = v["hero"], v["at"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, float(dt / s.span)
    if f.discontinuity:
        v["riders"].clear(), v["notes"].clear()
        v.update(air=999.0, loud=0.0, slow=v["peak"], power=0.0, kick=0.0, flex=0.0)
    v["air"] = min(999.0, v["air"] + beats)
    v["beats"] += beats
    burst = weigh(f, v, dt)
    alive = float(min(1.0, 3 * f.energy))
    if burst or s.drop:
        v["air"], v["kick"], v["flex"] = 0.0, 0.0, 1.0
    act = float(np.clip((max(v["power"], 0.65 * s.storm) - 0.28) / 0.2, 0, 1))   # 0 on the ramp, 1 in the air
    near = float(np.clip((8 - s.togo) / 6, 0, 1)) if s.since > 4 else 0.0
    scene = int(v["air"] // 32) % 4 if v["air"] < 900 else 0
    v["kick"] *= float(np.exp(-beats / 0.35))
    v["flex"] *= float(np.exp(-beats / 0.25))
    if ear.beat:
        v["count"] += 1
        v["notch"] += 0.325
        v["kick"] = 1.0
        if v["count"] % 2 == 0:
            v["riders"] = v["riders"][-1:] + [[0.0, v["count"] // 2 % 2]]
    if ear.snap:
        v["flex"] = 1.0
    v["blow"] += (float(ear.rumble) - v["blow"]) * (1 - float(np.exp(-beats / 0.12)))
    y, lane = v["y"], v["lane"]

    # --- the ramp: pairs of grooves on a slope, a notch further down each beat ---------------
    ramp = 1 - act
    force = 0.7 + 0.3 * v["power"]
    v["slid"] += (v["notch"] - v["slid"]) * (1 - float(np.exp(-beats / 0.12)))
    v["slid"] += beats * 0.03
    v["notch"] += beats * 0.03
    if ramp > 0.02:
        place = (v["slope"] + v["slid"]) % 2.2
        groove = np.maximum(np.clip((0.11 - np.abs(place - 0.30)) * 30, 0, 1), np.clip((0.11 - np.abs(place - 0.80)) * 30, 0, 1))
        track = (place > 0.30) & (place < 0.80)
        rgb += c["frost"] * (groove * ramp * (0.45 + 0.35 * v["kick"]))[:, None]
        rgb += c["dusk"] * (track * (1 - groove) * ramp * 0.55)[:, None]

    # --- the hill falling away behind -----------------------------------------------------------
    if act > 0.02:
        v["falls"] += beats * (0.18 + 0.32 * act)
        ledge = (v["hill"] * 1.1 - v["falls"]) % 1.0
        rgb += c["ice"] * (np.clip((0.20 - ledge) * 16, 0, 1) * v["deep"] * act * 0.55)[:, None]

        # --- the skis ------------------------------------------------------------------------
        off_lip = 1 - float(np.exp(-v["air"] / 0.7))
        lean = 13 * float(np.sin(v["beats"] * np.pi / 8))
        wide = (40 + 11 * v["kick"]) * off_lip * (1 - 0.8 * near)
        half = (0.13 + 0.09 * v["power"] + 0.08 * v["flex"]) * (1 - 0.4 * near)
        if scene == 1:                       # they scissor, one up and one down, and swap on the beat
            way = 1 if v["count"] % 2 else -1
            v["roll"] += (way - v["roll"]) * (1 - float(np.exp(-beats / 0.10)))
            lean = 26 * v["roll"]
        if scene == 3:                       # rolled right over: both skis are one line that turns
            v["roll"] += beats / 8
            t = np.pi * v["roll"] + 0.2 * v["kick"]
            line = v["x"] * float(np.sin(t)) - y * float(np.cos(t))
            other = v["x"] * float(np.sin(t + 0.6)) - y * float(np.cos(t + 0.6))
            skis = np.maximum(np.clip((half - np.abs(line)) * 25, 0, 1), np.clip((half - np.abs(other)) * 25, 0, 1))
            under = (line * other > 0) & (y < 0.6)
        else:
            skis, off = ski(v, lean, half, wide, -1.15)
            under = off > 0
            if scene == 2:                   # a flight of them, one above the other, climbing
                climb = (v["beats"] / 4) % 1.0
                for k in range(4):
                    more, _ = ski(v, lean * 0.5, half * 0.8, 48, -3.4 + 1.5 * (k + climb))
                    np.maximum(skis, more, out=skis)
        # the wind holds them up: lavender streams that rise with the bass
        gust = (v["streak"] * 0.45 + 7 * lane - 0.5 * v["beats"]) % 1.0
        air = np.clip((0.08 + 0.22 * v["blow"] + 0.12 * v["power"] - gust) * 12, 0, 1) * under
        rgb *= (1 - 0.85 * np.maximum(skis, 0.7 * air) * act)[:, None]
        rgb += c["wind"] * (air * (1 - skis) * act * (0.45 + 0.4 * v["blow"]) * (0.7 + 0.3 * v["front"]))[:, None]
        rgb += c["frost"] * (skis * act * force * (0.75 + 0.35 * max(v["kick"], v["flex"])))[:, None]

    # --- the jumper on her way down the ramp ---------------------------------------------------
    for one in v["riders"]:
        one[0] += beats * (1.6 + 1.1 * min(1.0, one[0] / 4))    # gathering speed
        behind = one[0] - v["run"][one[1]]
        dot = np.clip(behind * 25, 0, 1) * np.clip((0.40 - behind) * 20, 0, 1)
        trail = (behind > 0) * np.clip(1 - behind / 1.6, 0, 1)
        show = ramp * float(np.clip((8.0 - one[0]) / 1.5, 0, 1))
        rgb *= (1 - 0.9 * np.maximum(dot, trail) * show)[:, None]
        rgb += c["coral"] * (np.maximum(dot, 0.45 * trail) * show)[:, None]
    v["riders"] = [one for one in v["riders"] if one[0] < 8]

    rgb *= float(alive * (1 - 0.6 * near) * s.light)

    # --- the melody -------------------------------------------------------------------------------
    if h.note:
        v["notes"] = v["notes"][-3:] + [[0.0, float(np.clip(2 * h.pitch - 1, -1, 1)) * 0.95]]
    for one in v["notes"]:
        one[0] += 0.0 if h.on and one is v["notes"][-1] else beats
        glow = float(np.exp(-one[0] / 0.45)) * alive * float(s.hero_light)
        if glow < 0.03:
            continue
        spot = np.clip((0.24 - np.abs(v["x"] - one[1])) * 25, 0, 1) * (v["beam"] + 0.6 * v["sill"] * act)
        rgb *= (1 - 0.95 * spot * min(1.0, 1.5 * glow))[:, None]
        rgb += c["coral"] * (spot * glow * 1.1)[:, None]
    v["notes"] = [one for one in v["notes"] if one[0] < 2.5]
