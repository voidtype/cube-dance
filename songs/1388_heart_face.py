"""A barn owl in the rafters. While it's quiet there's a pale heart on the front of the cube: two lobes on the top
edge with black holes for eyes, sides that taper down the posts, a point on the floor. It turns its head, opens
and closes without a sound, and dust falls in the light under it. The screech splits the heart downwards into
talons. From then on each kick rakes a front post and wipes the feathers off it, each snare rips the top edge open
from the middle, and the bass is the two amber eyes. Later the claws give way to wingbeats, then a grip that
closes from every corner, then claws that tear upwards."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Banshee", "artist": "Noisia", "bpm": 172, "seconds": 301}
SWATCHES = {"bone": "#fff4dc", "buff": "#c87a28", "dusk": "#4a3a78", "eye": "#ff8a00"}


def setup(cube):
    x, y, z = (v.astype(np.float32) for v in cube.xyz.T)
    g = Place(cube)
    front, ax = z > 1.0, np.abs(x)
    stands = (ax > 1.0) & (np.abs(z) > 1.0)          # posts with their corners
    lane = g.lane.astype(np.float32)
    flat = np.where(np.abs(z) > 1.0, x, z)           # along a level edge
    return {"voice": Hero("voice", 330, 1330), "bass": Hero("bass", 50, 260), "score": Score(), "at": g,
            "x": x, "y": y, "z": z, "ax": ax, "front": front, "stands": stands, "lane": lane,
            "crown": (y > 1.0) & front, "lid": (y > 1.0), "sill": (y < -1.0) & front, "flat": flat,
            "level": ~stands, "right": x > 0, "arm": g.arm.astype(np.float32),
            "outer": np.where(front, ax, 1.35 + 1.35 - z).astype(np.float32),   # from the front middle, round the side
            "barb": (y * 2.6 + ax * 4.0).astype(np.float32),     # rows of feathers
            "loud": 0.0, "slow": 0.4, "peak": 0.5, "power": 0.0, "cry": 99.0, "beats": 0.0,
            "raked": np.full(4, 9.0), "strikes": [], "rips": [], "grips": [], "fall": 0.0, "turn": 0.0,
            "side": 0, "flap": 0.0, "gape": 0.0}


def weigh(f, v, dt, span):
    """How hard the song is playing against its own loudest. True when it bursts out of a quiet stretch."""
    w = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(w).mean(axis=1)).mean())) if w is not None and len(w) >= 32 else 0.2 * f.energy
    v["loud"] += (now - v["loud"]) * (1 - np.exp(-dt / 0.10))
    v["slow"] += (v["loud"] - v["slow"]) * (1 - np.exp(-dt / 4.0))
    v["peak"] = max(v["peak"] * np.exp(-dt / 300), v["peak"] + (v["loud"] - v["peak"]) * (1 - np.exp(-dt / 1.5)), 0.2)
    ratio = v["loud"] / v["peak"]
    goal = float(np.clip((ratio - 0.45) / 0.3, 0, 1))
    v["power"] += (goal - v["power"]) * (1 - float(np.exp(-dt / (0.08 if goal > v["power"] else 0.7))))
    return ratio > 0.75 and v["loud"] > 1.4 * v["slow"] and v["cry"] > 32


def render(f, rgb):
    v, c, dt = f.state, f.colour, f.dt
    voice, bass, g = v["voice"], v["bass"], v["at"]
    s = v["score"].follow(f, voice)
    ear, beats = s.ear, dt / s.span
    bass.hear(f.audio, ear, dt, s.span)
    if f.discontinuity:
        for name in ("strikes", "rips", "grips"):
            v[name].clear()
        v["raked"][:] = 9.0
        v.update(cry=99.0, loud=0.0, slow=v["peak"], power=0.0)
    v["cry"] += beats
    v["beats"] += beats
    burst = weigh(f, v, dt, s.span)
    alive = min(1.0, 3 * f.energy)
    y, ax, front, stands = v["y"], v["ax"], v["front"], v["stands"]
    if burst or s.drop:
        v["cry"] = 0.0
        v["strikes"] = [[0.0, i, 1.5] for i in range(4)]
        v["raked"][:] = 0.0
        v["rips"] = [0.0]
    act = float(max(v["power"], 0.55 * s.storm))       # 0 the owl sits, 1 it hunts
    near = float(np.clip((8 - s.togo) / 6, 0, 1)) if s.since > 4 else 0.0
    scene = int(v["cry"] // 32) % 4 if v["cry"] < 900 else 0
    calm = 1 - act

    # --- dust falling in the beam -----------------------------------------------
    v["fall"] += beats * (0.16 + 0.35 * act)
    dust = (y * 0.8 + v["flat"] * 0.7 * v["level"] + 7 * v["lane"] + v["fall"] * (0.7 + 0.6 * v["lane"])) % 1.0
    mote = np.clip((0.20 - dust) * 12, 0, 1)
    rgb += (c["dusk"] * (0.75 - 0.35 * act) + c["buff"] * 0.10) * (mote * np.where(front, 1.0, 0.7))[:, None]

    # --- feathers on the posts, wiped off by the claws, growing back from the floor -----
    v["raked"] += beats
    post = (v["right"] * 2 + front).astype(int)
    if act > 0.05:
        gone = v["raked"][post]
        grown = np.where(gone < 0.8, 1.45 - 3.6 * gone, -1.35 + 3.6 * (gone - 0.8))
        coat = stands * np.clip((grown - y) * 15, 0, 1)
        coat *= (v["barb"] - 1.3 * v["beats"] + 0.4 * ear.thump) % 1.0 < 0.42      # ruffled upwards, a jolt on each kick
        rgb += c["buff"] * (coat * float(act * (0.40 + 0.25 * ear.rumble)) * np.where(front, 1.0, 0.6))[:, None]

    # --- the heart ----------------------------------------------------------------
    sway = float(np.sin(v["beats"] * np.pi / 16))
    v["turn"] += ((0.42 if sway > 0 else -0.42) * abs(sway) ** 0.5 * calm - v["turn"]) * (1 - float(np.exp(-beats / 0.8)))
    turn = v["turn"]
    lids = 0.5 - 0.5 * float(np.cos(v["beats"] * np.pi / 8))     # opens and closes every four bars
    wide = float(np.clip(max(0.30 + 0.70 * lids, 0.9 * voice.shine, act) * (1 - 0.7 * near), 0, 1))
    v["gape"] = float(v["gape"] + (act * (0.15 + 0.55 * bass.level) - v["gape"]) * (1 - np.exp(-beats / 0.10)))
    u = np.abs(v["x"] - turn)
    notch = 0.08 + v["gape"]
    reach = 1.75 * wide * calm + (0.98 + 0.55 * float(bass.level > 0.7)) * act * (1 - 0.7 * near)   # hunting, only the bass fills the corners
    crown = v["crown"] * np.clip((reach - u) * 20, 0, 1) * np.clip((u - notch) * 25, 0, 1)
    # its cheek shows round the side it has turned to
    cheek = v["lid"] * ~front * (v["right"] == (turn > 0)) * np.clip((abs(turn) * 2.6 - (1.35 - v["z"])) * 12, 0, 1) * calm
    foot = 1.3 - (0.5 + 1.75 * wide) * (1 - 0.65 * act) + 1.6 * (1.3 - ax)
    cheeks = stands * front * (y <= 1.0) * np.clip((y - foot) * 14, 0, 1)
    point = v["sill"] * np.clip((0.42 * wide - u) * 20, 0, 1) * calm
    hole = np.clip(1.5 - np.abs(u - 0.62) / (0.12 + 0.05 * lids), 0, 1) * v["crown"]
    face = np.maximum(np.maximum(crown, cheek), np.maximum(cheeks, point)) * (1 - hole)
    glow = float(0.50 + 0.50 * voice.level) * (1 - 0.35 * act)
    rgb *= (1 - 0.9 * face)[:, None]
    rgb += (c["bone"] * glow + c["buff"] * (0.12 * (1 - glow))) * face[:, None]
    # hunting, the eyes light up with the bass
    look = np.clip((float(0.10 + 0.24 * bass.level) - np.abs(ax - 0.80)) * 20, 0, 1) * v["crown"] * act
    growl = v["sill"] * np.clip((1.3 * float(bass.level) - ax) * 14, 0, 1) * np.clip((ax - 0.25) * 20, 0, 1) * act   # and its throat on the floor
    look = np.maximum(look, 0.7 * growl)
    rgb *= (1 - 0.95 * look)[:, None]
    rgb += c["eye"] * (look * float(0.45 + 0.6 * bass.level))[:, None]

    # --- strikes ----------------------------------------------------------------------
    if act > 0.25 and v["cry"] > 1:
        if ear.kick:
            if scene == 2:
                v["grips"] = v["grips"][-1:] + [0.0]
            elif scene != 1:
                v["side"] ^= 1
                a = v["side"]
                v["strikes"] += [[0.0, a * 2 + 1, 0.9], [0.0, (1 - a) * 2, 0.9]]   # a front post and the back one across
                v["raked"][[a * 2 + 1, (1 - a) * 2]] = 0.0
        if ear.snap:
            v["rips"] = v["rips"][-1:] + [0.0]
    white = np.zeros(g.n, np.float32)
    tail = np.zeros(g.n, np.float32)
    for one in v["strikes"]:
        one[0] += beats
        head = one[0] * 3.6 - 0.5 * v["lane"]           # each claw a little behind the next
        way = 1.35 + y if scene == 3 else 1.35 - y
        behind = head - way
        here = stands * (post == one[1])
        np.maximum(white, here * (behind > 0) * np.clip((0.45 * one[2] - behind) * 9, 0, 1), out=white)
        np.maximum(tail, here * (behind > 0) * np.clip(1 - behind / (1.5 * one[2]), 0, 1), out=tail)
    v["strikes"] = [one for one in v["strikes"] if one[0] < 1.6][-6:]
    for i, gone in enumerate(v["rips"]):                 # torn open from the middle, out and round the sides
        v["rips"][i] = gone = gone + beats
        behind = gone * 4.2 - v["outer"] - 0.35 * v["lane"]
        here = v["level"] * (v["lid"] | (y < -1.0))
        np.maximum(white, here * (behind > 0) * np.clip((0.42 - behind) * 9, 0, 1), out=white)
        np.maximum(tail, here * (behind > 0) * np.clip(1 - behind / 1.1, 0, 1), out=tail)
    v["rips"] = [gone for gone in v["rips"] if gone < 1.3]
    for i, gone in enumerate(v["grips"]):                # every corner closes its fist along the edges
        v["grips"][i] = gone = gone + beats
        behind = gone * 1.5 - v["arm"] - 0.18 * v["lane"]
        np.maximum(white, (behind > 0) * np.clip((0.20 - behind) * 18, 0, 1), out=white)
        np.maximum(tail, (behind > 0) * np.clip(1 - behind / 0.5, 0, 1) * np.where(front, 1.0, 0.6), out=tail)
    v["grips"] = [gone for gone in v["grips"] if gone < 1.2]

    # --- wings: two slopes from the middle that beat down once a beat ------------------------
    if scene == 1 and act > 0.05:
        v["flap"] = 0.0 if ear.beat else v["flap"] + beats
        lift = float(np.cos(np.pi * min(1.0, v["flap"] * 1.15)))        # 1 up, -1 down
        gap = y - (lift * 1.25 * np.minimum(ax, 1.3) / 1.3 + 0.12 * lift)
        spar = np.clip((0.17 - np.abs(gap)) * 20, 0, 1)
        quill = (gap < 0) * np.clip(1 + gap / 1.3, 0, 1) * ((v["lane"] * 5 + v["flat"] * 3 * v["level"]) % 1.0 < 0.6)
        np.maximum(white, spar * act, out=white)
        np.maximum(tail, quill * act, out=tail)
    clear = np.maximum(white, 0.8 * tail)
    rgb *= (1 - 0.9 * clear)[:, None]
    hit = 0.55 + 0.45 * act
    rgb += c["buff"] * (tail * (1 - white) * 0.75 * hit)[:, None]
    rgb += c["bone"] * (white * hit)[:, None]

    rgb *= float(alive * (1 - 0.6 * near) * s.light)
