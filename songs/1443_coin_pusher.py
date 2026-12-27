"""A coin-pusher. A steel-blue ledge slides in and out along the two roof rails on the beat, shoving a bed of
gold coins at a lip that already hangs over the front edge and will not go. Every word rolls one more bright
coin in along the back and down a rail into the bed, and the overhang gets longer. All that
time the roof is nearly dark: only the ledge's nose, the lip and the coins just dropped in. At the drop it gives:
the roof lights up and gold spills down every post and along both near sides of the floor at once. The second
drop is the jackpot: it all turns magenta and runs the other way, up out of the tray and up the posts, with one
giant coin spinning on its edge in the middle."""
import numpy as np
from cube_dance.songkit import Hero, Score, turned

API = 1
SONG = {"title": "Pure Gold - Wilkinson Remix", "artist": "Calyx, TeeBee, Kemo, Wilkinson", "bpm": 172.0, "seconds": 258}
SWATCHES = {"gold": "#ff9a00", "deep": "#b84400", "shine": "#fff0b8", "steel": "#1838ff", "lamp": "#ff0868"}
FALL = 1.3    # beats for a coin to drop from the roof to the floor
TICKS = 16    # how finely the pour is remembered, to a beat
KEEP = 160


def visit(f):
    """Which chorus of the song this is, if the deck knows: a jump into the last one still gets the last one's look."""
    song, count, was = f.track, 0, False
    if song and song.elapsed is not None:
        for part in song.phrases:
            if part.time > song.elapsed + 0.2:
                break
            count, was = count + (part.kind == "chorus" and not was), part.kind == "chorus"
    return count


def setup(cube):
    x, y, z = (cube.xyz / np.abs(cube.xyz).max(axis=0)).T
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    up = cube.xyz01[:, 1]
    wide = 0.8
    post = (np.abs(x) > wide) & (np.abs(z) > wide)
    front, rear = z > wide, z < -wide
    # how long after it lets go a coin gets here: down a post, then in along the floor
    down = FALL * np.sqrt(np.clip(1 - up, 0, 1))
    tray = FALL + 1.5 * (1 - np.abs(x))
    floor = up < 0.12
    beside = floor & ~post & (x > wide)          # the other side of the floor people see
    tray = np.where(beside, FALL + 1.5 * (1 - np.abs(z)), tray)
    age = np.where(floor & ~post, tray, down).astype(np.float32)
    # the jackpot runs backwards: out of the middle of the tray to the corners, then up the posts
    inner = np.where(beside, np.abs(z), np.abs(x))
    rise = np.where(floor & ~post, 1.0 * inner, 1.0 + 1.6 * up).astype(np.float32)
    return {"hero": Hero("voice", 250, 1400), "score": Score(), "xyz": cube.xyz.astype(np.float32), "z": z, "x": x, "up": up,
            "rail": (up > 0.88) & (np.abs(x) > wide), "lip": (up > 0.88) & front, "back": (up > 0.88) & rear,
            "post": post, "front": front, "rear": rear, "floor": floor & front & ~post, "rearfloor": floor & rear & ~post,
            "way": np.flatnonzero(post | floor & (front | beside)), "age": age, "rise": rise, "beside": beside, "roof": 0.0, "lane": cube.rng.random(len(cube.runs) + 1)[run],
            "run": run, "dice": cube.rng.random(4096).astype(np.float32), "grain": cube.rng.random(cube.n).astype(np.float32),
            "pour": np.zeros(KEEP, np.float32), "now": 0.0, "push": 0.0, "phase": 0.0, "bed": 0.0, "hang": 0.12, "sway": 0.0,
            "rolls": [], "side": 0, "fill": 0.0, "spin": 0.0, "lamps": 0.0}


def coins(s, along, slow=1.0):
    """Gold discs with dark between them, each strip a little out of step."""
    return (along * 9 * slow + s["lane"] * 0.6) % 1.0 < 0.66


def render(f, rgb):
    s, c, h = f.state, f.colour, f.state["hero"]
    score = s["score"].follow(f, h)
    ear, beats = score.ear, f.dt / score.span
    alive, storm = min(1.0, 3 * f.energy), score.storm
    paying = storm > 0.5 and score.drops > 0
    jackpot = paying and (score.drops >= 2 or visit(f) >= 2)
    s["roof"] = 1.0 if paying else s["roof"] * np.exp(-beats / 2)  # the roof is saved for the drop
    if f.discontinuity:
        s["rolls"].clear()
        s["pour"][:] = 0
        s.update(hang=0.12, fill=0.0)
    # --- the ledge: in on one beat, out on the next, hard against the bed
    s["phase"] += beats / (2 if not paying else 1.0)
    if ear.beat:
        near = np.round(s["phase"] * 2) / 2
        s["phase"] += 0.35 * (near - s["phase"])
    was, s["push"] = s["push"], 0.5 - 0.5 * np.cos(np.pi * np.clip(1.6 * np.abs(s["phase"] % 1.0 * 2 - 1) - 0.3, 0, 1))
    shove = max(0.0, s["push"] - was)
    edge = -0.75 + 0.75 * s["push"]  # where its front is, from the back at -1 to the front at 1
    s["bed"] += 0.12 * shove
    s["sway"] += (s["push"] - s["sway"]) * (1 - np.exp(-beats / 0.15))
    # --- coins rolling in, one for each word
    if h.note and len(s["rolls"]) < 5:
        s["side"] ^= 1
        s["rolls"].append([0.0, s["side"]])
        if not paying:
            s["hang"] = min(0.62, s["hang"] + 0.008)
    if not paying:
        s["hang"] = min(0.62, s["hang"] + 0.0035 * beats * score.drive)
        s["fill"] *= np.exp(-beats / 24)
    # --- the pour, remembered so each coin falls properly
    steps = int((s["now"] + beats) * TICKS) - int(s["now"] * TICKS)
    s["now"] += beats
    if score.drop:
        # what was hanging there lets go all at once
        s["pour"][:] = 1.0
        s["hang"], s["fill"] = 0.12, 0.0
    give = 0.0
    if paying:
        burst = score.since < 8
        beat4 = score.since % 4
        give = 1.0 if burst else (0.95 if beat4 < 2.5 else 0.20) if score.scene % 2 == 0 else (0.95 if score.since % 2 < 1.2 else 0.15)
        s["fill"] = min(1.0, s["fill"] + (0.12 if score.since < 7 else 0.02) * beats * (0.3 + give) * (score.since > 1.5))
    if steps > 0:
        steps = min(steps, KEEP)
        s["pour"] = np.concatenate((np.full(steps, give, np.float32), s["pour"][:-steps]))
    z = s["z"]
    pulse = 0.5 + 0.5 * ear.thump
    if s["pour"].any():
        # everywhere for the first eight bars, later the front and the whole cube take turns
        everywhere = jackpot or score.scene % 2 == 0
        i = s["way"] if everywhere else s["way"][s["front"][s["way"]]]
        age = s["rise" if jackpot else "age"][i]
        left = s["now"] - age  # when the coin that's here now let go
        much = s["pour"][np.clip((age * TICKS).astype(int), 0, KEEP - 1)]
        slot = left * 5.5 + s["lane"][i] * 7
        toss = s["dice"][(np.floor(slot).astype(int) * 37 + s["run"][i] * 101) % 4096]
        disc = (slot % 1.0 < 0.82) & (toss < much)
        bright = toss < 0.30 * much
        rgb[i] += ((c["lamp" if jackpot else "gold"] * (1.05 + 0.25 * pulse)) * (disc & ~bright)[:, None] + c["shine"] * (disc & bright)[:, None]) * alive
    # what's piled up in the tray
    if s["fill"] > 0.02:
        tray = (s["floor"] | s["beside"]) & (np.where(s["beside"], np.abs(z), np.abs(s["x"])) > 1 - s["fill"])
        rgb += c["lamp" if jackpot else "gold"] * (tray * coins(s, np.where(s["beside"], z, s["x"])) * (0.60 + 0.30 * ear.thump) * alive)[:, None]
    # --- ledge, bed and lip
    rail, roof = s["rail"], s["roof"]
    ledge = rail & (z < edge)
    nose = rail & (np.abs(z - edge + 0.05) < 0.06)
    rgb += c["steel"] * (((ledge * 0.40 + s["back"] * 0.22) * roof + nose * (1.0 - 0.4 * roof)) * alive)[:, None]
    bed = rail & (z > edge + 0.02) & ~s["lip"]
    rgb += c["deep"] * (bed * coins(s, z - 0.5 * s["bed"] - 0.10 * s["push"]) * 0.75 * roof * alive)[:, None]
    grip = 1.0 if not paying else 1.6
    lip = s["lip"] * coins(s, s["x"])
    long = s["hang"] * (1 + 0.16 * s["sway"]) + 0.06 * s["sway"]
    droop = s["post"] & s["front"] & (1 - s["up"] < long * (0.8 + 0.35 * s["lane"]))
    rim = droop & (1 - s["up"] > long * (0.8 + 0.35 * s["lane"]) - 0.07)
    hanging = np.maximum(lip * (0.10 + 0.90 * roof), droop * coins(s, s["up"] + 0.05 * s["sway"]))
    rgb += c["lamp" if jackpot else "gold"] * (hanging * (0.30 + 0.18 * (1 - roof) + 0.22 * ear.thump * score.drive) * grip * alive)[:, None]
    rgb += c["shine"] * (rim * 0.5 * alive * s["sway"])[:, None]
    # --- the jackpot: bulbs along the back, and one giant coin on its edge
    if jackpot and score.since > 16:
        s["lamps"] += beats
        bulb = s["back"] & ((s["x"] * 4 + np.floor(s["lamps"])) % 2 < 0.8)
        rgb[bulb] = c["gold"] * (0.9 * alive)
        s["spin"] += beats * (0.10 + 0.06 * h.level) * 2 * np.pi
        p = turned(s["xyz"], yaw=s["spin"], pitch=np.pi / 2 + 0.22)
        face = np.abs(p[:, 1])
        rgb[face < 0.26] = c["gold"] * (0.8 * alive)
        rgb[face < 0.13] = c["shine"] * alive
    rgb *= score.light
    # --- the coins being rolled in: along the back, round the corner, up to the ledge
    keep = []
    for roll in s["rolls"]:
        roll[0] += beats / (2.6 if not paying else 1.6)
        if roll[0] >= 1:
            continue
        keep.append(roll)
        way = 1 if roll[1] else -1
        t = roll[0] ** 1.2 * 2.6
        spot = np.array([way * min(t, 1.0) * 1.27, 1.27, -1.27 + max(0.0, t - 1.0) * 1.3], np.float32)
        gap = s["xyz"] - spot
        d = np.sqrt(np.einsum("ij,ij->i", gap, gap))
        turn = 0.10 + 0.13 * abs(np.cos(roll[0] * 9))  # it glints as it rolls over
        on = d < turn + 0.04
        rgb[on] = c["shine"] * (alive * score.hero_light * (0.75 + 0.35 * h.level))
    s["rolls"] = keep
    ring = droop | (lip > 0) & (roof > 0.5)
    rgb[ring] += c["shine"] * (0.30 * h.shine * alive * score.hero_light * (1 - 0.6 * storm))
