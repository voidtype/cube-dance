"""Only the floor. The bottom square is caked in brown and stiff white brushes scrub it back and forth, a
stroke a beat, until it's bare chrome with suds piled in the corners. Fresh mud lands every eight bars.
Each shouted word blows a fat bubble up one of the front posts.

When the bass drops out the room goes dark but for one brush still going. The drop flips the room: the
scrubbed floor slides up the posts and is the ceiling, and a flood of grey water comes down all at once, then pours
off it in ropes down the posts and bursts on the rail below. Later both floor and ceiling are scrubbed at once
with the brushes going opposite ways, and then the room turns over again on every bar. The kick slaps
water up the walls, the clap spreads the bristles and lights the suds pink. A quiet stretch puts the
floor back where it belongs.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Chocolate Puma & Tommie Sunshine - Scrub The Ground feat. DJ Funk (Extended Mix) - (mp3evo.com)",
        "artist": "Mp3Evo.com", "bpm": 127.0, "seconds": 258}
SWATCHES = {"mud": "#b84a08", "chrome": "#8fa6b4", "bristle": "#ffffff", "water": "#3f8fae", "suds": "#ff7fc8"}


def setup(cube):
    at = Place(cube)
    lengthways = np.abs(at.z) > 0.7  # the front and back rails, scrubbed left and right
    along = np.where(lengthways, at.x, at.z).astype(np.float32)
    side = np.where(lengthways, np.sign(at.z), -np.sign(at.x)).astype(np.float32)
    near_post = np.maximum(1 - np.abs(at.x), 1 - np.abs(at.z)).astype(np.float32)
    post = near_post < 0.3
    clod = np.sin(9.1 * along + 2.0 * side) + np.sin(17.3 * along + 5 * at.lane)
    return {"hero": Hero("voice", 300, 1500), "score": Score(), "at": at,
            "along": along, "side": side, "post": post, "corner": near_post,
            "bristles": along * 6.0 % 1.0 < 0.74, "clod": clod > 0.15,
            "front": at.z > 0.7, "bub": (at.grain * 40).astype(int),
            "clean": np.zeros(cube.n, np.float32), "clock": 0.0, "since": 99.0, "flips": 0, "up": False,
            "level": -1.0, "power": 0.6, "usual": 0.6, "slap": 0.0, "clap": 0.0, "bubbles": [], "way": 1,
            "tide": 0.0, "mud": 0, "hole": False, "hush": 9.0, "heard": 0.0, "peak": 0.05, "gone": 0.0, "dark": 0.0}


def render(f, rgb):
    st, col, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, a = s.ear, f.audio
    if f.discontinuity:
        st["bubbles"].clear()
        st["clean"][:] = 0
        st.update(clock=0.0, since=99.0, flips=0, up=False, level=-1.0, power=0.6, usual=0.6, mud=0,
                  hole=False, hush=9.0, heard=0.0, peak=0.05, gone=0.0, dark=0.0)
    beats = dt / s.span
    st["clock"] += beats
    if a.bpm:
        st["clock"] += ((a.beat - st["clock"] + 0.5) % 1.0 - 0.5) * min(1.0, 6 * dt)
    clock = st["clock"]
    weight = ear._loud / ear._full if ear._full > 1e-3 else 0.0
    st["power"] += (np.clip((weight - 0.42) / 0.45, 0, 1) - st["power"]) * (1 - np.exp(-beats / 0.5))
    st["usual"] += (st["power"] - st["usual"]) * (1 - np.exp(-beats / 9))
    power = float(st["power"])
    st["since"] += beats

    # --- which way up the room is ----------------------------------------------------------
    # The bass goes and nearly everything else with it, then the bass lands: that's the drop
    wave = a.wave
    now = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean())) if wave is not None and len(wave) else 0.6 * f.energy
    st["heard"] += (now - st["heard"]) * (1 - np.exp(-dt / 0.12))
    st["peak"] = max(st["heard"], st["peak"] * np.exp(-dt / 300))
    landed = False
    if weight < 0.45:
        if not st["hole"]:
            st.update(hole=True, hush=9.0)
        st["hush"] = min(st["hush"], st["heard"] / st["peak"])
    elif weight > 0.66:
        landed = st["hole"] and st["hush"] < 0.33
        st["hole"] = False
    st["gone"] = st["gone"] + beats if st["hole"] and ear.rumble < 0.22 else max(0.0, st["gone"] - 3 * beats)
    dark = float(np.clip((st["gone"] - 0.6) / 1.2, 0, 1)) if st["hole"] else 0.0
    if clock > 16 and (s.drop and st["since"] > 16 or landed):
        st["flips"] += 1
        st["since"], st["up"] = 0.0, True
        st["clean"][:] = 1
    elif st["up"] and st["since"] > 24 and st["usual"] < 0.58:
        st["up"] = False
    act = (int(st["since"] // 32) + st["flips"] - 1) % 3 if st["up"] else -1
    over = st["up"] if act != 2 else int(st["since"] // 4) % 2 == 0
    goal = 1.0 if over else -1.0
    st["level"] += (goal - st["level"]) * (1 - np.exp(-beats / 0.22))
    level = st["level"]
    floor = np.abs(g.y - level) < 0.32
    if act == 1:
        floor |= g.y < -0.68
    glow = min(1.0, 4 * f.energy) * (0.80 + 0.20 * power)

    st["slap"] *= np.exp(-beats / 0.42)
    st["clap"] *= np.exp(-beats / 0.38)
    if ear.beat or ear.kick:
        st["slap"] = 1.0
    if ear.snap:
        st["clap"] = 1.0

    mud, chrome, bristle, water, suds = lay = np.zeros((5, g.n), np.float32)

    # --- the scrubbing -----------------------------------------------------------------------
    if int(clock // 32) != st["mud"]:
        st["mud"] = int(clock // 32)
        if not st["up"]:
            st["clean"][:] = 0
    way = st["side"] * np.where(g.y > 0, 1.0, -1.0)
    reach = 0.68 * np.cos(np.pi * clock)
    hit = np.abs(st["along"] - way * reach) < 0.32 + 0.13 * st["clap"]
    clean = st["clean"]
    clean += (hit & floor) * (beats * 0.15)
    np.minimum(clean, 1, out=clean)
    mud += floor * st["clod"] * (1 - clean) * (0.62 + 0.35 * st["slap"])
    shine = (st["along"] * 1.2 - 0.25 * clock) % 1.0 < 0.30
    chrome += floor * shine * clean * (0.50 + 0.45 * st["slap"])
    brush = hit & floor
    lay *= 1 - brush
    bristle += brush * st["bristles"] * (0.72 + 0.4 * st["slap"])

    # --- suds: they gather in the corners and creep along the posts --------------------------------
    away = np.abs(g.y - level)  # how far up the wall
    pile = 0.18 + 0.40 * float(clean[::40].mean()) + 0.30 * st["clap"]
    foam = st["post"] & (away < pile) & ((st["bub"] + int(clock * 2)) % 5 < 2)
    bristle += foam * 0.55
    suds += foam * (0.25 + 0.75 * st["clap"])

    # --- water ----------------------------------------------------------------------------------------
    st["tide"] += beats * (0.55 + 0.35 * ear.rumble)
    if st["up"]:
        # It leaves the ceiling in long grey ropes, thicker with the kick
        flood = max(0.0, 1 - st["since"] / 4)
        rope = (g.y * 0.62 + st["tide"] + 0.31 * g.quarter) % 1.0 < 0.28 + 0.14 * st["slap"] + 0.7 * flood
        fall = st["post"] & rope & (np.abs(g.y) < 0.75)
        water += fall * np.where(st["front"], 1.0, 0.6 * flood) * (0.75 + 0.35 * st["slap"])
        chrome += fall * st["front"] * (0.45 * st["slap"])
        # and bursts outwards along the far rail
        burst = np.abs(np.abs(st["along"]) - (1 - 0.95 * (clock % 1.0))) < 0.13
        water += burst * (g.y * goal < -0.7) * (1.0 - 0.5 * (clock % 1.0))
    else:
        # A slap of the brush throws dirty water up the walls
        jump = st["post"] & (away < 0.35 + 0.95 * st["slap"]) & (away > 0.35 + 0.95 * st["slap"] - 0.42)
        water += jump * np.where(st["front"], 0.9, 0.4) * st["slap"]
    rgb += lay.T @ np.stack([col[k] for k in ("mud", "chrome", "bristle", "water", "suds")])
    rgb *= glow * s.light * (1 - 0.25 * h.shine)
    if dark:  # one brush head left on the front rail
        rgb *= 1 - dark
        last = st["front"] & (g.y * goal > 0.68) & (np.abs(st["along"] - reach) < 0.13)
        rgb[last] = col["bristle"] * dark * 0.9

    # --- the words: a bubble each, off the scrubbed side -------------------------------------------------
    if h.note:
        st["way"] = -st["way"]
        st["bubbles"] = st["bubbles"][-5:] + [[0.0, st["way"], -goal]]
    for one in st["bubbles"]:
        one[0] += beats / 1.8
        t = one[0]
        if t < 1:
            y = one[2] * (1.6 * t - 0.75)
            gap = np.abs(g.y - y)
            skin = st["front"] & (g.x * one[1] > 0.7) & (gap < 0.20) & (gap > 0.05)
            pop = 1.15 * min(1.0, 3 * (1 - t)) * min(1.0, 4 * f.energy) * s.hero_light * (0.75 + 0.25 * power) * (1 - dark)
            rgb[skin] = (col["bristle"] * 0.45 + col["suds"] * 0.55) * pop
