"""A doll's house with its front open to the crowd: four rooms, peach and mint upstairs, lemon and lilac
down, each with its own striped wallpaper that jumps on the kick. A giant's fingertip goes round as a
moving shadow, pushing one white piece of furniture ahead of it, and pokes on every word. It gets hot in
there: sweat runs down the posts, more and more. At the drop the front swings across and claps shut with
the party inside, and whole rooms jump: corner to corner, upstairs against downstairs, or musical chairs
with one room dark. Every four bars somebody slams the front again."""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "We Play House (M.A.N.D.Y.'s Sweatbox Remix)", "artist": "Tahloula", "bpm": 122.0, "seconds": 480}
SWATCHES = {"peach": "#ff6f45", "mint": "#1fe08c", "lemon": "#ffcf1a", "lilac": "#9a5cff", "cream": "#fff1dc",
            "sweat": "#c8f4ff"}
ROOMS = ("peach", "mint", "lemon", "lilac")  # top left, top right, bottom left, bottom right
CHAIRS = (0, 1, 3, 2)


def setup(cube):
    at = Place(cube)
    x, y = at.x, at.y
    p = np.where(np.abs(y) >= np.abs(x), np.where(y > 0, (x + 1) / 2, 2 + (1 - x) / 2),
                 np.where(x > 0, 1 + (1 - y) / 2, 3 + (y + 1) / 2)) % 4  # round the front, 0 is top left
    room = (x > 0).astype(int) + 2 * (y < 0)
    wall = np.abs((p % 1.0) - 0.5)  # 0 where two rooms meet, 0.5 in a corner
    pattern = np.array([3.0, 4.0, 2.0, 6.0])[room]
    front, back = at.z > 0.74, at.z < -0.74
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": at, "p": p, "room": room, "wall": wall,
            "paper": p * pattern, "front": front, "back": back, "side": ~front & ~back,
            "tall": (np.abs(x) > 0.74) & (np.abs(at.z) > 0.74),
            "level": np.zeros(4), "beats": 0, "phase": 0.0, "finger": 3.2, "goal": 3.2, "poke": 0.0,
            "heat": 0.0, "fall": 0.0, "slam": 9.0, "hit": 0.0, "clap": 0.0}


def render(f, rgb):
    st, dt = f.state, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, dt / s.span
    c, room, p = f.colour, st["room"], st["p"]
    if f.discontinuity:
        st["slam"], st["heat"], st["beats"] = 9.0, 0.0, 0
    alive = min(1.0, 5 * f.energy)
    storm = s.storm
    close = float(np.clip(s.togo / 8, 0, 1))
    calm = s.calm > 12 and s.opened >= 8 and not s._raging  # really a breakdown
    if ear.beat:
        st["beats"] += 1
        st["hit"] = 1.0
        st["phase"] += 0.5
    k = st["beats"]
    st["hit"] *= np.exp(-b / 0.45)
    st["clap"] = 1.0 if ear.snap else st["clap"] * np.exp(-b / 0.3)

    # --- who's in which room
    turn = s.scene + (2 if s.drops > 1 else 0)
    scene = turn % 5
    want = np.zeros(4)
    if storm > 0.4:
        if scene == 0:
            want[[0, 3] if k % 2 else [1, 2]] = 1
        elif scene == 1:
            want[:] = 1
            want[CHAIRS[k % 4]] = 0
        elif scene == 2:
            want[[0, 1] if k % 2 else [2, 3]] = 1
        elif scene == 3:
            want[:] = 0.4
            want[CHAIRS[-(k // 2) % 4]] = 1
        else:
            want[[0, 2] if k % 2 else [1, 3]] = 1
        if s.since < 2.2:
            want[:] = 1
    elif calm:
        want[CHAIRS[(k // 8) % 4]] = 0.8  # one night light, carried from room to room
    else:
        want[list(CHAIRS)[:min(4, 1 + k // 16)]] = 0.62
        want[CHAIRS[k % 4]] *= 1.5
    st["level"] += (want - st["level"]) * (1 - np.exp(-b / (0.05 if storm > 0.4 else 0.25)))
    level = st["level"][room]

    # --- the rooms, with dark walls between them that the bass pushes apart
    gap = 0.03 + 0.10 * st["hit"] if storm > 0.4 else 0.09
    inside = np.clip((st["wall"] - gap) * 25, 0, 1)
    stripes = np.clip(4 * np.abs((st["paper"] + st["phase"]) % 1.0 * 2 - 1) - 1.5, 0, 1)
    solid = storm if scene != 3 else storm * (level > 0.7)
    paper = stripes * (1 - solid) + solid
    glow = level * inside * paper * alive
    bright = (0.72 + 0.28 * st["hit"]) * storm + (0.62 + 0.30 * st["hit"]) * (1 - storm)
    where = st["front"] * 1.0
    if storm > 0.02:  # the party goes right through to the back
        other = (1 - st["level"])[room] * inside * storm * alive
        where = where + st["side"] * 0.55 * storm
        glow = np.where(st["back"], other * 0.75, glow)
        where = where + st["back"] * storm
    colours = np.array([c[ROOMS[(i + (turn // 5 if storm > 0.4 else 0)) % 4]] for i in range(4)])
    light = glow * where * bright * (0.3 + 0.7 * close if storm < 0.4 else 1)

    # --- the fingertip: a shadow going round, and the thing it's pushing
    if h.note:
        st["poke"] = 1.0
        st["goal"] += 0.25
    elif ear.beat and k % 4 == 0:
        st["goal"] += 0.5
    st["goal"] = min(st["goal"], st["finger"] + 1.2)
    st["finger"] += (st["goal"] - st["finger"]) * (1 - np.exp(-b / 0.35))
    if st["finger"] > 400:
        st["finger"], st["goal"] = st["finger"] - 400, st["goal"] - 400
    st["poke"] *= np.exp(-b / 0.6)
    ahead = (p - st["finger"] + 2) % 4 - 2  # sides of the front, from the fingertip
    quiet = 1 - storm
    shade = np.clip((0.26 + 0.08 * st["poke"] - np.abs(ahead)) * 25, 0, 1) * st["front"]
    light = light * (1 - shade * quiet)
    rgb += colours[room] * light[:, None]

    # --- the heat, and the sweat it makes
    hot = 0.9 if storm > 0.4 else min(0.6, 0.2 + s.opened / 160) if not calm else 0.35 + 0.4 * (1 - close)
    st["heat"] += (hot - st["heat"]) * (1 - np.exp(-b / 8))
    st["fall"] += b * (0.22 + 0.25 * storm)
    run = (g.up + st["fall"] * (0.6 + 0.8 * g.lane) + 7.3 * g.lane) % 1.0  # 0 at the bottom of a drip
    drip = np.clip(1 - run / 0.26, 0, 1) * (g.lane < st["heat"]) * st["tall"]
    rgb += c["sweat"] * (drip * (0.60 + 0.40 * st["clap"]) * alive * np.where(st["front"], 1, 0.7) * (0.35 + 0.65 * close))[:, None]

    # --- on the clap, the roof line and the doorstep answer
    if storm > 0.4 or s.drive > 0.5:
        lines = st["front"] * (np.abs(g.y) > 0.74) * (np.abs(g.x) < 0.10 + 0.34 * st["clap"])
        rgb += c["cream"] * (lines * st["clap"] * (0.35 + 0.5 * storm) * alive * close)[:, None]
    rgb *= s.light

    # --- the furniture
    chair = np.clip((0.115 + 0.05 * st["poke"] - np.abs(ahead - 0.36)) * 30, 0, 1) * st["front"]
    rgb *= (1 - chair * quiet)[:, None]
    rgb += c["cream"] * (chair * quiet * (0.62 + 0.5 * st["poke"]) * alive * s.hero_light)[:, None]

    # --- the front swings across from the left and claps shut
    if s.drop or storm > 0.6 and ear.beat and s.since > 12 and (ear.beats - s._began) % 16 == 0:
        st["slam"] = 0.0
    st["slam"] += b
    slam = st["slam"]
    if slam < 2.0:
        big = 1.0 if s.since < 3 else 0.7
        edge = -1.1 + 2.2 * (min(1.0, slam / 0.5) ** 1.6)
        door = st["front"] * np.clip((edge - g.x) * 10, 0, 1)
        if slam < 0.5:
            rgb *= (1 - 0.7 * door)[:, None]
            rgb += c["cream"] * (st["front"] * np.clip(1 - np.abs(g.x - edge) / 0.22, 0, 1) * big + door * 0.35 * big)[:, None]
        else:
            shut = np.exp(-(slam - 0.5) / 0.4) * big
            rgb += c["cream"] * (st["front"] * 0.75 * shut + st["side"] * 0.4 * shut * np.clip(1 - (1 - g.z) / (2.2 * slam), 0, 1))[:, None]
