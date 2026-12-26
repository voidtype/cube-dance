"""A magnesium flare coming down on a tiny parachute. It hangs in the black middle of the cube, where there are no lights,
so all you see is what it does: hard white light on the frame, cut by black shadows that climb the posts as it sinks.
Sick green smoke trails above it.

Each kick swings the flare to the other side and the shadows are thrown the opposite way. A snare spits a shell of
sparks out of it. The bass pumps the smoke. The drop is the ground: the flare hits the floor, the shadows leap to the
roof and lock there, and from then on the kicks boot the sputtering stub along the front of the bottom ring. Every
eight bars it behaves another way: side to side, a lap of the ring, bouncing on the snares, broken in two.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Descent", "artist": "Simula", "bpm": 139.97, "seconds": 335}
SWATCHES = {"flare": "#fff6e6", "burn": "#ff9a3c", "smoke": "#5cff1a", "murk": "#0c5a10"}


def setup(cube):
    p = Place(cube)
    for k in ("x", "y", "z"):
        setattr(p, k, np.asarray(getattr(p, k), np.float32))
    size = np.abs(cube.xyz).max(axis=0)
    xyz = (cube.xyz / size).astype(np.float32)
    flat = np.abs(xyz)
    along = flat.argmin(axis=1)                             # which way each light's edge runs
    along[p.post] = 1
    line = xyz[np.arange(p.n), along]
    front = np.where(p.z > .8, 1.0, np.where(p.z < -.8, .42, .7)).astype(np.float32)
    return {"hero": Hero("bass"), "score": Score(), "at": p, "xyz": xyz, "along": along, "line": line, "front": front,
            "lamp": np.array([0.0, .9, .45]), "side": 1, "throw": 0.0, "kicked": 9.0, "sparks": [], "rise": 0.0,
            "fall": 0.0, "lap": 0.0, "hop": 0.0, "puff": 0.0, "snaps": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, p = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["sparks"].clear()
        st["fall"] = 0.0
    alive = min(1.0, 4 * f.energy)
    drive = s.drive
    way = -1 if f.reverse else 1
    # A thin beat inside a chorus is still the chorus: this song gets heavier when it leaves things out
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus") and s.drops > 0 and f.energy > .25
    if chorus:
        drive = max(drive, .85)
    landed = (s.storm > .5 or chorus) and s.drops > 0
    scene = s.scene % 4

    # --- what's heard ----------------------------------------------------------------------
    st["kicked"] += beats
    if (ear.kick or s.drop) and st["kicked"] > .45 and (drive > .3 or s.drop):
        st["side"], st["kicked"] = -st["side"], 0.0
        st["throw"] = 1.0
    st["throw"] = float(st["throw"] * np.exp(-beats / .9))
    hit = float(np.exp(-st["kicked"] / .5) * drive)
    if ear.snap and drive > .35 and (not st["sparks"] or st["sparks"][-1][0] > .6):
        st["sparks"] = st["sparks"][-2:] + [[0.0, [float(v) for v in st["lamp"]]]]
        st["hop"] = 1.0
        st["snaps"] += 1
    st["hop"] *= np.exp(-beats / .6)
    st["puff"] = float(max(h.level if h.on else 0.0, st["puff"] * np.exp(-beats / .5)))

    # --- where the flare is ------------------------------------------------------------------
    t = st["rise"] = st["rise"] + way * beats
    side = st["side"]
    if landed:
        st["fall"] = 0.0
        y = -1.02
        if scene == 1:
            st["lap"] += way * beats / 6                     # a lap in six beats, slowest across the front
            turn = 2 * np.pi * st["lap"]
            turn = turn - .75 * np.sin(turn)
            to = np.array([1.0 * np.sin(turn), y, 1.0 * np.cos(turn)])
            to[2] = max(to[2], -.8)
        elif scene == 2:
            to = np.array([.75 * side, y + 1.5 * st["hop"], .8])
        elif scene == 3:
            to = np.array([.35 + .55 * (side > 0), y, .85])
        else:
            to = np.array([.85 * side, y, .85])
        quick = .10 if s.since > .5 else .05   # a boot, not a glide
    else:
        # A new flare every 16 beats when the drums play. In the quiet one takes 32, or lands with the drop.
        st["fall"] = (st["fall"] + beats / (16 if drive > .5 else 32)) % 1.0
        down = st["fall"] if s.togo > 32 else max(0.0, 1 - s.togo / 32)
        to = np.array([.35 * np.sin(t * np.pi / 4) * (1 - .4 * drive) + .55 * side * drive, .95 - 1.65 * down, .5])
        quick = .30
    st["lamp"] += (to - st["lamp"]) * (1 - np.exp(-beats / quick))
    lamp = [float(v) for v in st["lamp"]]
    x = np.abs(p.x) if landed and scene == 3 else p.x        # broken in two: each half mirrors the other
    gap = np.sqrt((x - lamp[0]) ** 2 + (p.y - lamp[1]) ** 2 + (p.z - lamp[2]) ** 2)

    # --- light and shadow ------------------------------------------------------------------------
    # Struts hang halfway between the flare and the frame, so their shadows move twice as far, and the other way
    seen = .5 * (st["line"] + np.array(lamp, np.float32)[st["along"]])
    thrown = .16 * st["throw"] * side * np.where(p.post, x, 1.0)
    bars = ((seen + thrown) / .34 + .25) % 1.0
    lit = np.clip((bars - (.42 + .10 * float(s.storm))) * 16, 0, 1) * np.clip((1 - bars) * 16, 0, 1)
    if landed:                                               # the roof is where the shadows are locked
        lit = lit * np.clip((.80 - p.y) * 12, 0, 1)
    burst = float(np.exp(-s.since / 1.1)) if s.since < 8 else 0.0
    reach = 1.12 + .22 * drive + .55 * hit + 1.5 * burst
    near = np.clip((reach - gap) * 5, 0, 1) * np.clip(1.25 - .55 * gap / reach, 0, 1)
    sputter = float(1 - .12 * (1 + np.sin(17 * t) * np.sin(7.3 * t)))
    white = lit * near * (.55 + .30 * drive + .45 * hit + .5 * burst) * sputter
    warm = np.clip(gap / reach * 1.3 - .45, 0, 1)[:, None]
    world = (c["flare"] * (1 - warm) + c["burn"] * warm) * (white * st["front"])[:, None]
    # The point itself: the bit of frame right beside it burns out
    core = np.clip(1.6 - gap / (.30 + .12 * hit), 0, 1) if landed else p.post * (p.z > 0) * np.clip(1.5 - np.abs(p.y - lamp[1]) / .07, 0, 1)
    world += c["flare"] * (core * sputter)[:, None]

    # --- smoke ---------------------------------------------------------------------------------------
    # Clots rising above the flare. The bass makes them thick and pushes them up the posts
    drift = p.y * 1.5 + .55 * np.sin(2.6 * p.x + .5 * t) + .4 * np.sin(2.1 * p.z - .37 * t) - .45 * t
    clot = np.clip((np.sin(np.pi * drift) - (.45 - .85 * st["puff"] * drive)) * 5, 0, 1)
    over = np.clip((p.y - lamp[1] - .35) * 4, 0, 1)
    top = np.clip((-.75 + 2.1 * max(st["puff"], .45 if drive < .5 else 0) - p.y) * 6, 0, 1) if landed else 1.0
    dim = np.clip(1 - 2.2 * white, 0, 1)
    green = c["murk"] + (c["smoke"] - c["murk"]) * (.15 + .75 * st["puff"])
    world += green * (clot * over * top * dim * st["front"] * (.42 + .55 * st["puff"]))[:, None]
    if landed:                                               # locked shadows, with an edge of green round them
        rim = (np.abs(p.y - .80) < .05) & p.post
        world += c["smoke"] * (rim * st["front"] * (.25 + .7 * hit))[:, None]
    rgb += world * (alive * s.light)

    # --- sparks ----------------------------------------------------------------------------------------
    for one in st["sparks"]:
        one[0] += beats
        away = np.sqrt((x - one[1][0]) ** 2 + (p.y - one[1][1]) ** 2 + (p.z - one[1][2]) ** 2)
        shell = np.clip(1.5 - np.abs(away - .2 - 1.7 * one[0]) / .13, 0, 1) * ((st["line"] * 5.5) % 1.0 < .6) * np.clip(1.2 - one[0] / 1.3, 0, 1)
        rgb += c["burn"] * (shell * st["front"] * alive * s.hero_light * 1.3)[:, None]
    st["sparks"] = [o for o in st["sparks"] if o[0] < 1.5]
