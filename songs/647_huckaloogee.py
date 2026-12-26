"""A hillbilly contraption, bolted together out of the cube. One end of it is a big wooden wheel with a bent crank, and each
bass note yanks the handle round a notch. A leather belt runs over the front rails to a second wheel, but it slips: it hangs, squeals,
then catches up all at once. At the back stands the still, a copper pot that shivers harder as the pressure climbs,
with mossy hooch dripping along its pipe into a jar. The intro bolts it on a part at a time. In the breakdown the works idle
and only the drips keep going.
The drop blows the cork. It shoots from the top of the still and ricochets round the frame, corner to corner, and the crank
spins backwards. Later the belt comes off and whips round the whole cube like a snake, and the entire thing rattles on its bolts.
The second time there are two corks, one from each end, and they pass each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
CROWD_TURN = 2  # its best side faces the crowd
SONG = {"title": "Huckaloogee", "artist": "Opiuo", "bpm": 172, "seconds": 248}
SWATCHES = {"copper": "#ff4a12", "leather": "#a85a10", "moss": "#4fc000", "hooch": "#c4ff5a", "bone": "#fff2d2"}
TAU = 2 * np.pi
FLIGHT = (6, 2, 3, 7, 5, 1, 0, 4, 6)  # the cork's way round, every corner once
WHIP = (3, 7, 5, 4, 6, 2)  # the loose belt's lap


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    x, y, z = xyz.T
    wheels = []
    for side in (-1, 1):
        idx = np.flatnonzero(side * x > 0.94)
        wheels.append((idx, (np.arctan2(y[idx], z[idx]) / TAU % 1).astype(np.float32), np.maximum(np.abs(y[idx]), np.abs(z[idx]))))
    belt = []
    for start, end, way in ((3, 7, 1), (1, 5, -1)):  # over the top to the right, home along the bottom
        idx, p = cube.route(start, end)
        keep = (p > 0.13) & (p < 0.87)
        belt.append((idx[keep], (p[keep] * way).astype(np.float32)))
    pot = np.flatnonzero((x > 0.9) & (z < -0.9))
    pipe, along = cube.route(6, 2)
    jar = np.flatnonzero((x < -0.9) & (z < -0.9) & (y < 0))
    lap = [(cube.route(a, b)[0], cube.route(a, b)[1] + j) for j, (a, b) in enumerate(zip(WHIP, WHIP[1:] + WHIP[:1]))]
    return {"hero": Hero("bass", 45, 260), "score": Score(), "y": y, "xyz": xyz, "wheels": wheels, "belt": belt, "pot": pot,
            "pipe": (pipe, along.astype(np.float32)), "jar": (jar, y[jar]), "lap": (np.concatenate([a for a, _ in lap]), np.concatenate([p for _, p in lap]).astype(np.float32)),
            "crank": 0.0, "want": 0.0, "slip": 0.0, "slip_v": 0.0, "drag": 0.0, "yank": 0.0, "drip": np.zeros(0), "full": 0.0,
            "corks": [], "shake": 0.0, "press": 0.2, "snake": 0.0, "spray": 9.0, "grain": cube.rng.random(cube.n).astype(np.float32)}


def render(f, rgb):
    s, c, h, cube = f.state, f.colour, f.state["hero"], f.cube
    o = s["score"].follow(f, h)
    ear, beats, rng = o.ear, min(f.dt / o.span, 0.5), cube.rng
    if f.discontinuity:
        s.update(corks=[], drip=np.zeros(0), want=s["crank"], slip=s["crank"], slip_v=0.0, spray=9.0)
    alive, storm = min(1.0, 3 * f.energy), o.storm
    idle = o.drive < 0.45 and storm < 0.5
    built = 4 if o.drops or idle and o.opened > 24 else min(4, 1 + o.opened // 20)
    scene = o.scene % 4 if storm > 0.45 else -1
    loose, rattle = scene == 1, scene == 2
    back = -1 if storm > 0.4 else 1  # it runs backwards once the cork's gone

    # --- the works -----------------------------------------------------------------------------------------
    s["yank"] *= np.exp(-beats / 0.6)
    if h.note:
        s["want"] += back * (0.125 + 0.06 * storm)
        s["yank"], s["drag"] = 1.0, 0.7  # the belt sticks for a moment
    s["want"] += beats * back * (0.012 if idle else 0.02 + 0.09 * storm)
    if o.since < 6:
        s["want"] -= beats * 0.30 * (1 - o.since / 6)
    s["crank"] += (s["want"] - s["crank"]) * (1 - np.exp(-beats / 0.22))
    s["drag"] -= beats
    if s["drag"] < 0:  # then goes all at once, too far, and settles
        s["slip_v"] += beats * ((s["crank"] - s["slip"]) * 14 - s["slip_v"] * 3.2)
    else:
        s["slip_v"] *= np.exp(-beats / 0.15)
    s["slip"] += beats * s["slip_v"]
    s["press"] += (np.clip(0.25 + 0.5 * h.level + 0.6 * ear.lift + 0.15 * storm, 0, 1) - s["press"]) * (1 - np.exp(-beats / 3))
    s["shake"] = 0.05 * np.sin(TAU * 1.5 * ear.beats + 40 * s["crank"]) * (0.4 + s["yank"]) * (0.5 + s["press"])

    def wheel(which, turn, spokes, wide, tone, level):
        """A square wheel: dark, but for its spokes where they cross the rim."""
        idx, a, _ = s["wheels"][which]
        spoke = ((a - turn) * spokes % 1) < wide * spokes
        rgb[idx] += np.multiply.outer(spoke * level, tone)

    # --- the belt: stitched leather ----------------------------------------------------------------------------
    if built >= 2 and not loose:
        for idx, p in s["belt"]:
            beat = (p * 4 - s["slip"] * 8) % 1
            rgb[idx] += np.multiply.outer((beat < 0.46) * alive * (0.25 if idle else 0.9), c["leather"])
            rgb[idx] += np.multiply.outer((beat < 0.10) * alive * (0.4 + 0.6 * min(1.0, abs(s["slip_v"]))), c["bone"])
    if built >= 3:
        wheel(1, -s["slip"] * 1.5 if back < 0 and o.drops % 2 == 0 else s["slip"] * 1.5, 3, 0.035, c["leather"], alive * (0.2 if idle else 0.85))
    if loose:  # off its wheels: a long whip round six edges
        s["snake"] = (s["snake"] + beats * (0.55 + 0.9 * s["yank"])) % 6
        idx, p = s["lap"]
        gone = (s["snake"] - p) % 6
        lash = (gone < 2.3) & ((gone * 5) % 1 < 0.72)
        rgb[idx] = np.where((gone < 2.3)[:, None], 0, rgb[idx])
        rgb[idx] += np.multiply.outer(lash * alive, c["leather"])
        rgb[idx] += np.multiply.outer(gone < 0.14, c["bone"])

    # --- the still ------------------------------------------------------------------------------------------------
    if built >= 4:
        pot, y = s["pot"], s["y"]
        height = -1.25 + 2.3 * s["press"] + 2 * s["shake"]
        rgb[pot] = 0
        full = y[pot] + s["shake"] * 3 * np.sign(s["xyz"][pot, 0] - 1.15) < height
        hoop = (np.abs((y[pot] - s["shake"]) % 0.5 - 0.25) < 0.035)  # riveted bands
        rgb[pot] += np.multiply.outer((full & ~hoop) * alive * (0.55 + 0.6 * s["yank"]), c["copper"])
        rgb[pot] += np.multiply.outer((full & hoop) * alive * 0.8, c["bone"])
        # drips along the pipe, one for every other beat, into the jar
        if ear.beat and ear.beats % (4 if storm > 0.4 else 2) == 0 or idle and not len(s["drip"]):
            s["drip"] = np.append(s["drip"], 0.0)[-5:]
        s["drip"] = s["drip"] + beats * 0.16
        s["full"] += beats * (0.30 * (s["drip"] > 1).any() - 0.012)
        s["full"] = float(np.clip(s["full"] % 1.0, 0, 1))
        s["drip"] = s["drip"][s["drip"] < 2]
        idx, p = s["pipe"]
        jar, jy = s["jar"]
        for d in s["drip"]:
            if d < 1:
                rgb[idx] = np.where((np.abs(p - d) < 0.055)[:, None], c["hooch"] * alive, rgb[idx])
            else:
                rgb[jar] += np.multiply.outer(np.abs(jy + (d - 1) * 1.25) < 0.07, c["hooch"] * alive)
        rgb[jar] += np.multiply.outer((jy < -1.3 + 0.8 * s["full"]) * alive * 0.7, c["moss"])

    if rattle:  # every bolt works loose: the eight corners jump by turns
        for k, idx in enumerate(cube.corner):
            if (k + ear.beats) % 4 == 0:
                rgb[idx] += c["moss"] * (1.1 * ear.thump)
    rgb *= o.light

    # --- the crank. It's the hero, so it goes on top --------------------------------------------------------------
    glow = alive * o.hero_light
    idx, a, _ = s["wheels"][0]
    wheel(0, s["crank"] + 0.44, 1, 0.12, c["copper"], glow * (0.55 + 0.35 * h.level))  # its counterweight
    off = (a - s["crank"] + 0.5) % 1 - 0.5
    arm = np.abs(off) < 0.052 + 0.022 * s["yank"]
    bent = (off > 0.052) & (off < 0.12) & (s["xyz"][idx, 0] < -1.2)  # and the bend in it
    rgb[idx] = np.where(arm[:, None], c["bone"] * glow, rgb[idx])
    rgb[idx] = np.where((bent & ~arm)[:, None], c["hooch"] * glow * (0.4 + 0.6 * s["yank"]), rgb[idx])

    # --- the cork ---------------------------------------------------------------------------------------------------
    s["spray"] += beats
    pop = o.drop or storm > 0.5 and ear.beat and o.since > 8 and round(o.since) % 16 == 0
    if pop and (o.drop or not s["corks"]):
        s["corks"] = [[0.0, 0]] + ([[0.0, 7]] if o.drops % 2 == 0 else [])
        s["spray"] = 0.0
    if s["spray"] < 3:  # hooch goes up after it: a fan of moss along the top, out from the still
        reach = 2.9 * (1 - (1 - min(1, s["spray"] / 1.2)) ** 2)
        far = np.abs(s["xyz"][:, 0] - 1.3) + np.abs(s["xyz"][:, 2] + 1.3)
        jet = (s["y"] > 1.0 - 0.5 * s["spray"] / 3) & (far < reach) & (s["grain"] < 1.1 - s["spray"] / 3)
        rgb += np.multiply.outer(jet * (1 - s["spray"] / 3), c["moss"] * 1.2)
    for cork in s["corks"]:
        cork[0] += beats * (2.2 if cork[0] < 3 else 1.3)
        for leg in range(max(0, int(cork[0]) - 2), min(8, int(cork[0]) + 1)):
            idx, p = cube.route(FLIGHT[leg] ^ cork[1], FLIGHT[leg + 1] ^ cork[1])
            behind = cork[0] - leg - p
            rgb[idx] = np.where(((behind > 0) & (behind < 0.24))[:, None], c["bone"], rgb[idx])
            wake = (behind >= 0.24) & (behind < 1.1) & ((behind * 6) % 1 < 0.4)
            rgb[idx] += np.multiply.outer(wake * (1 - behind / 1.2), c["hooch"])
    s["corks"] = [v for v in s["corks"] if v[0] < 9.5]
