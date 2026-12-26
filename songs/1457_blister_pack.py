"""An action figure still in his packet. A stiff clear box with a pink card at the back, and on the
front a teal hero spread across the window, held at ankles, wrists and neck by white wire ties. Every
sung note is him straining at one limb, and every eight bars a tie untwists. In the breakdown the
shop ties him up again. At the drop a teal fist flies through the box, the window is punched out from
its middle to its corners, and he cartwheels along the top rail and strikes a new pose in each corner
while the empty packet tumbles behind him. The second time there are two of him."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, box, inside, skin, turned

API = 1
SONG = {"title": "Break Free", "artist": "Danny Byrd", "bpm": 175.0, "seconds": 301}
SWATCHES = {"teal": "#00d8b8", "deep": "#006a78", "tie": "#fff6ea", "card": "#ff1f78", "price": "#ff8a00",
            "film": "#8fc4ff"}

ROOF = (3, 7, 6, 2)                                  # corners he visits, in order
WINDOW = (3, 7, 5, 1)
POSES = ((1.5, 0.5, 0.9), (0.5, 1.6, 0.5), (0.9, 0.9, 1.7), (1.7, 1.2, 0.3), (0.4, 0.4, 1.9), (1.3, 1.3, 1.3))


def setup(cube):
    at, p = Place(cube), np.asarray(cube.xyz, np.float32)
    x, y, z = p.T
    front, post = z > 1.0, np.abs(x) > 1.0
    left, top = x < 0, y > 0
    # legs, arms (they bend in along the top rail) and head, each only where the window frame is
    limb = np.full(cube.n, -1)
    limb[front & post & left & (y < -0.22)] = 0
    limb[front & post & ~left & (y > 0.08)] = 1
    limb[front & post & ~left & (y < -0.22)] = 2
    limb[front & post & left & (y > 0.08)] = 3
    limb[front & top & (y > 1.0) & (np.abs(x) < 0.34)] = 4
    # how far each light is along the front from the middle of each tie, in metres
    ties = []
    for sx, ty in ((-1, -0.72), (1, 0.62), (1, -0.72), (-1, 0.62)):
        ties.append(np.where(front & post & (x * sx > 0), y - ty, 9.0))
    ties.append(np.where(front & (y > 1.0), np.abs(x) - 0.5, 9.0))
    outer = ((np.abs(x) > 1.26) * 1 + (np.abs(y) > 1.26) + (np.abs(z) > 1.26)) >= 2
    corner = np.asarray(cube.corner_xyz, np.float32)
    # each corner as three separate limbs: distance from the corner down each axis, 9 elsewhere
    reach = np.full((8, 3, cube.n), 9.0, np.float32)
    for c in range(8):
        off = np.abs(p - corner[c])
        for k in range(3):
            rest = np.delete(off, k, axis=1).max(axis=1)
            reach[c, k] = np.where(rest < 0.34, off[:, k], 9.0)
    return {"hero": Hero("voice", 380, 1300), "score": Score(), "at": at, "p": p, "limb": limb, "ties": ties,
            "outer": outer.astype(np.float32), "front": front, "reach": reach, "corner": corner,
            "card": ((z < -1.0) & (np.floor((x + y) / 0.42) % 2 == 0)).astype(np.float32),
            "face": np.hypot(x, y), "lace": Walkers(cube, 5), "pull": np.zeros(6), "loose": np.zeros(5),
            "next": 0, "clock": 0.0, "slide": 0.0, "tumble": 0.0}


def cartwheel(st, a, b, along, spin):
    """A five-limbed star rolling from corner a to b, lit where it touches the frame."""
    p, c = st["p"], st["corner"]
    d = (c[b] - c[a]) / 2.6
    mid = c[a] + (c[b] - c[a]) * along
    n = np.array([0, -1, 0], np.float32) if abs(d[1]) < 0.5 else np.array([-np.sign(c[a][0]), 0, 0], np.float32)
    body, hands = np.zeros(len(p), np.float32), np.zeros(len(p), np.float32)
    near = np.flatnonzero(np.abs((p - mid) @ np.cross(d, n).astype(np.float32)) < 0.36)   # only his own flat side
    off = p[near] - mid
    u, v = off @ d, off @ n
    far = np.hypot(u, v)
    turn = (np.arctan2(v, u) - spin) * 5 / (2 * np.pi)
    side = np.abs(turn - np.round(turn)) * (2 * np.pi / 5) * far     # metres off the nearest limb
    body[near] = (far < 0.46) | (side < 0.30) & (far < 1.75)
    hands[near] = (side < 0.32) & (far > 1.35) & (far < 1.75)
    return body, hands


def paint(rgb, tone, light, cover=0.0):
    """Add light only where there is any, first hiding what's behind it."""
    i = np.flatnonzero(light > 0.004)
    if len(i):
        v = light[i, None].astype(np.float32)
        old = rgb[i]
        rgb[i] = (old * (1 - cover * np.minimum(v, 1)) if cover else old) + tone * v


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["pull"][:] = 0
        st["loose"][:] = 0
        st["clock"] = 0.0
    if s.drop:
        st["clock"] = 0.0
        st["loose"][:] = 1.0
    st["clock"] += beats
    st["slide"] += beats
    st["tumble"] += beats * 0.16
    out = float(np.clip((s.storm - 0.38) / 0.12, 0, 1))              # out of the packet?
    alive = 0.12 + 0.88 * min(1.0, 3 * f.energy)
    calm = 1 - min(1.0, s.drive * 1.4)

    # --- the packet: box edges, a glint sliding over the film, and the striped card
    glint = np.abs((st["p"] @ np.array([0.6, 0.65, 0.35], np.float32)) - ((st["slide"] / 8 % 1.0) * 5.6 - 2.8))
    shine = np.clip(3 - glint / 0.09, 0, 1)
    boxed = 1 - out
    paint(rgb, c["film"], st["outer"] * (0.13 + 0.75 * shine) * alive * boxed)
    paint(rgb, c["card"], st["card"] * alive * boxed * (0.10 + 0.26 * ear.rumble * s.drive + 0.10 * calm))

    if out > 0.01:
        # the empty packet, tumbling
        q = turned(st["p"], 1.3 * st["tumble"], 0.9 * st["tumble"], 0.5 + 0.6 * st["tumble"])
        shell = skin(box(q, 1.2, 1.2, 0.85), 0.2)
        paint(rgb, c["card"], shell * out * (0.62 + 0.30 * ear.rumble))
        # loose ties skitter off along the rails
        st["lace"].move(beats * 0.34)
        bits = st["lace"].light(0.13).max(axis=1)
        paint(rgb, c["tie"], bits * out * (0.35 + 0.35 * ear.air))

    rgb *= (1 - 0.45 * h.shine * (0.4 + 0.6 * boxed)) * s.light

    # --- the punch: a fist through the box, then the window goes from the middle outwards
    t = s.since
    if t < 3.5:
        rgb *= min(1.0, 0.15 + t / 3)
        fist = inside(ball(st["p"] * np.array([0.72, 0.72, 1.0], np.float32) - np.array([0, 0, -1.5 + 1.9 * t], np.float32), 1.38), 0.05)
        paint(rgb, c["teal"], fist * np.clip(2.4 - t, 0, 1))
        hole = 1.05 + 0.36 * t
        glass = st["front"] * (st["face"] > hole) * np.clip(3.2 - t, 0, 1)
        paint(rgb, c["tie"], glass * 0.95)

    # --- him
    st["pull"] *= np.exp(-beats / 0.8)
    if h.note:
        st["next"] = (st["next"] + 1 + (h.pitch > 0.6)) % 5
        st["pull"][st["next"]] = 1.0
    wide = 0
    if s.drops and s.calm > 8:
        wide = max(0, 4 - int((s.calm - 8) // 12))                   # tied up again, one every three bars
    elif s.drops:
        wide = 5
    else:
        wide = min(4, s.opened // 32)
    st["loose"] += np.clip((np.arange(5) < wide) - st["loose"], -beats / 5, beats / 5)
    if boxed > 0.01:
        glow = np.append(0.09 + 0.13 * h.level + 1.0 * st["pull"][:5], 0.0)[st["limb"]]
        paint(rgb, c["teal"], glow * boxed * alive * s.hero_light)
        paint(rgb, c["tie"], np.append(0.35 * st["pull"][:5] ** 2, 0.0)[st["limb"]] * boxed * alive * s.hero_light)
        for i, gap in enumerate(st["ties"]):
            go = st["loose"][i]
            if go >= 1:
                continue
            bow = 0.16 * st["pull"][i] * (1 if i in (1, 3, 4) else -1)
            # tied it is one hard white band. Coming undone it is two ends, winding apart
            part = np.abs(np.abs(gap - bow) - 0.55 * go)
            wire = (part < 0.075) * (1.0 if go < 0.02 else (1 - go) * (0.6 + 0.4 * np.cos(18 * go)))
            on = wire * boxed * alive * s.hero_light
            paint(rgb, c["tie"], on, 1.0)
    if out > 0.01 and t > 1.4:
        clock, pair = st["clock"], 2 if s.drops >= 2 else 1
        ring = WINDOW if s.scene % 2 else ROOF
        leg, part = int(clock // 8), clock % 8
        hot = 0.80 + 0.35 * h.shine
        for k in range(pair):
            a, b = ring[(leg + 2 * k) % 4], ring[(leg + 1 + 2 * k) % 4]
            if part < 4:
                body, hands = cartwheel(st, a, b, part / 4, part * np.pi / 2)
                paint(rgb, c["teal"], body * hot * out * s.hero_light, 0.9)
                paint(rgb, c["tie"], hands * 0.6 * out * s.hero_light)
            else:
                # the starburst off the front of the packet, popping behind him
                burst = np.abs(st["at"].gaps[:, b] * 2.6 - 1.75 - 0.9 * (part - 4) / 4)
                paint(rgb, c["price"], (burst < 0.14) * (0.9 * out * (8 - part) / 4))
                # frozen in the corner, a different pose every time, changed again halfway
                pose = POSES[(leg * 2 + (part >= 6) + 3 * k) % len(POSES)]
                snap = np.exp(-(part % 2) / 0.35)
                for j in range(3):
                    way = st["reach"][b, j]
                    arm = (way < pose[j]).astype(np.float32)
                    fistful = (way < pose[j]) & (way > pose[j] - 0.22)
                    paint(rgb, c["teal"], arm * hot * out * s.hero_light, 0.9)
                    paint(rgb, c["price"], fistful * (0.6 + 0.4 * snap) * out * s.hero_light)
    np.minimum(rgb, 1.0, out=rgb)
