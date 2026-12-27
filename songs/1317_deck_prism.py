"""Morning below deck. Notes move a cut-glass lens in the overhead planks,
spilling mint, apricot and ice down the uprights. A pair of boot shadows
crosses the hatch on a kick. When the hatch flies open four shafts swing
with the roll, the snare catching their reflections on the floorboards.
The second swell splits the shafts into opposing fans."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Prisma", "artist": "Netsky", "bpm": 176, "seconds": 360}
SWATCHES = {"mint": "#18ffac", "apricot": "#ff9151", "ice": "#5ccaff",
            "day": "#fffbd5", "sea": "#007377"}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.3).T.astype(np.float32)
    glass = np.flatnonzero((y > .78) & (z > .78))
    floor = np.flatnonzero(y < -.81)
    posts = np.flatnonzero(g.post)
    # A bevel on each strip refracts the same note at a different angle.
    facet = (x + .59 * (y - z))[glass]
    return dict(score=Score(), hero=Hero("lead", 375, 1050),
                x=x, y=y, z=z, deep=(1 - z) * .5, down=(1 - y) * .5,
                glass=glass, facet=facet, floor=floor, fx=x[floor], fz=z[floor],
                posts=posts, port=x[posts] < 0, py=y[posts], pz=z[posts],
                gain=(.58 + .42 * z), roll=0., boot=9., step=1, spray=9.,
                pitch=0., center=0., split=.1, age=9., opened=0, notes=[])


def pane(p, w):
    return np.clip((w - abs(p)) * 45 + .5, 0, 1)


def light(rgb, ids, tint, intensity):
    for i in range(3):
        rgb[ids, i] += tint[i] * intensity


def render(f, rgb):
    w, c = f.state, f.colour
    if f.discontinuity:
        w.update(hero=Hero("lead", 375, 1050), notes=[], roll=0., step=1,
                 spray=9., boot=9., opened=0, age=9., pitch=0., center=0.)
    h = w["hero"]
    s = w["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    if s.drop:
        w["opened"] = e.beats
    n = e.beats - w["opened"]
    phrase, scene = n // 8 % 4, n // 32 % 4
    live = min(1., 3.5 * f.energy)
    sun = min(1., max(0., (12 - s.since) / 4))
    power = max(s.drive, .6 * e.drive, sun)
    aperture = max(sun, power * (.38 + .62 * s.storm))
    w["age"] += dt
    if h.note:
        w["pitch"] = min(.76, max(-.76, 1.9 * (h.pitch - .46)))
        w["age"] = 0.
        w["notes"] = (w["notes"] + [[0., h.pitch]])[-3:]
    w["center"] += (w["pitch"] - w["center"]) * (1 - np.exp(-dt * 22))
    w["split"] += (e.rumble - w["split"]) * (1 - np.exp(-dt * 7))
    w["roll"] += dt * np.pi * (.077 + .105 * power + .036 * (phrase % 2))
    roll = np.sin(w["roll"])
    w["boot"] += dt
    if e.kick or s.drop:
        w["boot"] = 0
        w["step"] *= -1
    w["spray"] = 0 if e.snap or s.drop else w["spray"] + dt
    # The ship heels: the patches on the deck swing farther than the glass.
    # The return has the two groups of panes pivot on opposite hinges.
    x, y, z, down = w["x"], w["y"], w["z"], w["down"]
    fan = s.drops >= 2 if scene % 2 == 0 else scene == 1
    lean = (.33 + .47 * aperture) * roll + .16 * w["center"]
    if fan:
        lean = lean * np.sign(x) + .12 * np.cos(w["roll"])
    pitch = (.36 if phrase < 2 else -.36) * w["deep"]
    q = x + lean * (down + .11) + pitch + .11 * np.sin(w["roll"] * .58)
    # Four parallel panes, two central ones and two grazing the posts.
    # On alternating answers a pair swings in from the other side.
    if scene >= 2:
        q = .8 * q + .28 * y * (1 if phrase < 2 else -1)
    spread = .62 + .105 * np.cos(w["roll"] * .5) - .085 * w["split"]
    width = .029 + .041 * aperture + .042 * w["split"] + .038 * sun
    strength = w["gain"] * (.15 + .46 * aperture + .24 * sun)
    if aperture < .32:
        strength *= np.clip(1.2 - down * 1.45, 0, 1)
    for j, name in zip((-1.5, -.5, .5, 1.5), ("mint", "ice", "mint", "apricot")):
        d = q - j * spread
        beam = pane(d, width)
        rgb += (beam * strength)[:, None] * c[name]
    # Falling refractions. The two posts see different halves of the chord.
    py, port, pz = w["py"], w["port"], w["pz"]
    prism = .57 * roll + np.where(port, .25, -.25)
    pool = pane(py - prism, .15 + .19 * w["split"])
    light(rgb, w["posts"], c["sea"], pool * (.57 + .42 * pz))
    for note in w["notes"]:
        age, key = note
        drift = np.where(port, key, 1 - key)
        spot = 1.04 - age * (.87 + .52 * drift)
        cut = pane(py - spot, .086 + .09 * key)
        tint = c["apricot"] if key < .44 else c["mint"]
        light(rgb, w["posts"], tint, cut * (.55 + .45 * pz) * max(0., 1 - age * .38))
        note[0] += dt
    w["notes"] = [a for a in w["notes"] if a[0] < 2.4]
    # The snare skims two reflected panes across the floor. A turquoise
    # footprint reaches the floor at the same instant as the overhead boot.
    fx, fz = w["fx"], w["fz"]
    if w["spray"] < 1.:
        ref = abs(fx + .24 * fz * roll) - 1.27 * w["spray"]
        light(rgb, w["floor"], c["ice"], pane(ref, .255) * (.53 + .45 * fz) * (.32 + .62 * power))
    step = w["step"] * (.72 - 1.88 * w["boot"])
    if w["boot"] < 1.14:
        footprint = pane(fx - step + .42 * (1 - fz), .37)
        light(rgb, w["floor"], c["mint"], footprint * (.56 + .43 * fz) * power)
    hold = .32 + .68 * min(1., max(0., s.togo / 8))
    rgb *= s.light * hold * (1 - .24 * h.shine)
    # Brightest facet follows the last clear tone. A quiet note still
    # leaves two tinted bevels when the shafts have dwindled to nothing.
    u, lens = w["facet"], w["glass"]
    d = u - (.78 * w["center"] + .15 * roll)
    size = .16 + .12 * h.shine + .105 * sun
    glint = np.exp(-w["age"] * 4)
    top = s.hero_light * (.54 + .46 * hold)
    light(rgb, lens, c["day"], pane(d, size) * top * (.6 + .48 * h.level + .34 * glint))
    light(rgb, lens, c["mint"], pane(d + size + .15, .085) * top * .82)
    light(rgb, lens, c["apricot"], pane(d - size - .15, .085) * top * .93)
    if w["boot"] < 1.14:
        shadow = np.maximum(pane(u - step, .205), pane(u - step - w["step"] * .44, .109))
        rgb[lens] *= (1 - shadow * (.83 - .52 * sun))[:, None]
    rgb *= live
