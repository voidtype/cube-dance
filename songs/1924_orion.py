"""Orion holds three ice stars still on the front lintel as blue dust turns behind him.
The lead plucks one star by pitch and throws its light down a bow limb. The sub feeds
Betelgeuse and Rigel, the kick peels shells off them and snare splinters fly the other
way. In the break only the belt and the night sky remain. A drawn bow shoots straight
through the stars at the drop. On the return it shoots both ways across a second belt."""
import numpy as np
from cube_dance.songkit import Place, Score, Hero

API = 1
SONG = {"title": "Orion", "artist": "Feed Me", "bpm": 127.99, "seconds": 308}
SWATCHES = {"rigel": "#125bff", "giant": "#ff3409", "ice": "#e8faff",
            "sky": "#3512d8", "arc": "#31afff", "fire": "#ff9a27"}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.30).T
    front = z > .79
    belts = []
    for sign in (1, -1):
        i = np.flatnonzero(front & (y*sign > .79) & (abs(x) < .8))
        d = x[i] - .12 * (sign*y[i]-1)
        star = np.clip(np.rint(d/.51).astype(int), -1, 1)
        belts.append((i, x[i], abs(d-.51*star), star+1, sign*y[i]+.13*star))
    horns = []
    for k in (3, 5, 7, 1):
        r = g.gaps[:, k]*2
        i = np.flatnonzero(r < 1.66)
        horns.append((i, r[i], g.grain[i], z[i]))
    post = np.flatnonzero(front & (abs(x) > .8) & (abs(y) < .9))
    # Angle about the sight line. Rear stars seem to turn much more slowly.
    polar = np.arctan2(y, x)
    return dict(hero=Hero("lead", 315, 1010), score=Score(), horns=horns, belts=belts,
                post=post, y=y[post], side=np.sign(x[post]), dust=g.grain,
                sky=polar*3 + .68*z, speed=.72 + .32*z, edge=g.arm,
                t=0., spin=0., kick=9., snap=9., pitch=1, count=0, flare=np.zeros(3))


def paint(rgb, i, value, colour):
    for k in range(3):
        rgb[i, k] += value * colour[k]


def render(f, rgb):
    a, c = f.state, f.colour
    h = a["hero"]
    s = a["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        a.update(t=0., spin=0., kick=9., snap=9., count=0)
        a["flare"].fill(0)
    a["t"] += db
    a["kick"] = 0. if e.kick or s.drop else a["kick"] + db
    a["snap"] = 0. if e.snap and a["snap"] > .81 else a["snap"] + db
    a["flare"] *= np.exp(-db/.48)
    if h.note:
        a["pitch"] = min(2, int(h.pitch*3))
        a["flare"][a["pitch"]] = 1.
        a["count"] += 1
    alive = min(1., f.energy*3.6)
    blast = max(0., min(1., (10-s.since)*.5))
    go = max(blast, s.drive)
    rise = min(1., .32+s.opened/46) if not s.drops else 1.
    second = s.drops >= 2
    block = (int(s.since) if s.drops else e.beats)//8
    act = (s.scene + s.drops) % 4
    turn = 1 if block % 4 < 2 else -1
    a["spin"] += db*(.13 + go*(.19+.36*e.rumble)) * (1 if act < 2 else -1)
    # Dust in three spiral arms, with gaps punched out around each bright point.
    wheel = np.cos(a["sky"]-a["spin"]*a["speed"] + .8*np.sin(a["edge"]*5-a["t"]*.35))
    grain = a["dust"]
    nebula = np.clip((wheel-.28)*1.7, 0, 1)*(grain > .715)
    glint = (grain > .968-.046*e.air)*np.square(np.maximum(wheel, 0))
    rgb += (nebula*(.26+.16*go) + glint*.45)[:, None]*c["sky"]
    rgb += (glint*(.25+.65*e.air))[:, None]*c["arc"]
    # Two stars across a diagonal. A dark lane lies between the core and the
    # expanding kick front, which shatters into two concentric rims every 16.
    for j, (i, r, grit, z) in enumerate(a["horns"]):
        warm = j in (0, 3)
        col, rim = (c["giant"], c["fire"]) if warm else (c["rigel"], c["arc"])
        if j < 2:
            pulse = (j == (block & 1))
            core = .09 + go*(.11+.35*e.rumble+.10*pulse)*rise + .24*blast
            heart = np.clip((core-r)*17, 0, 1)
            if act == 2:
                heart *= np.clip((r-core*.45)*28, 0, 1)
            paint(rgb, i, heart*(.23+.55*go+.38*e.rumble+.27*blast), col)
            delta = r - (.22+1.58*a["kick"] + .18*pulse)
            shell = np.clip((.13+.05*rise+.06*blast-abs(delta))*12, 0, 1)
            if block % 4 >= 2 or second:
                shell += .58*np.clip((.096-abs(delta+.55))*22, 0, 1)
            paint(rgb, i, shell*go*(.96-.37*a["kick"])*(z*.25+.75), rim)
        else:
            split = (act == 3 or second or blast > 0)
            dist = r if split else 1.35-r
            ray = np.clip((.21-abs(dist-.12-1.97*a["snap"]))*12, 0, 1)
            paint(rgb, i, ray*(.18+.82*(grit>.49))*go*rise, c["ice"])
            if split:
                paint(rgb, i, np.clip((.24+.27*e.air+.22*blast-r)*15, 0, 1)*go*.77, col)
    # The two tips of the bow converge as the string pulls back. The lead
    # makes them jump to different draw lengths, like a stopped string.
    draw = max(0., 1-s.togo/16)
    side = a["side"] * turn
    limb = a["y"] + (.19*side if act % 2 else 0)
    extent = (.81-.62*draw-.22*h.shine+.10*np.sin(a["t"]*1.57))
    gap = abs(limb)-extent
    bow = np.clip((.125+.07*blast-abs(gap))*25, 0, 1)
    paint(rgb, a["post"], bow*(.22 + .52*go*rise+.20*draw), c["arc"])
    rgb *= alive * s.light * (1-.63*draw) * (1-.22*h.shine) * (1+.34*blast)

    # The belt is stationary. Pitch selects which of the three has a diffraction
    # spike and which limb of the bow catches its reflection.
    gleam = alive*s.hero_light*(1-.39*draw)
    for j, (i, x, d, star, tilt) in enumerate(a["belts"]):
        if j and not (second or act == 3 and go > .6):
            continue
        hit = a["flare"][2-star if j else star]
        rgb[i] *= .08 if s.since > 8 else .22
        point = np.clip((.060+.064*hit-d)*52, 0, 1)
        shine = point*(.66+.72*hit+.17*(tilt>.95)) + .21*hit*(d<.17)
        paint(rgb, i, shine*gleam*(.95 if j else 1.), c["ice"])
        # One bolt through all three stars, then an answering shot every eight beats.
        if s.since < 64 and go > .45:
            age = s.since % 8
            behind = 1.53*age-.74-x*turn*(1-2*j)
            arrow = np.clip((.18-abs(behind))*21, 0, 1)
            tail = np.clip(1-behind/.72, 0, 1)*(behind>.15)
            paint(rgb, i, (arrow+.63*tail)*gleam, c["ice"])
    dart = a["y"] * (1-2*(a["count"]%2))
    pos = .72-.63*a["pitch"]
    flick = np.clip((.17-abs(dart-pos))*18, 0, 1)
    accent = max(a["flare"][a["pitch"]], h.level)
    paint(rgb, a["post"], flick*accent*gleam*(.7+.42*side), c["ice"])
