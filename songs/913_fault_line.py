"""Heartbreaker. Eight ruby points, a steel chisel tapping at the top seam and a
second, softer heartbeat in the foot of the stone. The singer draws a hot white
fault between the two front posts. At the hook the stone cleaves, the halves
fly to opposite corners and catch a tooth out of true on the rebound. The last
break sends the cut up from below and leaves two separate beating hearts."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Heartbreaker", "artist": "MSTRKRFT", "bpm": 127.39, "seconds": 194}
SWATCHES = {"ruby": "#ed0025", "wine": "#8d0039", "cut": "#ff3455",
            "steel": "#7ca4d7", "voice": "#fff0db"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # Distance along the two halves of the silhouette, top seam to bottom.
    u = np.where(cube.posts, 2-y, np.where(y > 0, abs(x), 4-abs(x)))
    u = np.where(cube.corners, 2-np.sign(y)+.45*(abs(x)-abs(y))*np.sign(y), u)
    side = np.sign(x)
    plane = (abs(z) > .74) & (cube.posts | cube.corners | (abs(x) < .78))
    depth = cube.rails & ~plane
    face = plane & (z > 0)
    return dict(score=Score(), hero=Hero("voice", 315, 850), u=u, side=side,
                face=face, plane=plane, depth=depth, z=z, y=y,
                slope=.46*(1-abs(z))+.27*(1-np.maximum(abs(x), abs(y))),
                lace=cube.diagonals, tap=8., snap=8., ringing=0., pitch=.48,
                t=0., flip=1, sub=0., count=0)


def band(delta, width):
    return np.clip((width-np.abs(delta))*32+.5, 0, 1)


def add(rgb, colour, weight):
    for k in range(3):
        rgb[:, k] += colour[k]*weight


def render(f, rgb):
    d, c = f.state, f.colour
    h = d["hero"]
    s = d["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        d.update(tap=8., snap=8., ringing=0., pitch=.48, t=0., sub=0., count=0)
    if s.drop:
        d["count"] = e.beats
    d["t"] += dt
    n = max(0, e.beats-d["count"])
    block, scene = n//8 % 4, s.scene % 4
    last = s.drops > 1
    impact = max(0., min(1., (10-s.since)/2))
    drive = max(s.drive, impact)
    d["tap"] = 0. if e.kick or s.drop else d["tap"]+dt
    d["snap"] = 0. if e.snap else d["snap"]+dt
    d["sub"] += (e.rumble-d["sub"])*(1-np.exp(-dt/.19))
    d["ringing"] *= np.exp(-dt/.45)
    if h.note:
        d.update(pitch=h.pitch, ringing=1., flip=-d["flip"])
    t, tap, sub = d["t"], d["tap"], d["sub"]
    side, face, plane, u = d["side"], d["face"], d["plane"], d["u"]
    # Move the fault through the gem in a different direction every eight bars.
    skew = side * (-1 if (block >= 2) != last else 1)
    drift = .14*np.sin(t*np.pi/4) * (1-drive)
    offset = (.12, -.19, .31, -.28)[scene] + drift
    if s.since < 8:
        # two beats to pull apart, hold, recoil in half a beat
        travel = min(1., s.since/1.4, max(0., (4-s.since)*2))
        offset = .63*travel - .18*(s.since >= 4)
    v = u + skew*offset + d["slope"] * np.sign(u-2)
    diagonal = (skew > 0) == (u < 2)
    r = np.minimum(abs(v-1), abs(v-3))
    width = .102+.10*drive+.115*impact+.084*sub + .044*(block%2)
    # Dark cleft between two bevels. On alternate phrases only the long
    # diagonal reaches the back, then the complementary one answers.
    broad = diagonal if scene%2 == 0 else ~diagonal
    active = (face & (broad | ~f.cube.corners)) | (plane & broad & (drive > .4))
    body = band(r, width*np.where(broad, 1., .66)) * active
    bevel = band(r-width-.085, .032+.025*drive) * (active | (face & ~broad))
    ruby = (.49+.29*drive+.33*impact) * np.where(face, 1., .58)
    add(rgb, (c["ruby"] if scene != 1 else c["wine"]*1.4), body*ruby)
    add(rgb, c["cut"], bevel*(.46+.46*sub+.21*impact))
    # The kick drives a wedge between the halves. The bass forces open a
    # fork at the opposite seam, with a second impulse after the first.
    seam = 4-u if last or scene == 2 else u
    dist = seam + d["slope"]*1.4
    jab = np.exp(-tap*3.5)
    edge = .10+.63*jab
    steel = band(dist-edge, .105+.13*jab) * face
    add(rgb, c["steel"], steel*(.28+drive*(.32+.54*jab)))
    heart = np.exp(-((tap-.34)/.16)**2)
    foot = 4-seam
    pulse = band(foot-.16-.44*sub, .09+.14*sub+.07*heart) * face
    add(rgb, c["ruby"], pulse*(.22+.82*sub+.38*heart)*drive)
    if d["snap"] < .86:
        # A chip of each facet breaks away down the depth rails.
        chip = band(d["z"]-1+2.3*d["snap"], .29) * d["depth"]
        add(rgb, c["steel"], chip*drive*(1-d["snap"]*.75))
        add(rgb, c["cut"], d["lace"]*broad*face*drive*np.exp(-4*d["snap"]))
    if impact:
        shard = band(abs(d["z"])-.22-.45*jab, .24)*d["depth"]
        add(rgb, c["cut"], shard*impact)
    rise = min(1., .32+.085*max(0., s.togo))
    rgb *= s.light*rise*(1-.23*h.level)*(1+.24*impact)
    # A syllable engraves an oblique slash through one post and its answer
    # in the other. The cut stays open through a held vowel.
    p = d["pitch"]*.65+.35*h.pitch if h.on else d["pitch"]
    shine = max(d["ringing"], h.level)
    aim = 2+(.46-p)*1.48
    shift = (.31+.21*(1-drive))*side*d["flip"]
    if block%2:
        shift += .25*skew*np.sin(t*np.pi/2)
    if impact:
        shift = skew*(.64 if last else .24)
    delta = u-aim-shift+side*d["slope"]*1.6
    front = band(delta, .095+.15*shine+.07*impact)*face
    line = band(abs(delta)-.36, .043)*face
    add(rgb, c["voice"], front*(.24+shine+.32*impact)*s.hero_light)
    add(rgb, c["cut"], line*(.44+.48*shine)*s.hero_light)
    rgb *= min(1., 3.5*f.energy)
