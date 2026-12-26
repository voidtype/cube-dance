"""Jungle Tekno. Wet green rims hang across the front in tiers. Each snare
slashes one loose, its halves slipping down opposite sides of the frame.
Through the gaps a stack of amber bins comes into view. The kick punches
the grilles out, the bass bends their throats, and the cut stems lash back
in between. On the return the two stacks trade blows in cross rhythm."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Jungle Tekno", "artist": "Drumsound & Bassline Smith", "bpm": 174.0, "seconds": 231}
SWATCHES = {"leaf": "#00b955", "sap": "#9cdf39", "blade": "#defff3",
            "box": "#ff7500", "cone": "#ffbd25"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    front = z > .74
    rails = cube.rails & (abs(z) > .74)
    # Use the four little truss cubes as the actual speaker cabinets.
    grille = cube.corners & front
    return dict(score=Score(), bass=Hero("bass", 46, 181), x=x, y=y, z=z,
                lip=grille & ~cube.diagonals, mesh=grille & cube.diagonals,
                front=front, near=np.where(front, 1., np.where(z>-.23, .53, .12)).astype('f'),
                lr=np.sign(x), pair=x*y>0, post=cube.posts, rails=rails,
                side=cube.rails & ~rails, rim=1-abs(x), vein=.14*np.sin(5*x+3*z),
                rake=4*g.grain, phase=0., t=0., hit=9., chop=9., cut=1, cuts=0,
                start=0, toss=9., turn=1, pitch=.4, hiss=0., high=0.)


def add(rgb, tone, value):
    for k in range(3):
        rgb[:, k] += tone[k]*value


def render(f, rgb):
    d, c = f.state, f.colour
    h = d["bass"]
    s = d["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        d.update(t=0., phase=0., hit=9., chop=9., cut=1, cuts=0, start=0,
                 toss=9., turn=1, pitch=.4, hiss=0., high=0.)
    if s.drop:
        d["start"] = e.beats
    n = max(0, e.beats-d["start"])
    part, act = n//8 % 4, (n//32+s.drops) % 4
    second = s.drops >= 2
    slam = min(1., max(0., (11-s.since)/3))
    go = max(s.drive, slam)
    # The full-weight passages between marked choruses still play the bins.
    yard = max(slam, go*(1. if s.drops else min(.32, max(0, s.opened-36)/180)))
    d["t"] += dt
    d["hit"] = 0. if e.kick or s.drop else d["hit"]+dt
    d["chop"] += dt
    d["toss"] += dt
    if e.snap and d["chop"] > .66:
        d.update(chop=0., cut=-d["cut"], cuts=d["cuts"]+1)
    if h.note:
        d.update(turn=-d["turn"], pitch=h.pitch, toss=0.)
    d["phase"] += dt*(.21+.32*e.rumble+.12*part)
    d["hiss"] = max(0., d["hiss"]-dt*3.8)
    if e.air > d["high"]+.055 and .28 < f.audio.beat < .83:
        d["hiss"] = 1.
    d["high"] += (e.air-d["high"])*min(1., 3*dt)
    x, y, z = d["x"], d["y"], d["z"]
    t, chop, cut, lr = d["t"], d["chop"], d["cut"], d["lr"]
    thud = np.exp(-d["hit"]*3.1)
    # Hanging curved leaves. The falling half bends away faster below
    # the cut. Slow their replacement as the sound system comes into view.
    slant = (.58, -.87, .88, -.53)[part]
    bend = d["vein"] + .12*np.sin(.62*t+2.8*z)
    fall = min(chop, 1.6)**2 * (.37+.24*lr*cut)
    plane = y + x*slant + .41*z + bend
    seam = (plane+.21*t+fall) * (1.03 if act%2 else .82)
    edge = abs(seam-np.rint(seam))
    leaf = np.clip((.111-.068*yard-edge)*48, 0, 1)
    # Only the cut stalks survive the drop. Lash outward from the posts.
    stem = abs(y - .59*np.sin(2.7*d["phase"]+lr*(1.3+.6*thud)+z))
    whip = np.clip((.145+.055*e.rumble-stem)*30, 0, 1)*d["post"]*d["front"]
    green = leaf*(1-.9*yard) + whip*(.55+.35*go)
    add(rgb, c["leaf"], green*d["near"]*(.88+.12*thud))
    add(rgb, c["sap"], (edge < .036)*d["near"]*(.57-.44*yard))
    if chop < 1.04:
        # One blade right across the front, a sharp leading edge, a short
        # green wake. Its inclination reverses on consecutive breaks.
        slash = y+cut*x*(.67 if act < 2 else 1.05)+.23*(z-1) - 1.89 + 4.16*chop
        blade = np.clip((.205-abs(slash))*12, 0, 1)
        add(rgb, c["blade"], blade*d["near"]*(.80-.28*chop))
        add(rgb, c["sap"], np.clip((.14-abs(slash-.48))*12, 0, 1)*d["near"]*.48)
    # Skipping hats leave little nicks in the stems by the roof.
    if d["hiss"] > 0:
        add(rgb, c["sap"], d["side"]*(y>0)*(d["rake"]>1.6)*d["hiss"]*.78)
    # Speaker boxes revealed one grille at a time, then in full pairs.
    pair = d["pair"] if part < 2 else ~d["pair"]
    chosen = pair if act%2 else (lr*d["turn"] > 0)
    if second and n%4 >= 2:
        chosen = ~chosen
    weight = np.where(chosen, 1., .10+.72*slam)
    exposed = np.where(chosen, min(.45, d["cuts"]*.018), .0)*(1-yard)
    add(rgb, c["box"], d["lip"]*(yard*weight*(.60+.36*thud)+exposed))
    add(rgb, c["cone"], d["mesh"]*weight*yard*(.18+.62*thud+.26*slam))
    # Kick drives a square piston inwards along the top and bottom edges.
    gap = d["rim"]-.27-.48*thud
    if act == 2:
        gap = d["rim"]-.76+.46*thud
    piston = np.clip((.124+.074*slam-abs(gap))*32, 0, 1)*d["rails"]
    piston *= d["front"] & ((y*cut > 0) | (slam > .1) | (part == 1))
    add(rgb, c["box"] if s.drops else c["sap"], piston*(.24+.59*go+.21*thud))
    # Bass mouth. Pitch sets the distance between the two jaws. On the
    # later breaks one stack inhales while its neighbour breathes out.
    inhale = np.exp(-d["toss"]*3.4)
    opening = .14+.28*h.level+.23*d["pitch"]+.13*inhale
    if second or part == 3:
        opening = np.where(lr*d["turn"] > 0, opening, .8-opening)
    shift = .16*np.sin(d["phase"]*2)*lr if part%2 else 0.
    jaw = abs(abs(y+shift)-opening)
    width = .095+.065*h.level+.064*slam
    lip = np.clip((width-jaw)*35, 0, 1)*d["post"]
    power = (.24+.52*go+.24*yard)*(.63+.45*h.level+.22*slam)
    add(rgb, c["cone"] if s.drops else c["leaf"], lip*power*np.where(d["front"], 1., .46*slam))
    if slam:
        # Big ports open in depth behind the four mouths.
        ports = d["side"]*(abs(z-.34*lr*cut)<.31)
        add(rgb, c["box"], ports*slam*(.62+.37*thud))
    # Keep coincident snare, bass and leaf highlights from flaring together.
    np.minimum(rgb, .94, out=rgb)
    rgb[:, 1] *= .81
    rgb *= min(1., 4*f.energy)*s.light*min(1., .21+.098*s.togo)
