"""Keep It Real. A knotted glass float rocks on the near edge of a tide pool.
Every clear note rolls it a little further, inverting the ripples seen through
its belly. The rope slips off at landfall and the float surfs a coral beach.
The returning tide splits around it on the second drop and floods the roof."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Keep It Real", "artist": "Loure", "bpm": 120.0, "seconds": 414}
SWATCHES = {"sea": "#006bb0", "glass": "#00ffad", "glint": "#dcfff1",
            "rope": "#ffb355", "coral": "#ff4931"}
KNOBS = {"current": Knob(1., .2, 2.), "diameter": Knob(1., .65, 1.45)}
PADS = {"skip": Pad("fire", "glint"), "ebb": Pad("hold", "sea")}


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32)/1.3).T
    # One unit to a corner from the centre of the sill. Unwrap the four
    # front edges so a reflection bends round the same corner as the float.
    u = np.where(abs(y) > abs(x), np.where(y < 0, x, 4-x),
                 np.where(x > 0, 2+y, 6-y))
    i = np.flatnonzero(z > .66)
    return dict(score=Score(), hero=Hero("lead", 342, 812), x=x, y=y, z=z,
                u=u[i], front=i, near=np.where(z>.7, 1., .48).astype(np.float32),
                strand=(np.maximum(abs(x),abs(y))>.93), grain=cube.rng.random(cube.n).astype(np.float32),
                roll=0., tide=0., side=1, kick=9., snap=9., push=0., flare=0.,
                start=0, trip=0, surf=0., origin=0., low=0.)


def ribbon(d, w):
    return np.clip((w-abs(d))*26+.5, 0, 1)


def paint(rgb, amount, tone):
    for j in range(3):
        rgb[:, j] += amount*tone[j]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",342,812), kick=9., snap=9., push=0.,
                 roll=0., side=1, start=0, trip=0, surf=0., flare=0., low=0.)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    x,y,z = v["x"],v["y"],v["z"]
    if s.drop:
        v.update(roll=0., push=0., trip=s.drops, start=e.beats, tide=0., surf=1.)
        if f.track and f.track.phrase:
            v["trip"] = max(s.drops, sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                         for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1))
    n = e.beats-v["start"]
    returning = v["trip"] >= 2
    act = (s.scene+2*returning)%4
    crest = min(1., max(0., (10-s.since)/2))
    go = max(s.drive, crest)
    v["surf"] += (max(crest, s.storm*go)-v["surf"])*(1-np.exp(-b/2))
    land = v["surf"] if s.drops else 0.
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.19))
    low = v["low"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["origin"] = v["roll"]
    if h.note or f.pad["skip"].pressed:
        v["push"] += .18+.49*h.pitch
        v["flare"] = 1.
    if f.pad["skip"].pressed:
        v["push"] += 1.6
    v["flare"] *= np.exp(-b/.42)
    move = v["push"]*(1-np.exp(-b/.21))
    v["push"] -= move
    direction = (-1 if f.pad["ebb"].held or f.reverse else 1)*(-1 if returning else 1)
    v["tide"] += b*f.knob["current"]*(.25+.45*go+.34*low)*direction
    t = v["tide"]
    if s.since < 4:
        # The knot slips. Ride from the waterline to the crown in four beats.
        v["roll"] = direction*(4-(4-s.since)**2/4)
    elif not f.freeze:
        if e.beat and n%8==0 and (act in (1,3) or n%32==0):
            v["side"] *= -1
        v["roll"] += direction*v["side"]*(b*(.08+.26*go+.18*low)+move)*f.knob["current"]
    at = v["roll"]+.12*np.sin(2*t)
    # A swinging waterline. The bass bends it, the kick sends out a
    # separate advancing breaker and higher percussion catches the foam.
    across = (x if act<2 else y) * (-1 if n//16%2 else 1)
    along = y if act<2 else x
    swell = .26*np.sin(3.2*across-1.25*t+1.5*z)
    depth = along+.43*across+.35*z+swell*(.6+1.5*low)
    if returning and land>.45:
        depth = abs(depth)*1.7-.93
    wave = depth+.46*np.sin(t*.74)
    r = wave*1.35+.24*t
    line = ribbon(r-np.rint(r), .046+.035*low)*(z>-.14)*(along<.38)
    wake = ribbon(wave, .115+.14*low+.085*crest)
    weight = v["near"]*(.39+.56*go+.18*crest)
    paint(rgb, line*(.49+.23*go)*(1-wake)*weight, c["sea"])
    surf = c["sea"]*(1-land)+c["coral"]*land
    paint(rgb, wake*weight, surf)
    foam = ribbon(wave-.12-.19*low, .047+.023*e.air)
    paint(rgb, foam*weight*(v["grain"]<.22+e.air), c["glint"])
    k = v["kick"]
    if k<1.15:
        lip = depth+1.63-3.35*k
        paint(rgb, ribbon(lip,.17)*v["near"]*go*min(1.,(1.15-k)*3), c["coral" if land>.4 else "sea"])
    # The net unwinds down the posts as the float escapes.
    rope = max(0.,1-s.since/3) if s.since<4 else (1-land)*.75
    net = abs(y+.19*np.sign(x)*z+.61*min(3.,s.since) * (s.since<4))
    weave = np.abs(net*2.6-np.rint(net*2.6))
    paint(rgb, (weave<.075)*f.cube.posts*(z>0)*weight*rope, c["rope"])
    i = v["front"]
    if v["snap"]<1.1:
        d = abs((v["u"]-v["origin"]+4)%8-4)
        ring = ribbon(d-3*v["snap"],.18)*(1-v["snap"]/1.1)
        rgb[i] += (ring*(.33+.67*go))[:,None]*c["rope"]
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1-.24*h.shine)
    # Glass has two hard rims, a dark cavity and an inverted image of the
    # water. The knot winds round its circumference until it comes ashore.
    q = (v["u"]-at+4)%8-4
    rad = (.62+.16*h.level+.23*v["flare"]+.16*land)*f.knob["diameter"]
    d = np.hypot(q, 1-z[i])/rad
    shell = ribbon(d-.83,.15)
    spec = ribbon(q/rad+.74,.081)+.45*ribbon(d-.46,.047)
    lens = np.sin(8*q+2*t+3*z[i])>.05
    bright = (.68+.42*max(v["flare"],h.level)+.15*crest)*s.hero_light
    rgb[i] *= (1-1.*(d<1.19))[:,None]
    rgb[i] += (shell+.51*lens*(d<.63))[:,None]*c["glass"]*bright
    rgb[i] += (spec*(d<1.))[:,None]*c["glint"]*bright
    twist = q*2.4+.35*at+v["strand"][i]*.31
    rgb[i] += ((abs(twist-np.rint(twist))<.10)*(d<.87))[:,None]*c["rope"]*rope*s.hero_light
    rgb *= min(1.,.22+3*f.energy)
