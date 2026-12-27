"""Satisfy a vampire's thirst. A heartbeat travels from the middle of the
floor up two wrists. Two little pearl punctures follow the voice on one wrist.
The build pinches the veins shut. On the drop the beat is sucked backwards,
leaving a long red wake feeding a pair of reservoirs above the bites. The
second bite steals from both wrists and sends the blood over the roof."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Satisfy", "artist": "NERO", "bpm": 124.0, "seconds": 284}
SWATCHES = {"artery": "#ff0721", "vein": "#970019", "rose": "#ff276a", "pearl": "#ffdad6"}
KNOBS = {"thirst": Knob(1., .45, 1.7), "spacing": Knob(1., .6, 1.65)}
PADS = {"bite": Pad("fire", "pearl"), "reverse flow": Pad("toggle", "artery")}


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T / 1.3
    # Distance along each half of the front square, from bottom centre to top centre.
    side = np.sign(x)
    onpost = cube.posts | cube.corners
    wrist = np.where(onpost, 2+y, np.where(y<0, abs(x), 4-abs(x)))
    front = np.flatnonzero(z>.78)
    rails = np.flatnonzero(cube.rails & (abs(z)<.78))
    back = np.flatnonzero((z<-.78) & onpost)
    return dict(score=Score(), hero=Hero("voice", 305, 810), x=x, y=y, z=z,
                front=front, u=wrist[front], sign=side[front], outer=(abs(x[front])>.94),
                rails=rails, back=back, diag=cube.diagonals, t=0., beat=9., cut=9.,
                wound=9., extra=0., aim=.15, spot=.15, hand=1, start=0, low=0., count=0, flow=0.)


def ink(rgb, leds, col, light):
    j = np.flatnonzero(light>.01)
    rgb[leds[j]] += light[j,None]*col


def band(d, w):
    return np.clip((w-abs(d))*35+.5, 0, 1)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",305,810), t=0., beat=9., cut=9., wound=9., extra=0., aim=.15,
                 spot=.15, hand=1, start=0, low=0., count=0, flow=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, hand=-v["hand"], flow=0.)
    n = e.beats-v["start"]
    feast = min(1., max(0., (12-s.since)/3))
    go = max(s.drive, feast)
    feeding = s.drops and (s.storm>.56 or feast)
    v["extra"] = 2. if f.pad["bite"].pressed else max(0.,v["extra"]-dt)
    both = (feeding and s.drops%2 == 0) or v["extra"]>0
    build = min(1., max(0., 1-s.togo/8))
    v["t"] += dt
    v["beat"] = 0. if e.kick or s.drop else v["beat"]+dt
    v["cut"] = 0. if e.snap else v["cut"]+dt
    v["wound"] += dt
    if h.note or (h.on and abs(h.pitch-.5-v["aim"]/1.28)>.20 and v["wound"]>.35) or f.pad["bite"].pressed:
        v["wound"], v["aim"] = 0., (h.pitch-.5)*1.28
        v["count"] += 1
        if v["count"]%4 == 0 or f.pad["bite"].pressed:
            v["hand"] *= -1
    v["spot"] += (v["aim"]-v["spot"])*(1-np.exp(-dt/.105))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.115))
    low, pulse, cut = v["low"], v["beat"], v["cut"]
    t, spot = v["t"], v["spot"]+.065*np.sin(v["t"]*.83)
    reverse = bool(feeding) ^ f.pad["reverse flow"].active ^ bool(s.scene%2 and n//16%2)
    v["flow"] += dt*(.22+go*(.9+low))*f.knob["thirst"]*(-1 if reverse else 1)
    i, u, side = v["front"], v["u"], v["sign"]
    held = max(h.level, np.exp(-v["wound"]/.44))
    one = side == v["hand"]
    other = np.where(one | both, 1., .36+.36*go)
    # A column of venous blood on the far side of each puncture.
    d = u-2-np.where(one, spot, -spot)
    length = (.57+1.08*low+.54*go)*f.knob["thirst"]*(1-.66*build)
    gap = d * (-1 if reverse else 1)
    vein = (gap<.04) & (gap>-length)
    ink(rgb,i,c["vein"],vein*other*(.73+.33*low)*v["outer"]*(one | both))
    # Long red cells stretching into a thread as the bass comes out.
    q = u-v["flow"]+.42*(~one)*(n//8%2)
    if n//16%2:
        q = abs(d)-v["flow"]*.82
    cells = band(q-1.34*np.rint(q/1.34), .105+.12*low)
    ink(rgb,i,c["artery"],cells*(one | (go>.38))*(.29+.49*go+.2*feast)*other*(.6+.4*v["outer"]))
    # Lub-dub. The second pressure wave is narrower, with a black
    # interval between. During the theft the two fronts hit the floor.
    p = 4-u if reverse else u
    if both:
        p = np.where(one,p,4-p)
    wave = p-4.85*pulse
    rush = band(wave,.29+.14*feast)+.71*band(wave+.82,.135)
    ink(rgb,i,c["rose"],rush*(.35+.6*go)*other)
    # The snare tears the skin outwards from the bite, around both bends.
    rip = band(abs(d)-cut*2.4, .18+.10*go)*max(0.,1-cut*.94)
    ink(rgb,i,c["rose"],rip*other*(.46+.53*go))
    # Four vessels projecting into depth, with a meniscus that follows
    # the sub. At the drop the two top ones flood all the way to the back.
    j = v["rails"]
    depth = .78-v["z"][j]
    top = v["y"][j]>0
    fill = .07+.52*low+.28*e.thump+feast*.56
    if both:
        depth = np.where(top, 1.56-depth, depth)
    depth += .15*np.sin(5*depth-3*t)*go
    open_side = (np.sign(v["x"][j])==v["hand"]) ^ top
    sac = (depth<fill)*(open_side | ((feast>0) & top))*np.where(top,.52+.37*go,.24+.49*go)
    ink(rgb,j,c["artery"],sac*(.3+.7*go))
    ink(rgb,j,c["rose"],band(depth-fill,.074)*open_side*(.28+.56*go))
    if go>.3:
        j = v["back"]
        y = v["y"][j]
        drain = band(y-(.8-1.7*min(1.,cut*1.45)),.25)*max(0.,1-cut)
        ink(rgb,j,c["rose"],go*drain*.69)
        ink(rgb,j,c["vein"],go*band(y*np.sign(v["x"][j])-.68+.85*low,.17+.16*feast))
        hat = max(0.,1-abs(f.audio.beat-.5)*6)*min(1.,3*e.air)
        ink(rgb,i,c["pearl"],hat*v["diag"][i]*.58)
    rgb *= s.light*(1-.78*build)*(1-.16*held)
    # Dark sockets must survive even when the heartbeat passes under them.
    sep = .17*f.knob["spacing"]
    dist = abs(abs(d)-sep)
    mark = one | both
    hole = (dist<.15) & mark
    rgb[i[hole]] *= .07
    ink(rgb,i,c["rose"],band(dist,.112)*mark*s.hero_light*.78)
    ink(rgb,i,c["pearl"],band(dist,.049+.031*held)*mark*(.55+.66*held)*s.hero_light)
    rgb *= min(1.,.28+3.1*f.energy)
