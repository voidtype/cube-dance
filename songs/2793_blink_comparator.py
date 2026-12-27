"""Planet 9 through a blink comparator. Same stars in two plates, except one
blue point shifts. The bass growl moves the finder to a new patch of sky.
At the drop its tiny dot eclipses the front, an ice rim squeezing the stars
out ahead of it. On the return the second exposure peels away as a twin crescent."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Planet 9", "artist": "KONTAKT", "bpm": 175.0, "seconds": 273}
SWATCHES = {"sky": "#2812ad", "blue": "#004dff", "ice": "#55c7ff", "star": "#cad4ec"}
KNOBS = {"mass": Knob(1., .68, 1.32), "parallax": Knob(1., .2, 2.)}
PADS = {"eclipse": Pad("fire", "ice"), "negative": Pad("toggle", "sky")}
TAU = 2*np.pi


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # The same emulsion for both plates. Cluster the stars in close binaries.
    along = np.where(cube.posts,y,np.where(np.abs(x)<np.abs(z),x,z))
    cell = np.clip(((along+1)*18).astype(int),0,36)
    mag = cube.rng.random((12,37)).astype(np.float32)[g.edge,cell]
    stars = np.maximum(.76*(g.grain>.968), (mag>.935)*mag*(.4+.6*(g.grain>.43)))
    front = z>.75
    pos = np.flatnonzero(front)
    return dict(hero=Hero("bass",55,248), score=Score(), x=x, y=y, z=z,
                radius=x*x+y*y+z*z, stars=stars.astype(np.float32),
                weight=np.where(front,1.,.36).astype(np.float32),
                field=pos, angle=np.arctan2(y[pos],x[pos]).astype(np.float32),
                corner=g.corner, cross=cube.diagonals, side=np.abs(z)<.78,
                k=8., shutter=8., exposure=0, start=0, pitch=.4, dot=0., age=9.,
                drops=0, frame=0., orbit=0., low=0., fly=99., kickside=1, flashside=1)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(k=8., shutter=8., age=9., fly=99., orbit=0., exposure=0, start=0,
                 drops=0, frame=0., dot=0., low=0., hero=Hero("bass",55,248))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    # Keep photographing through a false start if the deck still shows a verse.
    song = f.track
    landed = s.drop and (not song or not song.phrase or song.phrase.kind=="chorus" or s.togo<.3)
    if landed:
        v["drops"] += 1
    if landed or f.pad["eclipse"].pressed:
        v.update(fly=0., orbit=v["dot"], start=e.beats)
    else:
        v["fly"] += dt
    n = e.beats-v["start"]
    swap, tilt = n//8%2, n//16%2
    act = (s.scene + max(0,v["drops"]-1))%3
    fly = v["fly"]
    reveal = min(1.,max(0.,(11-fly)/3))
    go = max(s.drive,reveal)
    if e.kick or s.drop:
        v.update(k=0., kickside=-v["kickside"])
    else:
        v["k"] += dt
    if e.snap:
        v.update(shutter=0., flashside=-v["flashside"])
    else:
        v["shutter"] += dt
    v["low"] += (max(e.rumble,h.level)-v["low"])*(1-np.exp(-dt/.16))
    low = v["low"]
    v["age"] += dt
    # Nine fields round the finder. A new growl throws the lens one or
    # two fields according to its brightness. The tiny parallax is separate.
    if h.note and fly>1.6:
        v["pitch"], v["age"] = h.pitch, 0.
        v["exposure"] += (1+int(h.pitch>.44))*(-1 if swap else 1)
    v["dot"] = v["exposure"]*TAU/9
    v["frame"] += dt
    if e.beat:
        v["frame"] = 0.
    plate = (n%2 if s.togo<16 else n//2%2)
    if s.togo<8:
        plate = int(v["frame"]>.5)
    if f.pad["negative"].active:
        plate = 1-plate
    offset = (.105 if plate else -.105)*f.knob["parallax"]
    turn = -1. if tilt else 1.
    v["orbit"] += dt*turn*(.15+.19*low+.12*h.level)
    k, slap = v["k"], v["shutter"]
    x,y,z = v["x"], v["y"], v["z"]
    # A gravitational lens in front of the sky. Kick expands a blue
    # shock ring. The shutter sweeps across it on the sharp drum.
    planet = max(reveal, min(1.,s.storm*1.45) if v["drops"] else 0.)
    a = v["orbit"]+.17*np.sin(v["dot"]-v["orbit"])
    r = .4+.25*low
    if act==1:
        r *= .47
    if fly<3:
        r = 1.04-.7*min(1.,fly/2.4)
    cx,cy = r*np.cos(a), r*np.sin(a)
    cz = .87+.37*np.sin(a*.73) if act!=2 else .62+.78*np.sin(a)
    if fly<6:
        cz = .91+.65*np.sin(fly*np.pi/6)
    d = np.sqrt(np.maximum(0.,v["radius"] - np.float32(2*cx)*x - np.float32(2*cy)*y
                           - np.float32(2*cz)*z + np.float32(cx*cx+cy*cy+cz*cz)))
    size = (.86+.29*low+.17*h.level+.14*e.thump)*f.knob["mass"]
    if fly<2:
        size *= .26+.74*min(1.,fly/.98)
    gap = d-size
    ice = np.clip((.082+.036*reveal-np.abs(gap))*24,0,1)
    limb = np.clip((.17+.09*reveal-np.abs(gap-.085))*15,0,1)
    if planet>.1 and (v["drops"]%2==0 or act==2):
        # The second plate has slipped. Its limb cuts the first on a slant.
        other = gap+.5*(x*np.float32(np.sin(a))-y*np.float32(np.cos(a)))
        ice = np.maximum(ice,.74*np.clip((.083-np.abs(other))*23,0,1))
        limb = np.maximum(limb,.7*np.clip((.135-np.abs(other-.07))*12,0,1))
    mask = np.clip((gap+.03)*12,0,1)
    # White stars bunch at the limb. Outside the eclipse only the plate
    # corners change, so the eye can register the moving point.
    sky = v["stars"]*(.31+.28*go+.13*plate)*(1-planet*(1-mask))
    sky += v["stars"]*limb*mask*planet*.63
    pins = v["corner"] & (v["cross"]==bool(plate)) & (x*y*v["flashside"]>0)
    blue = pins*(.16+.19*go) + planet*limb*.81
    # Kick exposes a growing circle centred on one of the two lower stars.
    ray = np.abs(x-.67*v["kickside"])+.72*(1+y)+.46*(1-z)
    shock = np.clip((.295-np.abs(ray-.25-3.1*k))*10,0,1)*max(0.,1.2-k)
    blue += shock*(.23+.63*go)
    shutter = y+v["flashside"]*(.63 if not tilt else -.93)*x+.32*z
    slit = np.clip((.21-np.abs(shutter+1.68-4.9*slap))*14,0,1)*max(0.,1.1-slap)
    cold = ice*planet*(.82+.26*reveal)+slit*(.32+.51*go)
    hat = min(1.,e.air*3)*max(0.,1-5*abs(f.audio.beat-.5))
    sky += v["side"]*(v["stars"]>.5)*hat*.42
    blue *= 1-planet*(1-mask)*.91
    cold *= 1-planet*(gap<-.1)*.76
    # The bass bends the two exposure edges through the side rails.
    hem = np.abs(z-.41*np.sin(3*a+x*2+y)-.44*low)
    violet = v["side"]*np.clip((.09+.19*low-hem)*16,0,1)*(.32+.52*go)
    light = v["weight"]*(s.light*(.18+.82*min(1.,max(0.,s.togo/8))))
    for ch in range(3):
        rgb[:,ch] = light*(sky*c["star"][ch] + blue*c["blue"][ch] +
                           cold*c["ice"][ch] + violet*c["sky"][ch])

    # Two bracket marks and a cold pin between. The brackets collapse
    # onto the speck, then ride the edge of the planet as it flies by.
    i = v["field"]
    point = (a if fly<1.6 else v["dot"]+offset)
    diff = np.abs(v["angle"]-np.float32((point+np.pi)%TAU-np.pi))
    angle = np.minimum(diff,TAU-diff)
    lock = .16+.28*v["pitch"]+.21*low
    if s.togo<12:
        lock *= .28+.72*max(0.,s.togo/12)
    if fly<1.6:
        lock = .13+.64*fly
    finder = np.clip((.107-np.abs(angle-lock))*30,0,1)
    speck = np.clip((.093+.109*h.level-angle)*22,0,1)
    pop = .64+.36*np.exp(-v["age"]/.41)
    body = rgb[i]*(1-.72*speck[:,None])
    body += s.hero_light*(finder[:,None]*c["blue"]*pop + speck[:,None]*c["ice"]*1.12)
    body += s.hero_light*(angle<.042)[:,None]*c["star"]*pop
    rgb[i] = body
    rgb *= min(1.,.24+3*f.energy)
