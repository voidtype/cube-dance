"""On the edge of a fault. Two matching rock faces slide past one another in
little sub-bass jolts. The high metallic notes expose a hot seam at changing
depths. In the break they lock. The first rupture unzips the ground from one
end, the next comes down from above. Later two faults run into one another."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "On Edge", "artist": "Pig&Dan", "bpm": 125.0, "seconds": 379}
SWATCHES = {"rock":"#960200", "fault":"#ff0b01", "magma":"#ff3510", "core":"#ffc2a0"}
KNOBS = {"slip": Knob(1.,.2,1.8), "pressure": Knob(1.,.56,1.48)}
PADS = {"rupture": Pad("fire","magma"), "invert": Pad("toggle","fault")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T/1.3
    axis = np.full(cube.n,-1)
    for path in cube.paths:
        axis[path] = np.ptp(cube.xyz[path],axis=0).argmax()
    post = np.flatnonzero(cube.posts)
    corner = np.flatnonzero(cube.corners)
    sill = np.flatnonzero((axis==0)&(z>0))
    depth = np.flatnonzero(axis==2)
    # Two strata of different thickness alternating with a dark band of shale.
    return dict(score=Score(), hero=Hero("lead",361,510), post=post, y=y[post],
                side=np.sign(x[post]), near=z[post]>0, face=(abs(x[post])>.9),
                corner=corner, lace=cube.diagonals[corner], front=z[corner]>0,
                bias=np.sign(x[corner]*y[corner]), sill=sill, x=x[sill], top=y[sill]>0,
                depth=depth, tow=.5-z[depth]*.64, right=x[depth]>0, high=y[depth]>0,
                grain=cube.rng.random(len(depth)).astype(np.float32),
                clock=0., slam=9., shear=9., quake=99., tick=9., epicentre=0., pitch=.5,
                plate=0., strain=0., sub=0., last=-1, start=0, drop=0, sign=1, strike=1)


def paint(rgb, leds, colour, amount):
    q = np.flatnonzero(amount>.008)
    rgb[leds[q]] += amount[q,None]*colour


def band(x,r):
    return np.clip((r-np.abs(x))*32+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",361,510), clock=0., slam=9., shear=9., quake=99.,
                 tick=9., epicentre=0., pitch=.5, plate=0., strain=0., sub=0.,
                 last=-1, start=0, drop=0, sign=1, strike=1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,drop=s.drops,plate=0.,strain=0.)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    ceiling = bool(v["drop"] and v["drop"]%2==0) ^ f.pad["invert"].active
    echo, fold = n//8%2, n//16%2
    act = (s.scene+v["drop"])%4
    v["clock"] += dt
    v["quake"] = 0. if s.drop or f.pad["rupture"].pressed else v["quake"]+dt
    v["shear"] = 0. if e.snap else v["shear"]+dt
    v["slam"] = 0. if e.kick or s.drop else v["slam"]+dt
    if e.snap:
        v["sign"] *= -1
    q,slam,shear = v["quake"],v["slam"],v["shear"]
    rupture = max(0.,min(1.,(10-q)*.5))
    build = np.clip(1-s.togo/9,0,1)
    go = max(s.drive,rupture)
    hard = max(rupture,s.storm if v["drop"] else 0.)
    low = min(1.,max(f.audio.bass,e.rumble))
    v["sub"] += (low-v["sub"])*(1-np.exp(-dt/.085))
    sub = v["sub"]
    # A stuck plate only slips when there is real weight in the spaces
    # after the kick. Reverse the stress every eight beats.
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else slam%1
    slot = int(phase*4)
    if slot != v["last"]:
        v["last"] = slot
        if slot and sub>.16:
            v["strain"] += (.03+.084*sub)*(-1 if echo else 1)*go*f.knob["slip"]
    v["plate"] += (v["strain"]-v["plate"])*(1-np.exp(-dt/.09))
    v["tick"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.18 and v["tick"]>.26):
        v.update(tick=0., pitch=h.pitch, epicentre=(round(h.pitch*6)-3)*.19, strike=-v["strike"])
    hit = max(np.exp(-v["tick"]/.43),.71*h.level)
    height = v["epicentre"]+.08*np.sin(.78*v["clock"])
    # First the strata line up. Then one side drops by an entire bed,
    # with two smaller rebounds. The clap cuts them across the grain.
    j,y,side = v["post"],v["y"],v["side"]
    recoil = np.exp(-q*.85)*np.cos(4.6*q)
    jump = .51*(1-recoil)*rupture
    slip = (v["plate"]+.29*e.crack*v["sign"]+jump)*(1-build)
    u = -y if ceiling else y
    if fold:
        u = np.where(side>0,-u,u)
    folded = abs(u+.17*side) if act==3 else u
    rock = folded+side*slip+.063*v["face"]+.24*(~v["near"])
    pitch = (1.19,1.38,1.63,1.06)[act]
    a = rock*pitch+.13*np.sin(v["clock"]*.57+side)
    a -= np.floor(a)
    pressure = f.knob["pressure"]
    bed = band(a-.24,(.075+.053*sub+.043*rupture)*pressure)
    seam = band(a-.72,.032+.028*go)*((side==v["sign"]) | (hard>.7))
    shade = np.where(v["near"],1.,.54*hard*(v["face"] | (rupture>.2)))
    paint(rgb,j,c["rock"],bed*shade*(.6+.51*go))
    paint(rgb,j,c["fault"],seam*shade*(.43+.46*go))
    # The quake opens from one corner, followed by red aftershocks
    # reflected from the opposite corner. A second front comes back down.
    if q<4:
        lag = .34*(side<0) if v["drop"]<3 else 0.
        up = u+1-1.53*(q-lag)
        if v["drop"]>=3:
            up = abs(u)-1+1.22*q
        paint(rgb,j,c["magma"],band(up,.36)*shade)
        paint(rgb,j,c["core"],band(up,.075)*shade*.7)
    if shear<.87:
        cut = y*side*v["sign"]+.68-1.91*shear
        paint(rgb,j,c["magma"],band(cut,.18)*shade*(1-shear)*(.36+.59*go))
    # Kick splits the sill into two lips. The gap runs along the floor,
    # then moves to the roof for the answer. Hats dislodge chips above it.
    j,x = v["sill"],v["x"]
    lip = v["top"]==ceiling
    centre = .39*np.sin(2.9*v["plate"]+.4*v["clock"])
    r = abs(x-centre)
    fault = r-.14-.34*sub
    paint(rgb,j,c["rock"],lip*band(fault,.14+.08*go)*(.86+.36*sub))
    blow = r-1.63*slam
    paint(rgb,j,c["magma"],lip*band(blow,.26)*max(0.,1-slam)*(.63+.53*go))
    paint(rgb,j,c["core"],lip*band(blow,.073)*max(0.,1-slam)*.68)
    if rupture:
        split = x*v["sign"]+ .79-min(1.58,1.93*q)
        paint(rgb,j,c["fault"],lip*(split<.08)*rupture*.73)
    hat = np.clip(1-abs(phase-.5)*6,0,1)*min(1.,4*e.air)
    chips = abs(x*3.6+.5*echo-np.rint(x*3.6+.5*echo))
    paint(rgb,j,c["magma"],~lip*(chips<.21)*(.06+.72*hat))
    paint(rgb,j,c["fault"],~lip*band(x+centre,.09+.21*e.crack)*(.78*e.crack+.12*go))
    # Shear travels through diagonal pairs of footings into the side rails.
    j = v["corner"]
    loaded = v["bias"]==v["sign"]
    paint(rgb,j,c["fault"],loaded*v["front"]*(v["lace"] | (rupture>.1))*(.16+.84*max(hard,e.crack))*(.32+.47*go+.2*e.crack))
    paint(rgb,j,c["magma"],~loaded*v["lace"]*hat*.64)
    j,d = v["depth"],v["tow"]
    active = (v["high"]==ceiling) ^ (v["right"] & bool(fold))
    stress = band(d-(.22+.34*sub),.13+.09*rupture)
    paint(rgb,j,c["fault"],active*stress*(.1+.5*hard))
    paint(rgb,j,c["magma"],(~active)*band(d-1.57*shear,.155)*go*max(0.,1-shear))
    paint(rgb,j,c["magma"],(v["grain"]>.85)*band(d-1.4*slam,.38)*go*.58)
    # Three branching traces share one lip. The two outer ones flare out
    # as the sub deepens, leaving a black notch behind the centre crack.
    if rupture:
        j = v["sill"]
        branch = abs(x-centre-.24*np.sign(f.cube.xyz[j,1])*sub)
        paint(rgb,j,c["core"],lip*band(branch-.36,.096)*rupture*.86)
    rgb *= s.light*(1-.81*build)
    # The metallic call cuts a bright slot into the darker rock.
    j = v["post"]
    line = y-height*side if echo else y-height
    mark = band(line,.102+.08*hit)*v["near"]*(.61+.39*hit)
    bright = np.where(side==v["strike"],1.,.46+.32*rupture)
    paint(rgb,j,c["magma"],mark*bright*(.63+.36*hit)*s.hero_light)
    paint(rgb,j,c["core"],band(line,.044+.07*hit)*v["near"]*bright*(.46+.54*hit)*s.hero_light)
    rgb *= min(1.,.21+3*f.energy)
