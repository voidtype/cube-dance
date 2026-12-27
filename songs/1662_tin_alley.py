"""One battered tomato tin, kicking about in a lime-lit alley. Each kick
sends it tumbling between the kerbs and puts a new dent in the label.
The sub rattles corrugated shutters and a snare knocks paint off the wall.
The drop volleys the tin up one wall, over the lintel and down the other.
Second volley, the lid tears off and skims back the other way."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Kick This", "artist": "Bemah", "bpm": 175.0, "seconds": 126}
SWATCHES = {"tomato": "#ff2604", "tin": "#aacdec", "pickle": "#8ec707",
            "alley": "#138833", "rust": "#bd2005"}
KNOBS = {"spin": Knob(1, .35, 2), "dent": Knob(1, 0, 1.8)}
PADS = {"volley": Pad("fire","tomato"), "lid": Pad("fire","tin")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Unfold the alley with the origin in the middle of the kerb.
    m = np.maximum(abs(x),abs(y))
    X, Y = x/m, y/m
    arc = np.where(Y < -abs(X), X, np.where(Y>abs(X), 4-X, (2+Y)*np.sign(X)))
    lip = np.flatnonzero(z>.76)
    wall = np.flatnonzero(cube.posts)
    paving = np.flatnonzero(cube.rails & (y<0) & (abs(z)<.76))
    lintel = np.flatnonzero(cube.rails & (y>0) & (z>-.76))
    ends = np.flatnonzero(cube.corners & (z>0))
    lane = (m>.90).astype(np.float32)*2-1
    fleck = cube.rng.random(cube.n).astype(np.float32)
    return dict(score=Score(), growl=Hero("bass", 55, 238),
                loop=(lip,arc[lip],lane[lip],fleck[lip]),
                wall=(wall, y[wall],np.sign(x[wall]),z[wall]>0,lane[wall]),
                gutter=(paving,z[paving],np.sign(x[paving]),fleck[paving]),
                roof=(lintel,np.where(z[lintel]>.76,x[lintel],z[lintel]),fleck[lintel]),
                ends=(ends, np.sign(x[ends]), y[ends]>0, cube.diagonals[ends]),
                time=0., flying=99., lid=99., boot=9., slap=9., dents=0,
                way=1, hand=1, pos=0., origin=0., goal=0., spin=0., low=0.,
                clang=9., start=0, twice=False, pitch=.5, bounce=0., launch=0.)


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(time=0., flying=99., lid=99., boot=9., slap=9., dents=0,
                 way=1, hand=1, pos=0., origin=0., goal=0., spin=0., low=0.,
                 clang=9., start=0, twice=False, pitch=.5, bounce=0., launch=0.,
                 growl=Hero("bass",55,238))
    h = a["growl"]
    s = a["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    for key in ("time","flying","lid","boot","slap","clang"):
        a[key] += dt
    if s.drop:
        a["start"] = e.beats
        a["twice"] = s.drops>=2
        if f.track and f.track.elapsed is not None:
            a["twice"] |= any(p.kind=="chorus" and p.time<f.track.elapsed-16*s.span for p in f.track.phrases)
    n, second = e.beats-a["start"], a["twice"]
    t = a["time"]
    if e.snap:
        a["slap"],a["hand"] = 0.,-a["hand"]
    if h.note:
        a["clang"],a["pitch"] = 0.,h.pitch
    if e.kick or s.drop:
        a["dents"] = (a["dents"]+1)%9
        a["boot"] = 0.
        if a["flying"]>=4:
            a["origin"] = a["pos"]
            a["goal"] = (-1 if a["pos"]>0 else 1)*(.42+.35*h.pitch)
    # Another kick can catch the tin after it lands, but never mid-flight.
    encore = e.kick and s.storm>.64 and s.drops and n%8 in (0,1) and a["flying"]>6
    if s.drop or f.pad["volley"].pressed or encore:
        a.update(flying=0., launch=a["pos"]%8 if a["pos"]<1 else 0.,
                 way=(-1 if second else 1)*(-1 if n//8%2 else 1))
        if a["launch"]>4:
            a["launch"] -= 8
    if (s.drop and second) or f.pad["lid"].pressed:
        a["lid"] = 0.
    a["low"] += (max(e.rumble,h.level)-a["low"])*(1-np.exp(-dt/.11))
    k, snap, fly, low = a["boot"],a["slap"],a["flying"],a["low"]
    push = min(1.,max(0.,(10-s.since)/2))
    go = max(s.drive,push)
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else t%1
    hat = max(0.,1-abs(phase-.51)*5)*min(1.,3*e.air)
    old = a["pos"]
    if fly<4:
        # A hard initial rise, a stutter along the roof, then free fall.
        q = min(1.,fly/4)
        at = 8*q+.43*np.sin(2*np.pi*q)
        if second:
            at += .17*np.sin(6*np.pi*q)
        a["pos"] = a["launch"]*(1-q)+a["way"]*at
        a["origin"],a["goal"] = 0.,0.
        a["bounce"] = .16*np.sin(np.pi*fly*2)
    else:
        q = min(1., k/(.95-.31*go))
        a["pos"] = a["goal"]+(a["origin"]-a["goal"])*(1-q)**2
        a["bounce"] = .17*abs(np.sin(q*2*np.pi))*(1-q)
    travel = (a["pos"]-old+4)%8-4
    a["spin"] += travel*6.6*f.knob["spin"]
    roll, pos = a["spin"], a["pos"]
    # Resonant shutters. Bass pushes the two halves apart, the snare
    # slams a lime strip down one wall and up the other.
    j, y, side, near, lane = a["wall"]
    centre = .44*np.sin(t*.86+side*1.6) + side*.23*(low-.5)
    height = y-centre
    if n//8%2:
        height = abs(y)-.41-.23*side*(low-.5)
    rib = height*(1.55+.48*(n//16%2))+.11*lane+.22*e.thump
    shutter = (abs(rib-np.rint(rib))<.115+.08*low) & (near | (side==a["hand"]))
    ink = (shutter*(.23+.73*go)*(.58+.55*low))[:,None]*c["alley"]
    cut = abs(y*side*a["hand"]-.76+min(1.,snap*1.5)*1.56)
    ink += ((cut<.29)*(near | (push>.5))*max(0.,1-snap)*go*.74)[:,None]*c["pickle"]
    # The tin scrapes paint off at intervals as it flies.
    if fly<4:
        scrape = abs(y+1.-(fly*1.8)%2)<.34
        ink += (scrape*near*.79)[:,None]*c["tomato"]
    rgb[j] = ink
    j,z,side,grit = a["gutter"]
    skid = abs(z-.74+1.87*min(k,.83))
    track = (skid<.32+.16*low) & ((side==np.sign(a["goal"])) | (go>.56))
    rgb[j] = (track*max(0.,1.12-k)*(.39+.55*go))[:,None]*c["tomato"]
    rgb[j] += ((grit<.24)*(abs(z)<.21+.4*low)*go)[:,None]*c["alley"]
    j,u,grit = a["roof"]
    flake = abs(u*a["hand"]+.65-1.8*min(.77,snap))<.38
    teeth = (np.sin(15*u+3*phase)>0) & (grit>.21)
    rgb[j] = (flake*max(0.,1.1-snap)*go*.69)[:,None]*c["pickle"]
    rgb[j] += (teeth*(.16*go+.34*hat+.21*push))[:,None]*c["tin"]
    j, side, top, cross = a["ends"]
    hit = ((side==np.sign(a["goal"])) & ~top) | (top & (side==a["hand"]))
    rgb[j] = (cross*hit*go*(.35+.48*max(e.thump,e.crack)))[:,None]*c["rust"]
    rgb[j] += ((~cross)*push*.73)[:,None]*c["pickle"]
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))

    # Two bright rolled seams, a diagonal dent across the painted label,
    # and a glint which travels from end to end as the can turns.
    i, u, rod, grit = a["loop"]
    d = (u-pos+4)%8-4
    angle = np.sin(roll)
    bent = f.knob["dent"]*a["dents"]/8.
    skew = d + rod*(.10*angle+a["bounce"])
    length = .50+.12*np.cos(roll)-.075*bent
    seam = abs(abs(skew)-length)<.082
    crease = abs(skew+.20*rod-.23*np.sin(roll*2))<.12*bent
    label = (abs(skew)<length-.065) & ~crease
    light = max(h.level,np.exp(-a["clang"]/.45))
    glint = (abs(skew-.32*angle)<.046+.062*light) & (rod*angle>=0)
    trail = (-d*np.sign(travel)) if abs(travel)>.003 else abs(d)
    streak = (trail>.5) & (trail<1.97) & (grit<.58)
    sparks = max(0.,1-k*1.5) if fly>=4 else 1.
    rgb[i] += (streak*sparks*(.45+.37*go)*s.light)[:,None]*c["rust"]
    ink = (label*(.96+.26*light))[:,None]*c["tomato"]
    ink += ((seam | (glint & label))*(.77+.21*light))[:,None]*c["tin"]
    shape = abs(skew)<length+.16
    rgb[i] = rgb[i]*(~shape)[:,None]+ink*s.hero_light
    if a["lid"]<8:
        lid = a["lid"]
        distance = abs((u+a["way"]*lid*(2.4-.13*lid)+4)%8-4)
        # A dark gap around the spinning double rim keeps it clear of the shutters.
        radius = .16+.09*np.cos(8*lid)
        disk = (distance<radius+.21) & ~shape
        rim = (abs(distance-radius)<.072) & disk
        edge = min(1.,8-lid)*s.hero_light
        rgb[i] = rgb[i]*(1-.96*disk*edge)[:,None]+(rim*edge)[:,None]*c["tin"]
    rgb *= min(1.,.17+3.5*f.energy)
