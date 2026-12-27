"""Prince Rupert's drop. Gold runs down a curling strand and freezes into
a blue glass bulb. A hammer strikes the bulb on every kick, leaving it
intact. The voice pinches the strand between two glints. At the drop a
crack tears down the strand and the bulb bursts into silver grit which
takes eight bars to settle. The second time both tails break inwards."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Teardrops (Rules Remix)", "artist": "Womack & Womack", "bpm": 125.0, "seconds": 192}
SWATCHES = {"brine": "#0625d5", "glass": "#0789ff", "silver": "#b4eaff",
            "gold": "#ff6803", "hot": "#ffcb54"}
KNOBS = {"brittle": Knob(1, .5, 1.55), "fall": Knob(1, .55, 1.8)}
PADS = {"snip": Pad("fire", "silver"), "pour": Pad("fire", "gold")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    rng = cube.rng
    grit = rng.random(cube.n).astype(np.float32)
    outer = np.maximum(abs(x),abs(y))>.905
    front = np.flatnonzero(z>.76)
    # Tail bends round the crown. Its tip curls onto the other cheek.
    paths = []
    for sign in (-1,1):
        left = x*sign > 0
        path = np.where(cube.posts, np.where(left, y+1, 5-y),
                        np.where(y>0, 3-x*sign, -1+x*sign))
        d = np.sqrt((x-sign)**2+(y+1)**2+(z-1)**2)
        paths.append((path[front], d[front], d))
    floor = np.flatnonzero((y<0) & ~cube.posts & ((z>.76) | (abs(z)<.76)))
    rim = np.where(abs(x)<abs(z),x,z)
    # Fracture follows the crystal planes. Chips have four different
    # terminal speeds and a depth offset, so the debris spreads in 3D.
    drift = np.empty(cube.n, np.float32)
    for run in cube.runs:
        drift[run] = rng.integers(1,5)*.21
    return dict(score=Score(), song=Hero("voice", 345, 610),
                paths=paths, front=(front,outer[front],grit[front]),
                basin=(floor,rim[floor],z[floor]>.76,grit[floor]),
                depth=(z+.98)*.5, y=y, grit=grit, drift=drift,
                facets=5*x+3.5*z+4*y,
                clock=0., age=99., kick=9., slap=9., neck=9., molten=9.,
                finger=2.9, taps=0, first=0, turn=0, start=0, low=0., twice=False)


def add(rgb, c, weight, index=None):
    m = np.flatnonzero(weight>.012)
    if m.size:
        rgb[m if index is None else index[m]] += weight[m,None]*c


def render(f,rgb):
    a, c = f.state, f.colour
    if f.discontinuity:
        a.update(clock=0., age=99., kick=9., slap=9., neck=9., molten=9.,
                 finger=2.9, taps=0, first=0, turn=0, start=0, low=0., twice=False,
                 song=Hero("voice", 345, 610))
    h = a["song"]
    s = a["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    a["clock"] += db
    for key in ("age","kick","slap","neck","molten"):
        a[key] += db
    if s.drop:
        a["start"] = e.beats
        a["twice"] = s.drops>1
        if f.track and f.track.phrases and f.track.elapsed is not None:
            a["twice"] |= any(p.kind=="chorus" and p.time<f.track.elapsed-16*s.span for p in f.track.phrases)
    if s.drop or f.pad["snip"].pressed:
        a.update(age=0., first=a["turn"], molten=9.)
    n = e.beats-a["start"]
    age = a["age"]
    if age>32 and s.togo>9:
        a["turn"] = (n//16+int(a["twice"]))%2
    if e.kick or s.drop:
        a["kick"] = 0.
    if e.snap:
        a["slap"] = 0.
    if h.note or (h.on and abs(h.pitch-(a["finger"]-1.1)/3.35)>.17 and a["neck"]>.29):
        a.update(finger=1.1+3.35*h.pitch, neck=0., taps=a["taps"]+1)
    if f.pad["pour"].pressed or (age>14 and a["molten"]>2.1 and (h.note or e.beat and n%4==0)):
        a["molten"] = 0.
    a["low"] += (e.rumble-a["low"])*(1-np.exp(-db/.16))
    t, k, clap, low = a["clock"], a["kick"], a["slap"], a["low"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else t%1
    hat = max(0.,1-abs(phase-.51)*5)*min(1.,3*e.air)
    blow = max(0.,min(1.,(10-age)*.5))
    go = max(s.drive,blow)
    form = min(1.,max(0., (age-17)/15)) if age>.48 else 1.
    snip = min(1.,max(0.,1-s.togo/8))
    # The blue bath. The bass pushes the rim outwards in two lobes.
    j, u, front, fleck = a["basin"]
    well = abs(u) if not n//8%2 else abs(u+.23*np.sin(2*t))
    water = (well<.24+.47*low) & (front | (fleck<.35+.28*go))
    foam = (abs(well-.25-.47*low)<.085) & (fleck<.66)
    bath = (water*(.39+.48*go))[:,None]*c["brine"]
    bath += (foam*(.39+.42*low))[:,None]*c["glass"]
    # The clap kicks spray out of the bucket in opposite directions.
    splash = (abs(well-.13-min(1.,clap*1.55))<.19)*max(0.,1-clap)
    bath += (splash*(.36+.56*go))[:,None]*c["silver"]
    rgb[j] = bath

    i, outer, speck = a["front"]
    path, r, far = a["paths"][a["turn"]]
    second = a["twice"]
    both = (second and age<32) or (s.storm>.62 and s.scene%2==1)
    if both:
        r = np.minimum(r, a["paths"][1-a["turn"]][1])
        path = np.where(path>3.,6.-path,path)
    # The thin filament changes rods at each bend.
    twist = (np.sin(path*5.2+.65*t)>.0)==outer
    # Only the unbroken part survives the travelling crack.
    intact = (path < 4.9-9.45*age) if age<.55 else (speck < form)
    thread = (path>.41) & (path<4.88-1.44*snip) & twist & intact
    add(rgb,c["glass"],thread*(.28+.33*go)*(.3+.7*form),i)
    radius = (.52+.17*low+.12*h.level)*(.8+.2*go)
    shell = (r<radius) & (r>.16)
    add(rgb,c["glass"],shell*(.49+.24*go)*form,i)
    add(rgb,c["silver"],(abs(r-radius)<.078)*form*.78,i)
    # The hammer leaves successively expanding rings.
    ring = abs(r-.22-min(k,1.)*1.65)
    add(rgb,c["silver"],(ring<.115+.065*go)*max(0.,1.-k)*(.46+.43*go),i)
    add(rgb,c["brine"],(r<.38)*(.30+.58*e.thump)*form,i)
    # A gold drop accelerates into the bath. Hats perforate the fine tail.
    fall = a["molten"]*f.knob["fall"]
    head = 3.48-1.27*fall**2
    d = path-head
    add(rgb,c["gold"],(d>-.20)*(d<.26+.54*twist)*(path>.14)*(.91 if fall<1.8 else 0.),i)
    add(rgb,c["hot"],(abs(d)<.12)*(path>.14)*.92,i)
    add(rgb,c["hot"],thread*(speck>.54)*hat*.75,i)
    rgb *= s.light*(1-.79*snip)

    # Snap at the tip, then an expanding violet-blue fracture, with a
    # silver leading edge. Leave clumps intact until gravity separates them.
    if age<.55:
        crack = 4.9-9.45*age
        add(rgb,c["silver"],(abs(path-crack)<.52)*1.12,i)
    if .30<age<32:
        elapsed = age-.30
        radius3 = a["paths"][a["first"]][2]
        if second:
            radius3 = np.minimum(radius3, a["paths"][1-a["first"]][2])
        gap = 2.3*elapsed-radius3
        if elapsed<2:
            add(rgb,c["glass"], (gap>-.21)*(gap<.51)*.96)
        settle = elapsed/32
        # Broken edges roll over and catch the light in groups.
        plane = a["facets"]+a["drift"]*(elapsed+.05*elapsed**2)
        shard = np.sin(plane+low*1.65)
        high = a["y"]<1.22-2.24*settle
        density = (.25+.12*blow)*f.knob["brittle"]*(.27+.73*a["depth"])
        dust = (gap>0) & high & (a["grit"]<density*(1+.68*shard))
        bright = (.38+.32*blow+.12*hat)*(1-.57*settle)
        add(rgb,c["silver"],dust*bright)
        facets = (shard[i]>.81) & (gap[i]>0) & high[i]
        add(rgb,c["glass"],facets*(.65+.32*e.thump),i)
        add(rgb,c["silver"],facets*outer*.35,i)
        add(rgb,c["brine"],(shard<-.66)*high*(gap>0)*(a["depth"]>.48)*(.36+.31*low))
    # Two pinching fingers close on each sung note. Each call moves the pinch.
    voice = max(h.level, np.exp(-a["neck"]/.45))
    mark = a["finger"]+.32*np.sin(1.08*t)+.17*(-1)**a["taps"]
    mark = mark*(1-snip)+snip*3.36
    if both:
        mark = min(2.68,mark)
    # During the burst only the two fingertips remain over the shards.
    delta = abs(path-mark)
    add(rgb,c["gold"], (delta<(.23 if age<16 else .39))*(.46+.52*voice)*s.hero_light,i)
    add(rgb,c["hot"], (abs(delta-(.32-.21*voice))<.085)*(.58+.49*voice)*s.hero_light,i)
    rgb *= min(1.,.14+3.5*f.energy)
