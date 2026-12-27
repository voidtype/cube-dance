"""SPACE FUNK. Two helmets at a hatch, one corrugated laundry can drifting
between them. Its mustard seams belch with the bass. It tips over the edge
and falls to the aqua rim of Earth. Impact launches burning socks in pairs
and single pink vests. Next time they ricochet off the roof, then a whole
shower falls in two crossing streams. A tiny wish skips across the ground."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "SPACE FUNK", "artist": "LSDREAM/Z-Trip", "bpm": 180.0, "seconds": 194}
SWATCHES = {"tin": "#b0cded", "fumes": "#ffad03", "air": "#00dcdb",
            "sock": "#9dff14", "vest": "#ff0879", "wish": "#fff8bc"}
KNOBS = {"pressure": Knob(1, .35, 1.7), "gravity": Knob(1, .42, 1.8)}
PADS = {"eject": Pad("fire", "vest"), "weightless": Pad("hold", "sock")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    deep = cube.rails & (np.abs(x) > np.abs(z))
    # An unwrapped orbit, in edges from high noon. Round the corner
    # pieces using the sum of distances along the two incoming beams.
    face = np.flatnonzero(~deep & (z>0))
    r = .5*np.abs(x) + .5*(1-y)
    r[cube.posts] = 1-.5*y[cube.posts]
    rail = cube.rails & ~deep
    r[rail & (y<0)] = 2-.5*np.abs(x[rail & (y<0)])
    r[cube.corners] = np.where(y[cube.corners]>0,.5,1.5) + .26*(np.abs(x[cube.corners])-np.abs(y[cube.corners]))*np.sign(y[cube.corners])
    lane = np.zeros(cube.n, np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.random()
    return dict(hero=Hero("bass",48,225), score=Score(), rim=face, orbit=(r*np.sign(x))[face],
                lane=lane[face], side=np.flatnonzero(deep), z=z[deep], up=y[deep]>0, right=x[deep]>0,
                earth=np.flatnonzero(cube.rails & (y<0) & (z>-.55)),
                w=np.where(deep,z,x)[cube.rails & (y<0) & (z>-.55)],
                helmets=np.flatnonzero(cube.corners & (z>0) & (y>0)),
                diag=cube.diagonals, x=x, y=y, bits=[], start=0, act=0, clock=0., kick=9.,
                clap=9., blast=99., push=0., gas=0., count=0, bearing=1, can=0.)


def add(rgb, i, colour, value):
    j = np.flatnonzero(value>.01)
    light = value[j].astype(np.float32)
    k = i[j]
    for channel in range(3):
        rgb[k,channel] += colour[channel]*light


def launch(v, side, green, speed, start):
    v["bits"].append([side, green, speed, start, 0.])
    v["bits"] = v["bits"][-10:]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",48,225), bits=[], clock=0., kick=9., clap=9., blast=99.,
                 start=0, act=0, push=0., gas=0., count=0, can=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    v["clock"] += b
    v["blast"] += b
    if s.drop or f.pad["eject"].pressed:
        v.update(blast=0., start=e.beats, bits=[], act=v["act"]%3+1)
        if s.drop and f.track and f.track.phrase:
            phrases = f.track.phrases
            v["act"] = max(1,sum(q.kind=="chorus" and (not j or phrases[j-1].kind!="chorus")
                               for j,q in enumerate(phrases) if q.time <= (f.track.elapsed or 0)+.3*s.span))
        for side in (-1,1):
            for j in range(3):
                launch(v,side,(j==1) ^ (side>0),.34+j*.08,1.8-.22*j)
    n, a, t = e.beats-v["start"], v["blast"], v["clock"]
    flip, pair, scene = n//8%2, n//16%2, s.scene%3
    hit = min(1.,max(0.,(12-a)/3))
    go = max(s.drive,hit)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["push"] = 1. if h.note or e.kick else v["push"]*np.exp(-b/.58)
    v["gas"] += (max(h.level,e.rumble*.85)-v["gas"])*(1-np.exp(-b/.16))
    pressure = min(1.4, (.62*v["gas"]+.38*v["push"])*f.knob["pressure"])
    k, clap = v["kick"], v["clap"]
    falling = np.clip(1-s.togo/16,0.,1.)
    shower = a < 40 and (go>.26 or hit>0) and not falling
    # The atmosphere curves away along all four floor beams. The kick
    # punches a hole in the middle and pushes two bow shocks out of it.
    i, w = v["earth"], v["w"]
    horizon = np.abs(w) + .09*np.sin(7*w+t*.9)
    rim = (horizon > .42*e.thump) & ((v["y"][i]>-.9) | (horizon<.38))
    add(rgb,i,c["air"],rim*(.28+.27*go+.18*hit))
    wake = np.abs(horizon-min(.85,k*1.14))<.16+.07*hit
    add(rgb,i,c["wish"],wake*max(0.,1.-k)*(.36+.53*go))
    # Hatch doors on the snare. The two astronauts take turns looking out.
    i, z = v["side"], v["z"]
    away = .77-z if not flip else .77+z
    jet = np.abs(away-1.65*clap)<.28
    add(rgb,i,c["vest"] if shower else c["tin"],jet*v["up"]*(.34+.6*go))
    vent = (np.cos(11*z + 3.5*t + 2*v["right"]) > .56-.33*pressure)
    add(rgb,i,c["sock"] if shower else c["fumes"],vent*v["up"]*(z>-.35)*(.18+.63*pressure)*go)
    i = v["helmets"]
    look = (v["x"][i]>0) == bool((n//2+pair)%2)
    glass = np.where(v["diag"][i],.22+.62*e.air,.68+.29*e.crack)
    if not shower:
        add(rgb,i,c["tin"],glass*(.15+.85*look)*(1-.85*falling))
    else:
        add(rgb,i,c["vest"],v["diag"][i]*(.6+.32*hit))
    rgb *= s.light*(1-.8*falling**2)
    i, orbit = v["rim"], v["orbit"]
    if not shower:
        # A short arc on the roof in zero g. Release the can from the
        # near hatch, accelerating as it rounds the lip of the station.
        if e.beat and not falling:
            v["bearing"] = 1-2*flip
        drift = (.2+.11*scene)*np.sin(.38*t) + .11*(h.pitch-.5)
        aim = drift*(1-falling) + v["bearing"]*(.43*falling+1.41*falling**2)
        v["can"] += (aim-v["can"])*(1-np.exp(-b/.32))
        d = np.abs(orbit-v["can"])
        size = .212+.092*pressure
        band = (d<size) & ((d>size-.062) | (d<.024))
        holes = ((d<size) & ~band) | ((d>size+.04) & (d<size+.10+.29*pressure))
        plume = np.cos((d-size)*39 - 3*t + 1.9*v["lane"])>.08
        add(rgb,i,c["fumes"],holes*plume*(.4+.65*pressure)*s.hero_light)
        add(rgb,i,c["tin"],band*(.78+.2*v["push"])*s.hero_light)
        # A second pair of pressure rings runs down the mooring lines.
        gap = np.abs(orbit)-.62
        bend = .19*np.sin(t*(.67+.21*scene) + (orbit>0)*pair*np.pi)
        crest = .33+.28*pressure+bend-.31*v["push"]
        puff = np.abs(gap-crest) < .073+.11*pressure
        slit = np.abs(gap-.79+min(1.,clap)*.78)<.072
        add(rgb,i,c["tin"],slit*(gap>0)*go*(1-falling)*max(0.,1-clap)*s.light)
        add(rgb,i,c["fumes"],puff*(gap>0)*(.24+.65*go)*(1-falling)*s.light)
    elif a > 1.25 and (h.note or e.snap or (e.beat and n%2==0)):
        v["count"] += 1
        side = (1-2*(v["count"]%2))*(1-2*flip)
        launch(v,side,bool(e.snap),.36+.24*h.pitch,.02 if v["act"]!=2 else 1.9)
        if pair or v["act"]==3:
            launch(v,-side,not e.snap,.45+.15*pressure,.32)
    # Each meteor has a separate leading edge, incandescent core and tail.
    # Green socks always have two toes. Gravity reverses at the second burst.
    speed = .1 if f.pad["weightless"].held else f.knob["gravity"]
    a_pink, a_green, tips = (np.zeros_like(orbit) for _ in range(3))
    for bit in v["bits"]:
        side,green,pace,start,age = bit
        bit[4] += b*speed
        travel = pace*age+.034*age**2
        up = start>1
        pos = start-travel if up else start+travel
        if up and (pos<0 or (v["act"]==1 and age>1.7)):
            pos = -pos if v["act"]!=1 else start-pace*1.7-.098+pace*(age-1.7)
            up = False
        lag = (pos-side*orbit)*(-1 if up else 1)
        tail = np.clip(1-lag/(.24+.21*pressure+.12*hit),0,1)*(lag>-.05)
        if green:
            np.maximum(a_green,tail*((lag<.07)|(lag>.128)),out=a_green)
        else:
            np.maximum(a_pink,tail,out=a_pink)
        np.maximum(tips,np.abs(lag)<.029,out=tips)
    v["bits"] = [p for p in v["bits"] if p[4]<6]
    if v["bits"]:
        add(rgb,i,c["vest"],a_pink*(1-.78*a_green)*s.light)
        add(rgb,i,c["sock"],a_green*s.light)
        add(rgb,i,c["wish"],tips*.67*s.hero_light)
    if hit:
        sweep = .86*np.sin(np.pi*a/4)
        if v["act"] == 2:
            centre = .5+abs(sweep)
        elif v["act"] == 3:
            centre = 1.+np.sign(orbit)*sweep
        else:
            centre = 1.48-sweep
        burst = np.abs(np.abs(orbit)-centre) < .19
        add(rgb,i,c["vest"],burst*hit*.82*(orbit<0))
        add(rgb,i,c["sock"],burst*hit*.74*(orbit>=0))
    wish = np.abs(orbit) > 1.54
    add(rgb,i,c["wish"],wish*(np.abs(v["x"][i]-.68*np.sin(t*1.3))<.058)*s.hero_light)
    rgb *= min(1.,.2+3.3*f.energy)
