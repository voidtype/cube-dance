"""Orange Dreams. Two rippled walls of sandstone slide past one another.
The pluck cuts a new window of sky above the crowd. Bass buckles the
strata and the clap shears one wall. At noon a sun knife travels from
the slot to the bed of the canyon. It bends the layers round its footprint.
The next shafts fall down the other wall and finally down both together."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Orange Dreams", "artist":"Ardalan", "bpm":124.0, "seconds":375}
SWATCHES = {"plum":"#a01678", "sand":"#ff9742", "peel":"#ff4b00",
            "sun":"#ffefac", "sky":"#54e6ff"}
KNOBS = {"layers":Knob(1.,.62,1.65), "bend":Knob(1.,0.,1.8)}
PADS = {"noon":Pad("fire","sun"), "mirror":Pad("toggle","sky")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    side = np.sign(x)
    near = z>.77
    # Follow a layer across the ceiling, round the lip and down to the
    # river bed. Give the inner truss rods a separate contour.
    across = (np.abs(x)<.79)&cube.rails
    u = np.where(across,np.sign(y)*(2.-abs(x)),y)
    w = np.where(across,abs(y),abs(x))
    u = (u+.32*(w-.94)+.11*(z-.9)).astype(np.float32)
    weight = np.where(near,1.,np.where(z<-.77,.055,.31)).astype(np.float32)
    # Distance from the skylight to the matching point on the floor.
    travel = np.where(across,np.where(y>0,abs(x),4-abs(x)),2-y)
    i = np.flatnonzero(across&near)
    j = np.flatnonzero((~across)&(z>-.74))
    return dict(score=Score(),hero=Hero("lead",285,1060),u=u,w=w,x=x,y=y,z=z,
                side=side,weight=weight, travel=travel,near=near,across=across,
                lace=cube.diagonals,rails=(i,x[i],y[i]>0),wall=(j,u[j],side[j],z[j]),
                clock=0.,move=0.,step=0.,pull=0.,low=0.,pitch=.45,note=9.,
                verse=0,slot=-1,kick=9.,snap=9.,noon=99.,direction=1,cut=-1,
                start=0,window=0.,aim=0.,count=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",285,1060),pull=0.,low=0.,note=9.,kick=9.,snap=9.,
                 noon=99.,step=0.,start=0,count=0,slot=-1,verse=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v["verse"] = s.drops
        if f.track and getattr(f.track, "phrases", None):
            phrases = f.track.phrases
            v["verse"] = max(s.drops, sum(q.kind=="chorus" and (not j or phrases[j-1].kind!="chorus")
                                           for j,q in enumerate(phrases) if q.time<=(f.track.elapsed or 0)+s.span*.45))
    verse = v["verse"]
    if s.drop or f.pad["noon"].pressed:
        v.update(noon=0.,direction=1 if verse%2 else -1,move=0.)
    else:
        v["noon"] += b
    if s.drop:
        v.update(start=e.beats,step=0.,pull=0.,count=0)
    n = e.beats-v["start"]
    act = (s.scene+max(0,verse-1))%4
    reply = n//8%2
    fold = n//16%2
    dual = (verse>=3) ^ f.pad["mirror"].active
    age = v["noon"]
    hot = min(1.,max(0.,(10-age)*.5))
    go = max(hot,s.drive)
    day = max(hot,s.storm if s.drops and s.calm<3 else 0.)
    v["clock"] += b
    p = v["clock"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    if e.snap:
        v.update(snap=0.,cut=-v["cut"])
    else:
        v["snap"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.18 and v["note"]>.28):
        v["count"] += 1
        v.update(note=0.,pitch=h.pitch)
        # The skylight jumps to the pluck. Consecutive notes on one
        # pitch see alternating glimpses through adjacent slots.
        v["aim"] = np.clip((h.pitch-.45)*1.16+.17*(-1)**v["count"],-.61,.61)
    else:
        v["note"] += b
    v["window"] += (v["aim"]-v["window"])*(1-np.exp(-b/.082))
    voice = max(h.level*.80,np.exp(-v["note"]/.35))
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["kick"]%1.
    slot = int(phase*4)
    low = min(1.,max(f.audio.bass,e.rumble))
    if slot!=v["slot"]:
        v["slot"] = slot
        if slot and low>.18:
            v["step"] += (.045+.106*low)*(-1 if reply else 1)*go
    v["low"] += (low-v["low"])*(1-np.exp(-b/.145))
    v["pull"] += (v["step"]-v["pull"])*(1-np.exp(-b/.11))
    v["move"] += b*(.055+.069*go+.095*day)
    low = v["low"]
    k,clap = v["kick"],v["snap"]
    # Kick undercuts the bank at both feet. Clap displaces one entire
    # stratum, but only on its own bank.
    x,y,z,u,side = v["x"],v["y"],v["z"],v["u"],v["side"]
    shear = .31*np.exp(-clap/.39)*(side==v["cut"])
    bend = f.knob["bend"]
    flow = v["move"] + v["pull"]
    crawl = flow*side if not fold else flow+.35*side
    wave = .21*np.sin(3.25*u+.91*p+1.9*z+side)
    if act==1:
        wave += .15*np.sin(6*u-.48*p*side)
    elif act==2:
        wave = .29*np.cos(2.6*z+side*p*.55+u)
    elif act==3:
        wave += .23*np.sin(2.68*x+.66*p+1.65*y)
    # Noon draws a long S in each wall. The beds curl in opposite
    # directions around the spot of light, one beat behind the blade.
    swing = .58*np.sin(.72*p+.5*np.sin(.5*p))
    foot = v["window"]*(1-day)+swing*day
    curl = day*(.29+.36*low)*np.sin(2.85*u+side*2.4*foot-.58*p)
    strata = (u+shear+bend*(wave+curl)+.15*z)*f.knob["layers"]*(.88,1.18,1.44,.72)[act]
    band = strata+crawl
    off = abs(band-np.rint(band))
    shelf = (off<.095+.056*low+.019*day)
    seam = (abs(off-.31)<.053) & ((side==(-1 if reply else 1)) | (day>.63))
    facing = v["weight"]
    weight = facing*(.43+.49*go+.16*hot)
    slit = .098+.12*voice
    i,rail,top = v["rails"]
    # Eroded edges retreat from the central slit on the sustained lead.
    lip = np.where(y>0,v["window"],foot)
    mask = (~v["across"]) | (abs(x-lip)>slit+.086+.14*(1-go))
    sand = shelf*mask*weight
    plum = seam*mask*weight*v["near"]
    rgb[:,0] = sand+plum*.59
    rgb[:,1] = sand*(.26+.24*(side==v["cut"]))
    rgb[:,2] = plum*.57+sand*.025
    # The laced rock faces break light into facets on a clap.
    j,a,bank,depth = v["wall"]
    cut = abs(a-(1.04-2.76*clap))<.25
    ids = j[cut & ((bank==v["cut"])|bool(fold)) & (depth>.58)]
    rgb[ids] = c["sand"]*(.4+.53*go)
    # Dust skirts race outwards under the kick. Deep bass pulls a second
    # bank up behind them. Fine grit jumps on the offbeat hat.
    r = abs(rail-foot*.48)
    kick = abs(r-.08-min(1.,k*2.37)*.72)<.137+.054*low
    floor = (~top)*kick*max(0.,min(1.,(.95-k)*3.))
    rgb[i] += (floor*(.24+.72*go))[:,None]*c["peel"]
    grit = top*(abs(np.sin(rail*16+reply))<.43)*max(0.,1-abs(phase-.53)*5)
    rgb[i] += (grit*min(1.,e.air*2.8))[:,None]*c["sand"]
    # A focussed beam slips down to the floor, then rocks in the slot.
    if day>.1:
        path = v["travel"]
        active = (side==v["direction"]) | dual
        head = min(4.,.37+age*2.15)
        if age>=4:
            head = 3.92-(.5+.45*go)*(1.+np.sin(p*np.pi/2))
            active = (side==v["direction"]*(-1 if reply else 1)) | dual
        edge = abs(path-head)
        blade = (edge<.31+.10*hot)&active
        ray = (path<head)&(path>head-1.06)&active&(v["w"]>.91)
        shine = (blade+ray*.52)*facing*day
        # The advancing blade casts a dark border across the rock.
        rgb[(edge<.57)&active&v["near"]] *= .072
        rgb[:,0] += shine
        rgb[:,1] += shine*.80
        rgb[:,2] += shine*.36
        pool = abs(rail-foot)<.12+.17*low
        rgb[i] += ((~top)*pool*day*min(1.,age/1.48))[:,None]*c["sun"]
        # Reflected light on the far bank picks out the same layers
        # with a quarter wave delay.
        echo = (z<-.76)&(abs(off-.26)<.072)
        rgb[echo] += c["plum"]*(.30+.55*hot)*day
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1-.17*voice)
    # Leave clean black on both sides of the only blue in the canyon.
    gap = abs(rail-v["window"])
    sky = top&(gap<slit)
    rgb[i[top&(gap<slit+.075)]] = 0.
    rgb[i[sky]] = c["sky"]*(.52+.43*voice)*s.hero_light
    rgb *= min(1.,.14+3.3*f.energy)
