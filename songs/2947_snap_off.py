"""Break It. A pair of blue utility knives pointing opposite ways, one on
each lip of the stage. The lead pushes the thumb catch up a tooth, bass
extends the blade and the snare flicks off a single scored brass point.
A kick drives the grips together. The drop shears off the entire blade
into falling slivers. Next time both knives stand up and shoot sideways.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Break It - Original Mix", "artist": "Audio", "bpm": 173.98, "seconds": 308}
SWATCHES = {"grip": "#133afd", "catch": "#67d9ff", "steel": "#ff7503", "edge": "#ffe79e"}
KNOBS = {"teeth": Knob(6., 3., 10.), "throw": Knob(1., .4, 1.7)}
PADS = {"snap": Pad("fire","edge"), "upright": Pad("toggle","grip")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).astype(np.float32).T
    # Each rotation has one pair of knives, a pair of chutes and four depth rails.
    layouts = []
    for a,b in ((x,y),(y,-x)):
        knife = (np.abs(b)>.69) & (z>.68) & (np.abs(b)>=np.abs(a)-.06)
        chute = (np.abs(a)>.69) & (z>.68) & ~knife
        i,j,k = (np.flatnonzero(m) for m in (knife,chute,(np.abs(z)<=.68)))
        layouts.append(((i,a[i]*np.sign(b[i]),b[i],(np.abs(b[i])-z[i])*.26),
                        (j,b[j],np.sign(a[j]),(np.abs(a[j])-z[j])*.58),
                        (k,z[k],np.sign(a[k]*b[k]),np.sign(b[k]))))
    return dict(score=Score(), lead=Hero("lead",360,1020), layouts=layouts,
                rack=0, notch=0., hit=9., kick=9., flick=9., shatter=99.,
                start=0, side=1, second=False, low=0., time=0., scraps=[])


def paint(rgb,i,col,w):
    idx = np.flatnonzero(w>.012)
    if idx.size:
        rgb[i[idx]] += col*w[idx,None]


def render(f,rgb):
    v, c = f.state,f.colour
    if f.discontinuity:
        v.update(lead=Hero("lead",360,1020),scraps=[],shatter=99.,rack=0,notch=0.,
                 hit=9.,kick=9.,flick=9.,second=False,start=0,low=0.)
    h = v["lead"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["time"] += b
    for key in ("kick","hit","shatter","flick"):
        v[key] += b
    if s.drop:
        v.update(start=e.beats,second=s.drops%2==0,rack=6,notch=1.,hit=0.,scraps=[])
        if f.track and f.track.phrase:
            ph=f.track.phrases
            v["second"] = sum(p.kind=="chorus" and (i==0 or ph[i-1].kind!="chorus")
                              for i,p in enumerate(ph) if p.time<=(f.track.elapsed or 0))%2==0
    n = e.beats-v["start"]
    act = s.scene%4
    reverse = -1 if (n//16)%2 else 1
    upright = (v["second"] != (s.drops>0 and act==2)) != f.pad["upright"].active
    tool, chute, feed = v["layouts"][int(upright)]
    if h.note or (h.on and v["hit"]>.34 and abs(h.pitch-v.get("pitch",.5))>.19):
        v.update(hit=0.,rack=(v["rack"]+1)%7,pitch=h.pitch)
    if e.kick or s.drop:
        v["kick"]=0.
    if e.snap:
        v["side"] *= -1
        v["flick"]=0.
    smash = s.drop or f.pad["snap"].pressed
    if smash:
        v["shatter"]=0.
    if smash or e.snap:
        # Each fragment keeps its own direction through a change of grip.
        for side in ((1,-1) if smash else (v["side"],)):
            for part in range(5 if smash else 1):
                v["scraps"].append([-.23*part,side*reverse,.86+.11*part,part%2])
        v["scraps"]=v["scraps"][-14:]
    age = v["shatter"]
    burst = np.clip((10-age)*.5,0,1)
    go = max(s.drive,burst)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    low = v["low"]
    close = np.clip(1-s.togo/16,0,1)
    target = max(close,v["rack"]/6)
    v["notch"] += (target-v["notch"])*(1-np.exp(-b/.066))
    notch = v["notch"]
    punch = np.exp(-v["kick"]/.37)
    flare = max(np.exp(-v["hit"]/.44),h.level*.65)
    teeth = f.knob["teeth"]
    # The handle recoils, leaving just the blue socket for a beat after the break.
    i, u, row, bevel = tool
    d = u*reverse
    if act==1 and go>.5:
        d = d*np.sign(row)
    alternate = (row>0)==bool(n//8%2)
    live = np.where(alternate,1.,.26+.74*go)
    socket = -.47+.29*punch+.13*low-.15*alternate
    rel = d-socket
    grip = (rel<0)&(rel>-.72)
    groove = np.cos(39*rel)>-.25
    paint(rgb,i,c["grip"],grip*(.38+.62*groove)*live*(.78+.39*punch))
    throat = (rel>=0)&(rel<.086)
    paint(rgb,i,c["catch"],throat*live*(.47+.45*punch))
    # The knife is ground on a slant across the different strips of the beam.
    length = .42+.44*notch+.49*low+.28*close
    length = length*(.22+.78*np.clip((age-.52)/1.8,0,1)) if age<2.32 else length
    cut = length-rel+bevel
    seam = cut*teeth
    score = seam-np.floor(seam)
    blade = (rel>.125)&(cut>0)&(score<.64)
    shine = (.51+.37*go+.24*burst)*live
    paint(rgb,i,c["steel"],blade*shine)
    paint(rgb,i,c["edge"],blade*((score<.14)|(cut<.105))*shine*(.68+.34*flare))
    # The back of the case slides along the returns. Kicks ram it home,
    # and bass draws out the exposed brass spring on the other two rails.
    k,z,sign,bank = feed
    travel = .69-.87*punch
    rib = np.cos(z*26-4*low)>.02
    reach = np.abs(z-travel)
    paint(rgb,k,c["grip"],(reach<.34+.26*go)*(sign*reverse<0)*(.38+.62*rib)*(.33+.63*go))
    spring = (sign*reverse>0)&(z>.62-1.28*low)&rib
    paint(rgb,k,c["steel"],spring*(.24+.57*go))
    # Snare ejector sweeps through two opposite chutes. More blades load behind it.
    j, height, side, angle = chute
    q = height*side*reverse
    track = np.sin(14*q+3*low+.48*v["time"])>.18
    paint(rgb,j,c["grip"],track*(.21+.51*go)*(np.abs(q)<.26+.49*low))
    if v["flick"]<.91:
        gap = q-.78+1.95*v["flick"]
        paint(rgb,j,c["catch"],(np.abs(gap)<.24)*(.3+.58*go)*(1-.45*v["flick"]))
    for bit in v["scraps"]:
        bit[0] += b*f.knob["throw"]
        t, end, pace, flip = bit
        if 0<=t<2.4:
            pos = .93-pace*(.52*t+.56*t*t)
            gap = height*end-pos+angle*np.cos(6*t)
            sliver = (side==end)&(np.abs(gap)<.16+.06*burst)
            paint(rgb,j,c["edge"] if flip else c["steel"],sliver*(.42+.58*go))
    v["scraps"] = [r for r in v["scraps"] if r[0]<2.4]
    if burst:
        # The entire stack of spent points rattles inside the case for eight beats.
        ricochet = np.cos(12*z+bank*age*4)>.13
        paint(rgb,k,c["steel"],ricochet*burst*.83)
        paint(rgb,j,c["edge"],(np.cos(12*q-4*age)>.58)*burst*.85)
    rgb *= s.light*(1-.8*close**2)*(.87+.13*burst)
    # A separate pale thumb tab clicks into the recess on every new note.
    slide = np.abs(rel+.49-.39*notch)
    tab = slide<.107+.062*flare
    rgb[i[slide<.151+.062*flare]] *= .10
    paint(rgb,i,c["catch"],tab*live*(.77+.65*flare)*s.hero_light)
    paint(rgb,i,c["edge"],(slide<.047)*flare*s.hero_light)
    rgb *= min(1.,.24+3*f.energy)
