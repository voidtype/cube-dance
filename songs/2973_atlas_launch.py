"""Atlas VIP. The bronze shoulders under Atlas's banded planet are now
two Atlas rocket tanks, held upright by pressure. Bass bleeds the tanks
and throws comets off the globe. The snare pops out the buckles, the
kick lights the bells. At ignition the planet goes through the roof and
plates of frost peel DOWN the boosters. Later the pair stage separately,
tossing the globe between them, until it hangs over one pilot light."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Atlas VIP", "artist": "Camo & Krooked", "bpm": 174.93, "seconds": 267}
SWATCHES = {"orbit":"#4921ff", "steel":"#0758f4", "ice":"#89ceff",
            "steam":"#ebf8ff", "engine":"#fa471a"}
KNOBS = {"pressure":Knob(1,.48,1.38), "orbit":Knob(1,.35,2.)}
PADS = {"launch":Pad("fire","steam"), "vent":Pad("hold","engine")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    p = np.flatnonzero(cube.posts)
    rim = np.flatnonzero(cube.rails & (y<0))
    high = np.flatnonzero((y>-.28) & (z>-.5))
    # One continuous track from the centre of the nose over either shoulder.
    track = np.flatnonzero((z>.78) & (cube.posts | (y>.8)))
    return dict(score=Score(),hero=Hero("bass",65,260), p=p,x=x,y=y,z=z, high=high,
                rim=rim, axis=np.where(abs(x)<abs(z),x,z), lane=a.lane[p].astype('f'),
                bells=np.flatnonzero(cube.corners & (y<0) & (z>0)), top=np.flatnonzero(cube.rails & (y>0)), track=track,
                arc=np.where(cube.posts[track],2-y[track],abs(x[track])),
                t=0.,turn=0.,start=0,flight=999., leak=0., snap=9., pump=9.,
                comets=[],side=-1, phase=0., low=0., quiet=0., count=0,rest=0.)


def paint(rgb,i,c,a):
    k = np.flatnonzero(a>.01)
    if len(k):
        rgb[i[k]] += c*a[k,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",65,260),t=0.,turn=0.,start=0,flight=999.,leak=0.,
                 snap=9.,pump=9.,comets=[],phase=0.,low=0.,quiet=0.,count=0,rest=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["t"] += dt
    v["flight"] += dt
    v["rest"] += dt
    v["quiet"] = v["quiet"]+dt if s.drive<.43 else 0.
    # The VIP has another heavy return outside the marked chorus.
    if v["quiet"]>14:
        v["rest"] = 0.
    if s.drop or f.pad["launch"].pressed or (v["count"] and e.drop and v["rest"]<7 and v["flight"]>40):
        v.update(flight=0.,start=e.beats, leak=0., count=v["count"]+1,comets=[])
    age,t = v["flight"],v["t"]
    n = e.beats-v["start"]
    mode = (s.scene + v["count"])%4
    lean, split = (1 if n//8%2 else -1), n//16%2
    lift = np.clip((12-age)/3,0,1)
    drive = max(s.drive,lift)
    q = np.clip(s.togo/8,0,1)
    k = v["pump"] = 0. if e.kick else v["pump"]+dt
    slap = v["snap"] = 0. if e.snap else v["snap"]+dt
    v["low"] += (max(h.level,e.rumble)-v["low"])*(1-np.exp(-dt/.15))
    low = v["low"]
    if h.note:
        v["side"] *= -1
        v["leak"] = min(.93,v["leak"]+.17+.24*low)
        v["comets"] = v["comets"][-2:]+[[0.,v["side"],1.15+.57*h.pitch]]
    if e.snap:
        v["leak"] *= .13
    v["leak"] = min(1.,v["leak"]+dt*.092*low)
    vent = f.pad["vent"].held
    sag = max(float(vent), (v["leak"]+.24*low)*(1-lift))
    v["phase"] += (sag-v["phase"])*(1-np.exp(-dt/.21))
    bend = v["phase"]
    v["turn"] += dt*f.knob["orbit"]*(.11+.34*drive+.16*low)
    # A real sphere with a tilting polar axis. The arc skims the front
    # first. At staging it falls on one tank and rebounds across to the other.
    vspin = v["turn"]
    toss = (age%8)/8
    fly = 4*toss*(1-toss)
    roll = .58*np.sin(vspin*.78) if mode in (0,2) else .45*lean*np.cos(np.pi*t/4)
    cx = roll*(.36+.64*drive)*(1-lift)
    cy = .68-.52*bend+.13*np.cos(t*.36)+1.95*fly*lift
    if v["count"] and age>12 and drive>.5:
        cy += (.38 if mode==1 else .18)*(1-np.cos(np.pi*t/4))
    i = v["high"]
    x,y,z = v["x"][i]-cx,v["y"][i]-cy,v["z"][i]-.14
    radius = 1.36+.12*e.thump
    edge = radius-np.sqrt(x*x+y*y+z*z)
    tilt = .48*np.sin(vspin*.71)+.23*lean
    arc = y*np.cos(tilt)+x*np.sin(tilt)+.28*z*np.cos(vspin)
    bands = np.cos(arc*(12 if split else 8)+vspin*1.8)
    planet = (edge>0) & (bands>.23)
    strength = (.61+.39*drive)*(.76+.24*low)
    paint(rgb,i,c["orbit"],planet*strength)
    paint(rgb,i,c["ice"],(abs(edge)<.042)*(.47+.43*drive))
    # The bottom bells ignite inward. Each pair of pressure rings flexes
    # around an imaginary dent. One back post carries a calibrated gauge.
    i = v["rim"]
    u,z = v["axis"][i],v["z"][i]
    jets = abs(abs(u)-(.77-.74*min(1.,k*1.48)))
    fire = (jets<.14+.22*low)*(z>.72)*(.39+.61*max(0.,1-k))*(.65+.35*drive)
    paint(rgb,i,c["engine"],fire*(.52+.48*drive))
    paint(rgb,i,c["ice"],(jets<.082)*(z>0)*max(0.,1.-1.38*k)*drive)
    if lift:
        bells = v["bells"]
        exhaust = abs(u)-.22-.34*fly
        paint(rgb,i,c["engine"],(z>.76)*(exhaust>0)*lift)
        paint(rgb,bells,c["engine"],(~f.cube.diagonals[bells])*lift*(.9+.1*e.thump))
        paint(rgb,bells,c["steam"],f.cube.diagonals[bells]*lift*max(0.,1.-age/2.))
    i = v["p"]
    y,x,z,line = v["y"][i],v["x"][i],v["z"][i],v["lane"]
    front = z>0
    lead = (x*lean>0)
    pressure = min(1.,(.93-.62*bend)*f.knob["pressure"])
    hip = .03-bend*(.3+.42*x*lean)+.19*np.sin(9*slap)*np.exp(-slap*1.7)
    rib = abs(y-hip)
    shell = (rib<.14+.18*pressure) & (rib>.075)
    paint(rgb,i,c["steel"],shell*front*(.67+.3*low))
    paint(rgb,i,c["ice"],(rib<.06+.08*e.crack)*front*(.4+.6*e.crack))
    gauge = (z<0)&(x<0)&(line<.38)&(y<1.55*pressure-.76)
    paint(rgb,i,c["ice"],gauge*(.36+.38*e.thump))
    pump = abs(y+.87-min(1.,k*1.2)*1.8)
    paint(rgb,i,c["engine"],(pump<.19)*(lead | front)*drive*max(0.,1.-k))
    hiss = abs(rib-.95*min(1.,slap*1.3))
    paint(rgb,i,c["steam"],(hiss<.14)*front*max(0.,1.-slap)*(.53+.47*drive))
    # The empty, frosted skin is translucent. The seam crawls upwards as
    # the rocket fills. Whole plates detach from the nose at launch.
    frost = (y<-.78+1.56*pressure+.24*np.sin(t*.45+5*line)) & (line>.74)
    paint(rgb,i,c["ice"],frost*front*(rib>.39)*(.29+.26*e.air)*(1-lift))
    if lift:
        stage = age if v["count"]%2 else age-.91*(~lead)
        fall = (stage+line*.21)%3.6
        d = y-1.01+2.33*(fall/3.6)**2
        paint(rgb,i,c["steel"],(abs(d)<.47)*lift)
        paint(rgb,i,c["steam"],(abs(d)<.20)*front*lift)
        paint(rgb,i,c["ice"],front*(line>.55)*(y<.92)*(abs(d)>.63)*lift*.64)
        j = v["top"]
        u,z = v["axis"][j],v["z"][j]
        relief = abs(u)>.78*fly
        paint(rgb,j,c["steel"],relief*(z>-.1)*lift)
        paint(rgb,j,c["steam"],(abs(abs(u)-.78*fly)<.18)*(z>.7)*lift)
    # The intro holds the engines at idle while the tanks fill.
    if not v["count"]:
        rgb *= .48+.52*min(1.,s.opened/32)
    rgb *= s.light*(.23+.77*q)
    # A fresh bass note strikes the nose, then tips over its own shoulder.
    # After staging the tails fork and a pair reaches the engines together.
    i = v["track"]
    for one in v["comets"]:
        one[0] += dt
        lag = one[0]*one[2]-v["arc"]
        flank = (v["x"][i]*one[1]>0) | (lift>.3)
        tail = np.clip(1.-lag/(.35+.31*drive),0,1)*(lag>=0)*flank
        paint(rgb,i,c["steel"],tail*s.hero_light)
        paint(rgb,i,c["steam"],(tail>.73)*s.hero_light*(.67+.33*drive))
    v["comets"] = [one for one in v["comets"] if one[0]<3.35]
    rgb *= min(1.,.2+3*f.energy)
