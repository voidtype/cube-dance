"""Wannabe. Azurite grows square shoulders on the front joints, one new
facet per bass attack. Malachite copies even the flaws one attack late.
On the drop it gives itself away. The planes buckle into concentric green
knuckles, first in a pair, then four nodules that swell through each other.
In the break only a blue specimen and its green inclusion are left."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Wannabe", "artist": "Vorso", "bpm": 172.0, "seconds": 318}
SWATCHES = {"azurite": "#132dff", "face": "#39bcff", "malachite": "#0aff47",
            "vein": "#00843f", "glint": "#c0ffe2"}
KNOBS = {"grain": Knob(1., .6, 1.55), "bulge": Knob(1., .4, 1.6)}
PADS = {"impersonate": Pad("hold", "face"), "split": Pad("fire", "malachite")}


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x,y,z = p.T
    # Three arms of each nodule. Different strips give different planes
    # of cleavage, continuous through the elbow of the joint.
    pieces = []
    for j in (1,7,3,5):
        d = np.abs(p-cube.corner_xyz[j])
        arm = d.argmax(1)
        i = np.flatnonzero((z>-.94) & ((x>0)==(j>=4)) & ((y>0)==bool(j&2)))
        a,b,r = d[i].T
        u = np.maximum(np.maximum(a,b),r)
        flat = u + .38*(a+b+r-u)
        width = np.minimum(a+b,.30)-.15
        rad = np.sqrt((a-.11)**2+(b-.11)**2+(r-.12)**2)
        pieces.append((i,flat,rad,arm[i],width,(b-a)*3.5+r*2.7, cube.diagonals[i]))
    return dict(score=Score(),hero=Hero("bass",65,270), pieces=pieces,
                t=0., offset=0., step=0., start=0, era=0, hit=0, kick=9., snap=9., split=9.,
                index=0, prev=1, pitch=.4, low=0., green=0., age=9.,
                size=np.array([.72,.55,.43,.37]), echo=np.zeros(4), heat=np.zeros(4))


def light(rgb,i,tone,value):
    k = np.flatnonzero(value>.012)
    rgb[i[k]] += tone*value[k,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",65,270),t=0.,offset=0.,step=0.,start=0,era=0,
                 kick=9.,snap=9.,split=9.,age=9.,green=0.,low=0.,index=0,prev=1,hit=0)
        v["heat"][:] = v["echo"][:] = 0
        v["size"][:] = [.72,.55,.43,.37]
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear, f.dt/s.span
    for key in ("kick","snap","split","age","t"):
        v[key] += dt
    if s.drop:
        v.update(start=e.beats,era=s.drops,green=1.,step=0.,offset=0.)
        if f.track and f.track.phrase:
            v["era"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    t = v["t"]
    if e.kick or s.drop:
        v["kick"] = 0.
    if e.snap:
        v["snap"] = 0.
    if f.pad["split"].pressed:
        v["split"] = 0.
    v["heat"] *= np.exp(-dt/.54)
    # The copy only knows the previous cut. A sustained growl changing
    # register earns a cut too, without waiting for another onset.
    if h.note or s.drop or (h.on and abs(h.pitch-v["pitch"])>.21 and v["age"]>.34):
        v["echo"][:] = v["size"]
        v["prev"] = v["index"]
        v["hit"] += 1
        j = (0,1,3,2,1,0,2,3)[(v["hit"]+2*(n//8))%8]
        v.update(index=j,age=0.,pitch=h.pitch)
        v["size"][j] = .64+.13*round(h.pitch*4)
        v["heat"][j] = 1.
        v["step"] += (.31+.19*h.pitch)*(-1 if n//16%2 else 1)
    v["offset"] += (v["step"]-v["offset"])*(1-np.exp(-dt/.15))
    v["low"] += (min(1.,.65*h.level+.55*e.rumble)-v["low"])*(1-np.exp(-dt/.19))
    low,k = v["low"],v["kick"]
    burst = max(0.,min(1.,(10-s.since)/2))
    go = max(s.drive,burst)
    age = v["split"]
    want = max(burst, float(s.storm>.56 and s.drops>0 and s.calm<4))
    if f.pad["impersonate"].held:
        want = 0.
    v["green"] += (want-v["green"])*(1-np.exp(-dt/.76))
    green = v["green"]
    act = (s.scene+v["era"])%4
    pair = (n//8+act)%2
    build = min(1.,max(.12,s.togo/8))
    awake = min(1.,.14+3*f.energy)
    for j,(i,flat,rad,arm,w,phase,lace) in enumerate(v["pieces"]):
        main = (j//2==pair) or (v["era"]%2==0 and burst>0)
        chosen = j==v["index"]
        heat = v["heat"][j]
        # Double crystal in a diagonal pair. In quiet passages the other
        # pair recedes into the corner unless selected by the bass.
        show = 1. if main or chosen else .18+.59*go
        if not s.drops and t<8:
            show *= min(1.,(t+1)/(1+4*j))
        punch = max(0.,1-k)
        length = .16+.26*go+.17*low+.22*heat
        if green<.97:
            notch = np.where(arm==((j+n//16)%3),.24,0.)
            cut = flat+notch+w*.67
            reach = v["size"][j]*.79+length+.045+.18*punch
            # Keep a black cleft between prisms and reserve the end for
            # the blue lip. The green centre grows one terrace at a time.
            step = .41/f.knob["grain"]
            line = cut/step
            gap = line-np.floor(line)
            boundary = (.23+.33*e.lift+.19*(j==v["prev"]))*v["echo"][j]
            facet = (cut<reach)&(gap>.21)
            power = (1-green)*show
            light(rgb,i,c["azurite"],facet*(cut>=boundary)*power*(.88+.28*punch))
            light(rgb,i,c["face"],facet*(gap>.78)*(cut>=boundary)*power*(.26+.42*heat))
            light(rgb,i,c["malachite"],facet*(cut<boundary)*power*(.52+.42*low))
            light(rgb,i,c["glint"],(abs(cut-reach)<.072)*power*(.16+.74*heat))
        if green>.03:
            # A bumpy skin with veins on the inside. The kick inflates
            # it from the joint. The bass shifts the strata under the skin.
            wobble = np.sin(phase+1.35*t+j*1.5)*(.065+.08*low)
            d = rad+wobble*f.knob["bulge"]
            # Opposed lobes trade volume. At the second long drop the
            # split runs left/right instead of across a diagonal.
            axis = j//2 if act%2 else int(j in (0,2))
            swing = (1-2*axis)*np.cos(1.57*(t if not burst else s.since)+.36*v["offset"])
            extent = .48+.18*main+.12*burst+length*.58+.29*punch+.36*swing
            if act==2:
                extent += .18*np.cos(t*.8+j*np.pi)
            elif act==3:
                extent += np.where(arm==1,.24,-.13)
            r = (d*([2.25,2.9,1.86,2.55][act])*f.knob["grain"]-v["offset"]-.47*low)
            band = r-np.floor(r)
            fill = (d<extent)*(band>.39)
            power = green*(.48+.23*main+.3*burst+.19*low)
            light(rgb,i,c["vein"],fill*power)
            light(rgb,i,c["malachite"],fill*(band>.58)*power*(.71+.24*heat))
            light(rgb,i,c["glint"],fill*(band>.88)*power*(.19+.51*heat))
            light(rgb,i,c["malachite"],(abs(d-extent)<.092)*green*(.78+.34*heat))
        # A snare splits the diagonal seam and shoots chips down the
        # two side branches. The pad breaks all four specimens together.
        snap = min(v["snap"],age)
        crack = (lace | ((arm==2)&(abs(flat-.32-1.6*snap)<.32)))
        if main or age<1.3:
            light(rgb,i,c["face"],crack*max(0.,1.1-snap)*(.32+.59*go))
        if age<1.45:
            light(rgb,i,c["malachite"],(abs(rad-1.54*age)<.15)*min(1.,1.45-age))
        # A fresh fracture stays bright over either material.
        edge = abs(rad-(.33+.72*v["pitch"]+.21*min(v["age"],1.)))
        if chosen:
            light(rgb,i,c["glint"],(edge<.15)*(.25+.95*max(heat,h.level))*s.hero_light)
    rgb *= awake*s.light*build
