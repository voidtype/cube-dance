"""A shop's last deterrent. A pink dye capsule on blue denim, chrome jaws
squeezing in time with the bass. The tag breaks at the drop and the ink
comes down the seams in separate rivulets, pooling at the hem. Next time
it wicks upwards, then bursts out of both ends of the jacket at once.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dissuade", "artist": "Mefjus", "bpm": 172.0, "seconds": 346}
SWATCHES = {"indigo": "#223dff", "chrome": "#bceaff", "ink": "#ff0064",
            "wet": "#ff99d4", "bruise": "#9500ac"}
KNOBS = {"pinch": Knob(1., .25, 1.55), "wick": Knob(1., .6, 1.5)}
PADS = {"rupture": Pad("fire", "ink"), "inside out": Pad("toggle", "indigo")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Distances start at the middle of the collar, turn at each shoulder,
    # and continue down the seams and away across the depth of the jacket.
    top = (y>0) & ~g.post
    front = (z>.78) & ~g.post
    arms = np.flatnonzero(g.post)
    trim = np.flatnonzero(~g.post & ~front)
    lane = g.lane.astype(np.float32)
    return dict(g=g, x=x, y=y, z=z, arms=arms, trim=trim,
                collar=[np.flatnonzero(front & (top==k)) for k in (False,True)],
                thread=(.25+lane*.75), diag=cube.diagonals,
                score=Score(), hero=Hero("bass",75,305), age=99., count=0, t=0.,
                k=9., sn=9., pitch=.5, squeeze=0., last=0, side=1, tear=0.,
                stain=np.zeros(cube.n,np.float32), seam=0., start=0)


def paint(rgb, i, tone, amount):
    j = np.flatnonzero(amount>.008)
    if j.size:
        rgb[i[j]] += tone*amount[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",75,305),age=99.,count=0,t=0.,k=9.,sn=9.,
                 pitch=.5,squeeze=0.,last=0,side=1,tear=0.,seam=0.,start=0)
        v["stain"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["t"] += dt
    v["age"] += dt
    v["k"] = 0. if e.kick or s.drop else v["k"]+dt
    v["sn"] = 0. if e.snap else v["sn"]+dt
    if e.snap:
        v["side"] *= -1
    if h.note:
        v["pitch"] = h.pitch
        v["last"] += 1
    v["squeeze"] = 1. if h.note else v["squeeze"]*np.exp(-dt/.48)
    if s.drop:
        v["start"],v["count"] = e.beats,s.drops
        if f.track and f.track.phrase:
            ps = f.track.phrases
            v["count"] = sum(p.kind=="chorus" and (not j or ps[j-1].kind!="chorus")
                             for j,p in enumerate(ps) if p.time <= (f.track.elapsed or 0)+.2*s.span) or s.drops
    n = e.beats-v["start"]
    scene = (s.scene+v["count"])%3
    split = (n//8)%2
    if s.drop or f.pad["rupture"].pressed or (e.beat and n%8==0 and s.storm>.6 and v["age"]>5):
        v["age"] = 0.
        v["stain"].fill(0.)
    age, t = v["age"], v["t"]
    burst = np.clip((9-age)*.7,0.,1.)
    flip = (v["count"]==2) ^ bool(n//16%2 and v["count"]) ^ f.pad["inside out"].active
    flow = 1 if flip else -1
    pressure = min(1., f.knob["pinch"]*(.46*h.level+.35*e.rumble+.54*v["squeeze"]))
    v["seam"] += dt*(.12+.45*e.rumble)
    v["tear"] += (pressure-v["tear"])*(1-np.exp(-dt/.12))
    drive = max(s.drive,burst)
    hot = min(1.,max(0.,(10-s.since)/2))
    weight = (.38+.57*drive+.24*hot)
    build = min(1.,max(0.,s.togo/8))
    # Denim. A pulled thread shifts one row of running stitches relative
    # to its mate. A snare rips both rows apart from the same buttonhole.
    i = v["arms"]
    x,y,z,l = v["x"][i],v["y"][i],v["z"][i],v["thread"][i]
    up = y*flow
    near = z>0
    bias = x*v["side"]
    length = (up+1)*.5
    twin = (v["count"]>=3 and not split) or (scene==2 and split)
    if twin:
        length = 1-abs(up)
    rip = abs(y-.37*bias) - v["sn"]*2.28
    stitch = y*(3.1+scene*.57)+.27*np.sign(x)+.51*(l>.6)+v["seam"]*np.sign(x)
    thread = abs(stitch-np.rint(stitch))
    ink = v["stain"]
    ink *= np.exp(-dt/(1.06 if burst else .46))
    # The fastest runner opens a path for the next one, leaving a dark stain.
    speed = (.47+.53*l)*f.knob["wick"]
    if split:
        speed *= np.where(x>0,1.2,.72)
    tip = (age-.28)*speed*.56
    delay = length-tip
    if burst:
        ink[i] = np.maximum(ink[i],np.clip(1-abs(delay)*5,0,1)*burst)
    soak = ink[i]*np.where(near,1.,.09)
    field = np.where(near,1.,.065+.26*hot)*weight
    paint(rgb,i,c["indigo"],(thread<.112+.054*v["tear"])*field*(1-soak))
    paint(rgb,i,c["chrome"],(abs(rip)<.18)*(v["sn"]<.76)*field*(bias>0)*.89)
    paint(rgb,i,c["indigo"],(abs(rip)<.24)*(v["sn"]<.76)*field*(bias<0))
    paint(rgb,i,c["bruise"],soak*.82)
    paint(rgb,i,c["ink"],(abs(delay)<.17)*burst*field)
    paint(rgb,i,c["wet"],(abs(delay)<.047)*burst*field)
    # More dye pumps through the puncture on each bass note, splitting
    # at the zipper. The stain catches individual strips at different depths.
    pump = (1-v["squeeze"])*1.38
    leak = abs(length+.16*(1-l)-pump)
    paint(rgb,i,c["ink"],(leak<.155)*drive*field*(.64+.36*burst))
    if h.on and not burst:
        bite = abs(y-(v["pitch"]-.46)*1.5*np.sign(x))
        paint(rgb,i,c["ink"], (bite<.21)*near*(x*(1-2*(v["last"]%2))>0)*h.level)
    # A kick drives a wide pleat from the hem through both side gussets.
    i = v["trim"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    seam = 1-z+np.maximum(0.,1-abs(x))
    fold = seam-3.6*v["k"]
    pleat = np.clip(1.4-abs(fold)*3.15,0,1)
    paint(rgb,i,c["indigo"],pleat*weight*(.09+.91*(y*flow>0)))
    paint(rgb,i,c["chrome"],(abs(fold)<.105)*weight*(x*v["side"]>0)*.7)
    grit = np.sin(12*seam+v["thread"][i]*4-3*t)>.32
    paint(rgb,i,c["ink"],grit*burst*(abs(seam-1.45*age)<.74))
    paint(rgb,i,c["bruise"],grit*(abs(seam-1.7)<.38)*drive*.53*burst)
    # The hem bunches up around the kick, then catches the spill.
    i = v["collar"][int(flip)]
    d = abs(v["x"][i])
    pleat = abs(d-.85*min(1.,v["k"]*1.7))
    pool = np.clip((age-1.45)*.66,0,1)*burst
    edge = .94-pool*(.41+.28*h.level+.21*np.sin(t*2)+.2*v["thread"][i])
    paint(rgb,i,c["indigo"],(pleat<.204)*weight*max(0.,1-v["k"]*.91))
    paint(rgb,i,c["chrome"],(pleat<.072)*e.thump)
    paint(rgb,i,c["ink"],((d>edge)&(d<edge+.4))*pool*weight)
    paint(rgb,i,c["wet"],(abs(d-edge)<.06)*pool*.83)
    rgb *= s.light*(.16+.84*build)*(1-.18*pressure)
    # The security tag. Black clearance either side of the vial, a thin
    # reflection, and two heavy metal jaws. The break exposes sharp ends.
    i = v["collar"][int(not flip)]
    x = v["x"][i]
    off = (.22*v["side"] if split else .0)+.28*(v["pitch"]-.45)
    r = abs(x-off)
    radius = .43-.24*pressure+.07*np.sin(1.3*t)
    crack = min(1.,age*1.34)*burst
    jaw = radius+.21+.32*crack
    cut = r-.21*v["diag"][i]-.13*v["thread"][i]
    glass = (r<radius) & (cut>.56*crack-.27)
    shine = s.hero_light*(.43+.57*build)
    paint(rgb,i,c["ink"], glass*shine*(.78+.57*pressure))
    paint(rgb,i,c["wet"], glass*(v["thread"][i]>.82)*shine*.41)
    paint(rgb,i,c["chrome"],(abs(r-jaw)<.068+.042*pressure)*shine*(.72+.34*v["squeeze"]))
    if burst:
        gap = abs(cut-.92*crack)
        paint(rgb,i,c["ink"],(gap<.36)*burst*shine)
        paint(rgb,i,c["wet"],(gap<.14)*burst*shine)
    rgb *= min(1.,.24+f.energy*3)
