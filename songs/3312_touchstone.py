"""Own Up. Gold samples dragged on a black touchstone, one scratch for
each bass attack. A green bead rolls along the front rim with the vocal,
then runs down the side into the marks. At the drop the centre of each
false mark turns turquoise and fizzes away to both ends. One stripe stays
pure gold. The second trial turns the stone upright and tests both sides."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title":"5542701_Own_Up_AC_Slater_remix","artist":"","bpm":125.0,"seconds":313}
SWATCHES = {"gold":"#ffcb05","copper":"#e07801","acid":"#8dff04","patina":"#00bc82",
            "froth":"#89ffcc","pure":"#fff598"}
KNOBS = {"Carats":Knob(1,.48,1.4),"Etch":Knob(1,.42,1.9)}
PADS = {"Acid":Pad("fire","acid"),"Keep":Pad("toggle","pure")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    groups = []
    for mask in (cube.rails & (y<0),cube.posts,cube.rails & (y>0),cube.corners):
        i = np.flatnonzero(mask)
        u = np.where(abs(x[i])<abs(z[i]),x[i],z[i]) if len(groups)!=1 else y[i]
        # Each sample is a broad oblique scratch over the parallel rods.
        lane = np.where(len(groups)==1,abs(x[i]),abs(y[i]))
        q = np.clip(.5+.589*u+.31*(lane-.93),0,.999)*6
        slot = q.astype(int)
        groups.append((i,x[i],y[i],z[i],u,slot,q-slot,g.grain[i]))
    # Unwrap the crowd face from the middle of the top beam clockwise.
    scale = np.maximum(abs(x),abs(y))+.001
    a,d = x/scale,y/scale
    path = np.where(d>=abs(a),a,np.where(a>=abs(d),2-d,np.where(d<=-abs(a),4-a,6+d)))%8
    edge = np.flatnonzero(z>.81)
    return dict(score=Score(),hero=Hero("bass",49,255),vocal=Hero("voice",300,713),groups=groups,
                edge=edge,path=path[edge],angle=0.,target=0.,age=np.full(6,99.),index=0,
                beat=0,trial=0,bath=999.,stamp=9.,clap=9.,word=9.,turn=1,low=0.,t=0.,picked=2,
                phase=0.,bite=9.,tilt=.5)


def ink(rgb,i,tone,a):
    j = np.flatnonzero(a>.008)
    rgb[i[j]] += a[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",49,255),vocal=Hero("voice",300,713),stamp=9.,clap=9.,
                 word=9.,bite=9.,trial=0,bath=999.,beat=0,angle=0.,target=0.,low=0.)
        v["age"][:] = 99.
    h,w = v["hero"],v["vocal"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    w.hear(f.audio,e,f.dt,s.span)
    for k in ("stamp","clap","word","t","bath","bite","age"):
        v[k] += b
    if s.drop:
        v.update(beat=e.beats,trial=s.drops,angle=4.,target=4.,stamp=0.,clap=0.)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            v["trial"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.12)
    n = e.beats-v["beat"]
    flip = n//8%2
    upright = (v["trial"]==2) ^ (n//16%2==1)
    scene = s.scene%3
    if s.drop or f.pad["Acid"].pressed:
        v.update(bath=0.,picked=(1,4,2)[v["trial"]%3])
        v["age"][:] = .33
    bath = v["bath"]
    burst = max(0.,min(1.,(11-bath)/3))
    go = max(burst,s.drive)
    alive = min(1.,.22+3.7*f.energy)
    if e.kick:
        v["stamp"] = 0.
    if e.snap:
        v["clap"],v["turn"] = 0.,-v["turn"]
    if w.note:
        v["word"] = 0.
        v["target"] += (.54+.99*w.pitch)*(-1 if flip else 1)
    if s.togo<8:
        v["target"] = 4.+8*round((v["angle"]-4.)/8)
    elif w.since>2*s.span:
        v["target"] += b*.32
    v["angle"] += (v["target"]-v["angle"])*(1-np.exp(-b/.26))
    v["low"] += (max(e.rumble,h.level)-v["low"])*(1-np.exp(-b/.13))
    low = v["low"]
    if h.note or (h.on and abs(v["tilt"]-h.pitch)>.14 and v["bite"]>.23):
        v["tilt"],v["bite"] = h.pitch,0.
        v["index"] = (v["index"]+(-1 if flip else 1)*(1+(h.pitch>.52)))%6
        v["age"][v["index"]] = 0.
    bite = max(np.exp(-v["bite"]/.39),.54*h.level)
    # In the chorus the assay repeats on each fresh scrape. The first
    # row dissolves together. Later rows follow the bass, mark by mark.
    test = burst if bath<11 else s.storm*(s.drops>0)
    if f.pad["Keep"].active:
        test = 0.
    v["phase"] += b*(.08+.28*low+.71*go)
    for row in (0,1):
        i,x,y,z,u,slot,residue,grain = v["groups"][row]
        front = (z>.77)
        cell = 5-slot if flip and row else slot
        if scene==1 and row:
            cell = np.where(x>0,cell,5-cell)
        distance = abs(residue-.5)
        age = v["age"][cell]
        chosen = (slot==v["picked"]) & front & ((x>0) if upright else (z>.77)) & (row==int(upright))
        base = np.where(front,1.,np.where(z>0,.43*go,.065*go))
        emphasis = 1. if row==int(upright) else .76
        # Shadows between samples survive even a full-pressure rub.
        width = np.minimum(.414,(.137+.072*low+.068*(age<1.)+.038*burst)*f.knob["Carats"])
        metal = (distance<width)
        fresh = np.exp(-age/3.6)
        stage = (bath if bath<3.5 else np.minimum(age,3.5))
        edge = np.clip((stage-.14)*.345*f.knob["Etch"],0,1.32)
        if bath>=3.5:
            edge = .83+.51*np.sin(v["phase"]*2.1+cell*1.04)+.23*fresh
        d = edge*width-distance
        reacted = (d>0)*test*(~chosen)
        power = (.23+.26*go+.38*fresh+.19*burst)*base*emphasis
        ink(rgb,i,c["copper"],metal*power*(1-reacted))
        ink(rgb,i,c["gold"],metal*base*(1-reacted)*(.42*fresh+.19*low))
        # Pressure of a bass note draws one sample much wider than its neighbours.
        swipe = (cell==v["index"])*(distance<.44)*base*bite
        ink(rgb,i,c["gold"],swipe*(1-test))
        ink(rgb,i,c["acid"],swipe*test)
        if test>.03:
            bubbles = (grain<.21+.25*np.sin(18*u+v["phase"]*5))
            ink(rgb,i,c["patina"],metal*reacted*base*(.92*bubbles+.17*burst))
            foam = (abs(d)<.082)&(~chosen)&metal
            ink(rgb,i,c["froth"],foam*base*test*(.4+.58*grain))
        # One narrow yellow sample remains fixed in its physical slot.
        real = chosen & (distance<.17)
        if test>.3:
            # Leave black shoulders around the surviving line.
            rgb[i[chosen]] = 0.
            rgb[i[real]] = c["gold"]
        ink(rgb,i,c["pure"],real*(.60+.26*burst))
        if row:
            p = v["stamp"]
            press = .86-1.73*min(1.,p*1.6)
            gap = abs(u-press*np.where((x<0)&upright,-1.,1.))
            hammer = np.clip((.29-gap)*17,0,1)*max(0.,1-p)*base*go
            ink(rgb,i,c["gold"] if test<.4 else c["patina"],hammer)
        else:
            # The rolling weight that leaves the scratches.
            tool = .64*np.sin(v["phase"]*1.65)+.12*(h.pitch-.5)
            rub = abs(u-tool)<.11+.17*low
            ink(rgb,i,c["gold"],rub*bite*base*(1-.75*test))
    # A clap cracks the lid of the acid bottle. Hats glint on the lip.
    i,x,y,z,u,slot,residue,grain = v["groups"][2]
    reach = np.where(z>.74,1.,.27*go)
    split = abs(abs(u)-min(.86,v["clap"]*1.3))
    ink(rgb,i,c["acid"],(split<.21)*reach*max(0.,1-v["clap"])*(.55+.45*go))
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,e.air*3)
    ink(rgb,i,c["pure"],(abs(residue-.5)<.108)*hat*reach)
    ink(rgb,i,c["patina"],(abs(u)<.16+.26*burst)*(z>0)*(.28+.58*test))
    i,x,y,z,u,slot,residue,grain = v["groups"][3]
    on = (x*v["turn"]>0) ^ (y<0)
    ink(rgb,i,c["gold"],on*(z>0)*f.cube.diagonals[i]*(.33+.46*low))
    ink(rgb,i,c["patina"],(grain<.62)*(z>0)*test*(.61+.37*burst))
    rgb *= s.light*(.23+.77*min(1.,s.togo/8))*alive
    # The meniscus stays round and brilliant. On contact with the
    # stone it splits into two travelling fronts of acid.
    i = v["edge"]
    a = v["path"]
    q = a-v["angle"]
    if bath<8:
        q = abs(a-4.)-bath*(1. if v["trial"]==2 else .5)
    q -= 8*np.rint(q/8)
    vocal = max(w.level,np.exp(-v["word"]/.41))
    r = .15+.11*vocal+.13*burst
    haze = np.clip((r+.32-abs(q))*3.2,0,1)
    light = s.hero_light*alive
    rgb[i] *= (1-.92*haze)[:,None]
    ink(rgb,i,c["acid"],(abs(q)<r)*light*(.78+.36*vocal))
    ink(rgb,i,c["froth"],(abs(q+.04)<r*.37)*light*.84)
