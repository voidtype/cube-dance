"""Unfolding. A telescope leaves its packing case. Two booms pull out,
a mast rises, then five layers of sunshield stretch apart. The voice tests
one gold mirror segment at a time. At the drop the wings hinge home and
eighteen separate glints learn to focus on one point. The next alignment
starts from the other hinge. The last one splits a double star."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Unfolding (feat. Laurelle Robichaud)", "artist": "Etherwood", "bpm": 165.0, "seconds": 294}
SWATCHES = {"gold":"#ff9f04", "edge":"#be5807", "silver":"#b1c7ec",
            "foil":"#9550a2", "rose":"#ed679c", "star":"#f4fcff"}
KNOBS = {"focus":Knob(1.,.4,1.85), "tension":Knob(1.,.4,1.6)}
PADS = {"deploy":Pad("fire","gold"), "binary":Pad("toggle","star")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Nine panels per wing. Each segment has a bevel on the outer
    # strips, and a narrow seam that stays dark when the mirror locks.
    deep = cube.rails & (abs(z)<abs(x))
    i = np.flatnonzero((z>0)&~deep)
    along = np.where(cube.posts,2-y,np.where(y>0,abs(x),4-abs(x)))[i]
    side = np.sign(x[i])
    p = along*2.25
    num = np.minimum(8,p.astype(int))
    cell = np.where(side>0,num,17-num)
    rim = abs(p-num-.5)+.084*(z[i]<.9)
    rails = np.flatnonzero(deep)
    posts = np.flatnonzero(cube.posts)
    return dict(score=Score(),hero=Hero("voice",390,1030),i=i,side=side,along=along,
                cell=cell,rim=rim,outer=z[i]>.9,
                rails=rails,depth=z[rails],high=y[rails]>0,wing=np.sign(x[rails]),
                posts=posts,y=y[posts],x=np.sign(x[posts]),face=z[posts]>0,
                age=99.,time=0.,order=0,base=0,knock=9.,click=9.,low=0.,
                last=.5,lens=0.,note=9.,selected=0,points=np.zeros(18,np.float32),
                focus=0.,unpacked=0.,test=0,sign=1)


def light(rgb,ids,mask,tone,gain):
    j = np.flatnonzero(mask)
    if j.size:
        k = ids[j]
        w = gain[j] if np.ndim(gain) else gain
        for channel in range(3):
            rgb[k,channel] += tone[channel]*w


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",390,1030),age=99.,time=0.,order=0,base=0,
                 knock=9.,click=9.,low=0.,last=.5,lens=0.,note=9.,selected=0,
                 focus=0.,unpacked=0.,test=0,sign=1)
        v["points"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["age"] += b
    v["time"] += b
    v["note"] += b
    v["knock"] = 0. if e.kick else v["knock"]+b
    v["click"] = 0. if e.snap else v["click"]+b
    if s.drop or f.pad["deploy"].pressed:
        order = s.drops
        if s.drop and f.track and f.track.phrases:
            seq = f.track.phrases
            order = max(order,sum(p.kind=="chorus" and (not j or seq[j-1].kind!="chorus")
                             for j,p in enumerate(seq) if p.time<=(f.track.elapsed or 0)+.3*s.span))
        v.update(order=order,age=0.,base=e.beats,knock=0.,click=0.,unpacked=1.,focus=0.)
    n = e.beats-v["base"]
    age,t,order = v["age"],v["time"],v["order"]
    scene = (n//32+order)%4
    invert = order==2 or (n//16%2 and scene==3) or (order>=3 and age<12)
    twin = f.pad["binary"].active or order>=3
    lock = max(0.,min(1.,(13-age)/4))
    go = max(lock,s.drive)
    bass = v["low"] = v["low"]+(e.rumble-v["low"])*(1-np.exp(-b/.15))
    heel,snap = v["knock"],v["click"]
    v["points"] *= np.exp(-b/.92)
    if h.note or (h.on and abs(v["last"]-h.pitch)>.18 and v["note"]>.32):
        j = min(8,int(9*h.pitch))
        v["sign"] *= -1
        pick = j if v["sign"]>0 else 17-j
        v["points"][pick] = 1.
        v.update(last=h.pitch,note=0.,selected=pick,lens=(h.pitch-.5)*1.35,test=v["test"]+1)
    # Assembly latches in stages. A fresh cue into a build still deploys
    # the sunshield. In quiet passages the wings fold back into shadow.
    goal = min(1.,.13+.16*(n//16)+.008*v["test"])
    if s.togo<32 or order:
        goal = 1.
    if s.calm>7 and s.togo>32 and order:
        goal = .35
    v["unpacked"] += (goal-v["unpacked"])*(1-np.exp(-b/2.8))
    unfold = v["unpacked"]
    gather = max(0.,1-s.togo/8) if age>12 else 0.
    v["focus"] += (v["lens"]-v["focus"])*(1-np.exp(-b/.27))
    i,along,rim,cell,side = v["i"],v["along"],v["rim"],v["cell"],v["side"]
    u = 4-along if invert else along
    # The mast is visible inside a wing, behind the moving gold panels.
    length = .41+2.78*unfold
    shaft = (u<length)&(v["outer"])&(side==(1 if n//8%2 else -1))
    light(rgb,i,shaft & (rim>.335) & (rim<.42) & (lock<.5),c["silver"],.35+.18*go)
    light(rgb,i,(u<.37+.33*unfold)&(rim<.4),c["edge"],.7*(1-lock))
    # The hinge runs out to the end of each boom. A kick sends both
    # bearings racing from the centre to the two outer ends.
    wave = abs(abs(u-2)-1.99*heel)
    light(rgb,i,(wave<.33)&(rim<.325),c["gold"],.27+.49*go)
    # Snap opens the accordion folds, with a little pink leading edge.
    # Five sheets at distinct depths get pulled apart by the bass.
    j,z,high,wing = v["rails"],v["depth"],v["high"],v["wing"]
    spread = (.39+.61*unfold)*(.76+.18*bass+.12*np.exp(-snap/.4))
    axis = (z+.065*wing*np.sin(t*.41)+.07*(~high))/spread
    fold = axis/.335
    layer = np.rint(fold)
    seam = abs(fold-layer)
    present = (abs(layer)<=2)&(layer+2<5.4*unfold)&(high | (go>.4))
    taut = min(.33,(.128+.067*bass+.059*lock)*f.knob["tension"])
    light(rgb,j,present & (seam<taut) & (layer<0),c["foil"],.5+.37*go)
    light(rgb,j,present & (seam<taut) & (layer==0),c["silver"],.36+.46*go)
    light(rgb,j,present & (seam<taut) & (layer>0),c["rose"],.46+.39*go)
    light(rgb,j,abs(z-.84+2.37*snap)<.24,c["silver"],go*.62)
    # Bass tensions the two ends of each foil. The back stays in shadow
    # except at the instant a new sheet snaps taut.
    j,y,x,F = v["posts"],v["y"],v["x"],v["face"]
    pull = .16+.49*bass+.12*np.cos(.48*t+x)
    band = abs(abs(y)-pull)
    light(rgb,j,(band<.128)&(F | (snap<.38)),c["foil"],go*.74*(1-lock)*min(1.,2*unfold))
    light(rgb,j,(abs(y-.87+2.6*snap)<.156)&F,c["rose"],.68*go)
    # The two mirror wings rotate into the aperture together. The gaps
    # breathe with the bass. Later the rows take turns correcting focus.
    hinge = min(1.,age/.85)
    opened = .45+1.34*unfold+.53*go
    if order or lock:
        opened = 1.46+1.56*go+lock*1.17
    if age<1.:
        opened = 1.93+2.1*np.sin(hinge*np.pi/2)
    start = 0. if lock else .55+.39*np.sin(t*.52)
    group = (cell+n//8)%3
    if scene==0:
        group = (cell//3+n//8)%3
    elif scene==2:
        group = (cell+np.where(side>0,n//4,-n//4))%3
    width = .167+.053*bass+.039*lock
    panel = (u<opened)&(u>start)&(rim<width)
    lit = (.41+.22*go+.10*lock)*np.where((group==0)&(lock<.5),.34,1.)
    light(rgb,i,panel,c["gold"],lit)
    light(rgb,i,(u<opened)&(u>start)&(rim>=width)&(rim<width+.067),c["edge"],.69+.19*go)
    # A tiny part of the celestial image crosses each polished segment.
    # Misaligned at first, the separate glints agree at the latch.
    aim = .14*np.sin(1.15*t+cell*1.72)*(1-lock)
    sheen = abs(rim-.16-aim)<.046
    light(rgb,i,panel & sheen,c["star"],(.23+.15*lock)*(.53+.47*e.thump))
    rgb *= s.light*(1-.81*gather)
    # The singer picks out a facet, then its light travels along a fine
    # thread to the focus. Each new note relocates the bright image.
    hit = v["points"][cell]
    vocal = s.hero_light*(1-.44*gather)
    light(rgb,i,(hit>.06)&(rim<.32),c["star"],hit*vocal)
    focus = v["focus"]*f.knob["focus"]
    if twin:
        focus = side*(.64+.52*abs(focus))
    dist = abs(side*u-focus)
    if lock or (order and v["note"]<1.5):
        ray = abs(dist-3.94*(1-min(1.,(age if age<2 else v["note"])/1.22)))
        light(rgb,i,(ray<.235)&v["outer"],c["star"],(.39+.52*lock)*vocal)
    star = max(.21,.76*h.level,np.exp(-v["note"]/.46),lock)
    rgb[i[dist<.295]] *= 1-.82*star
    light(rgb,i,dist<.105+.064*star,c["star"],star*vocal)
    np.minimum(rgb,.93,out=rgb)
    rgb *= min(1.,.25+3*f.energy)
