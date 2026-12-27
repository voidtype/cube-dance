"""Stop & Search. Two ice-blue handprints pat down the wall in syncopation.
The kick moves one palm, the clap plants the other. The bass pulls at the
pocket linings. A syllable shakes a little piece of colour out of a cuff.
Five of them break loose at the drop. First they spill out and skip along
the floor, then fly up the wall and finally run through the grabbing hands."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Frisco, Sweetie Irie, P Money, Whiney, Hugh Hardie (Extended Version) 87",
        "artist":"Stop & Search","bpm":174.0,"seconds":247}
SWATCHES = {"glove":"#123dff", "cuff":"#3fb1ff", "mint":"#00ff85",
            "amber":"#ff9700","scarlet":"#ff1536","violet":"#bb19ff","white":"#fffde7"}
KNOBS = {"grip":Knob(1,.6,1.5), "skip":Knob(1,.35,1.65)}
PADS = {"empty":Pad("fire","mint"), "hands up":Pad("hold","cuff")}
LOOT = ("mint","amber","scarlet","violet","white")


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    i = np.flatnonzero(z>.77)
    a,b = x[i],y[i]
    # Each hand can bend around the upper or lower corner and reach in.
    upright = np.abs(a)>np.abs(b)
    reach = np.where(upright,b,np.sign(b)*(2-np.abs(a)))
    # Two U-shaped alleys, each starting at one wrist and passing
    # through the floor or ceiling on its way to the opposite wrist.
    lane = np.where(upright,np.sign(a)*(2+b),a)
    high = np.where(upright,np.sign(a)*(2-b),a)
    rail = np.flatnonzero(cube.rails & (z<.77) & (z>-.78))
    return dict(score=Score(),hero=Hero("voice",345,890),i=i,y=b,x=a,reach=reach,
                side=(a>0).astype(np.int32),upright=upright,diag=cube.diagonals[i],low=lane,high=high,
                trim=(np.abs(a)+np.abs(b)>1.9).astype(np.float32),
                rail=rail,z=z[rail],back=np.sign(x[rail]*y[rail]),
                ink=np.empty((7,len(i)),np.float32), palm=np.array([.81,.58]),
                aim=np.array([.81,.58]),hit=np.ones(2),t=0.,bass=0.,knock=0,word=0,
                fly=[],since=99.,pitch=.45,start=0,act=0)


def strip(d,w):
    return np.clip((w-np.abs(d))*47+.5,0,1)


def release(v,colour,side,up,speed,size):
    # Distance from the far end of the alley. Fold it back at either wall.
    start = (2+v["palm"][side]*(-1 if up else 1))*(2*side-1)
    v["fly"].append([colour,start,up,speed*(1-2*side),0.,size])
    if len(v["fly"])>8:
        discard = next((j for j,a in enumerate(v["fly"]) if a[5]<.19 or a[4]>3),0)
        v["fly"].pop(discard)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",345,890),t=0.,bass=0.,knock=0,word=0,
                 fly=[],since=99.,start=0,act=0)
        v["palm"][:] = v["aim"][:] = [.81,.58]
        v["hit"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["t"] += dt
    v["since"] += dt
    if s.drop:
        v.update(start=e.beats,act=s.drops,knock=0,fly=[])
        if f.track and f.track.phrase:
            parts = f.track.phrases
            v["act"] = sum(q.kind=="chorus" and (i==0 or parts[i-1].kind!="chorus")
                    for i,q in enumerate(parts) if q.time<=(f.track.elapsed or 0)+.2*s.span)
    n = e.beats-v["start"]
    act = v["act"]
    mode = (s.scene+act)%4
    swap = n//8%2
    up = (n//16%2==1) ^ (act==2)
    out = min(1.,max(0.,(12-s.since)/4))
    go = max(s.drive,out)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.13))
    bass = v["bass"]
    v["hit"] *= np.exp(-dt/.48)
    # The two hands take independent steps down the jacket. A double hit
    # plants both, then the next hand springs across the seam.
    for which,heard in enumerate((e.kick,e.snap)):
        if not heard:
            continue
        hand = which ^ swap
        v["hit"][hand] = 1.
        k = v["knock"]%8
        pos = (.98,.65,.32,.03,-.29,-.51,-.85,-1.25)[k]
        if mode==1:
            pos = (.24,.78,-.24,-.78,1.26,.48,-1.26,-.48)[k]
        if mode==2:
            pos = abs(pos)*(2*hand-1)
        v["aim"][hand] = -pos if up else pos
        v["knock"] += 1
    if s.drop or f.pad["empty"].pressed:
        for j in range(5):
            release(v,j,j%2,up ^ (j in (2,3)),.86+.44*j,.20)
            v["fly"][-1][1] = (-2.04,1.25,-1.46,2.26,-.31)[j]
        v["aim"][:] = [1.43,1.43 if act!=3 else -1.43]
        v["hit"][:] = 1.
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.16 and v["since"]>.24):
        v["pitch"],v["since"] = h.pitch,0.
        hand = (v["word"]+swap)%2
        v["word"] += 1
        colour = (v["word"]+int(h.pitch*3))%5
        release(v,colour,hand,up ^ (mode==3 and hand==1),1.47+1.25*h.pitch,.165)
    aim = v["aim"]
    if f.pad["hands up"].held:
        aim = 1.28
    elif s.togo<8:
        aim = -.62
    elif s.calm>4:
        aim = .47+.52*np.sin(v["t"]*.36+np.array([0.,1.5]))
    v["palm"] += (aim-v["palm"])*(1-np.exp(-dt/(.11 if go>.45 else .39)))

    ink = v["ink"]
    ink.fill(0)
    idx,side = v["i"],v["side"]
    x,y = v["x"],v["y"]
    press = v["hit"][side].astype(np.float32)
    middle = v["palm"][side].astype(np.float32)
    turn = np.where(middle>0,-1,1).astype(np.float32)
    grip = f.knob["grip"]*(1+.32*press+.20*out)
    d = (v["reach"]-middle)*turn/grip
    # Flat palm, a gap at the wrist and four bright fingertips.
    palm = strip(d,.30)
    fingers = (d>.34)*(d<.84)*strip((d-.4)*8-np.rint((d-.4)*8),.285)
    wrist = strip(d+.46,.076)
    thumb = strip(d-.27,.20)*v["trim"]
    ink[0] = (palm+fingers*.88+wrist)*(.66+.33*go)
    ink[1] = (palm*press+.75*fingers+.65*wrist+.46*thumb)*(.62+.38*go)
    # Inside-out linings. The bass folds them towards the zip while the
    # fingers catch at their outside edges. The seams part on a drop.
    rails = ~v["upright"]
    seam = np.abs(x)-.27-.45*(1-bass)
    active = (y>0)==up
    lining = rails*strip(seam,.14+.105*bass+.04*out)
    ink[0] += lining*(.38+.58*go)
    ink[1] += rails*active*strip(seam-.15,.055)*(.46+.51*go)
    if out:
        ink[1] += strip(np.abs(v["reach"])-1,.225)*out
        ink[0] += rails*strip(x,.13)*out
    ink[:2,v["diag"]] = 0
    rr = v["rail"]
    crease = v["z"]+.28*v["back"]*(1-2*swap)-.45*np.sin(v["t"]*.82)
    depth = strip(crease,.25+.26*bass)*(.19+.56*go)
    rgb[rr] = depth[:,None]*c["glove"]
    dim = s.light*(.23+.77*min(1.,max(0.,s.togo/8)))
    ink[:2] *= dim*(1-.24*h.shine)
    rgb *= dim
    # Each syllable owns a new spark. The older ones bounce and lose
    # their colour, leaving the new one alone at full brightness.
    for item in v["fly"]:
        col,pos,top,vel,age,size = item
        age += dt
        item[4] = age
        pos += dt*vel*f.knob["skip"]*(1+.27*min(age,1))
        if abs(pos)>2.86:
            pos = np.sign(pos)*(5.72-abs(pos))
            item[3] *= -.79
        item[1] = pos
        track = v["high"] if top else v["low"]
        visible = v["upright"] | ((y>0)==top)
        gap = track-pos
        power = min(1.,max(0.,1.13-age/(5.2 if size>.19 else 2.65)))
        shape = strip(gap,size*(.7+.65*power))
        shape += .38*strip(gap+.17*vel,.083)
        spark = visible*shape*power
        ink[:2] *= 1-np.minimum(1.,spark*1.46)
        ink[2+col] += spark*s.hero_light*(1+.27*out)
    v["fly"] = [a for a in v["fly"] if a[4]<(5.85 if a[5]>.19 else 3.)]
    rgb[idx] = ink.T @ np.stack([c[k] for k in ("glove","cuff")+LOOT])
    rgb *= min(1.,.16+3*f.energy)
