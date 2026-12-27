"""BBBS in a folding type case. Three white punches print in a vertical
mirror. The fourth is orange and its lower half has been turned through
180 degrees. The bass expands the type and a clap knocks the slugs back.
At the drop the whole press flips, swapping roof and floor through the
middle of the posts. Later it double prints and turns in both directions."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"BBBS", "artist":"Clockwork", "bpm":128.0, "seconds":356}
SWATCHES = {"paper":"#fff9ed", "orange":"#ff5000", "type":"#ff9811", "carbon":"#b52a00"}
KNOBS = {"weight":Knob(1.,.5,1.45), "throw":Knob(1.,.25,1.65)}
PADS = {"S":Pad("fire","orange"), "double":Pad("toggle","paper")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    depth = cube.rails & (np.abs(z)<np.abs(x))
    ring = np.flatnonzero(~depth)
    side = np.flatnonzero(depth)
    # Typesetter's measure, -2 to 2 from the left waist over the roof to the right.
    u = np.where(np.abs(x)>np.abs(y),np.sign(x)*(2-np.abs(y)),x)
    return dict(score=Score(), hero=Hero("lead",310,925), ring=ring, u=u[ring],
                up=np.sign(y[ring]), face=z[ring]>0, diagonal=cube.diagonals[ring],
                side=side, z=z[side], dx=np.sign(x[side]), dy=np.sign(y[side]),
                beat=9., snap=9., age=9., char=-1, start=0, pitch=.5, low=0.,
                copies=np.full(4,20.), count=0, hand=1, t=0., run=0)


def paint(rgb, i, col, a):
    idx = np.flatnonzero(a>.015)
    rgb[i[idx]] += col*a[idx,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",310,925),beat=9.,snap=9.,age=9.,char=-1,
                 start=0,low=0.,count=0,t=0.,run=0)
        v["copies"][:] = 20.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats,count=0,run=s.drops,char=2)
        if f.track and f.track.phrase:
            seq = f.track.phrases
            v["run"] = max(1,sum(p.kind=="chorus" and (i==0 or seq[i-1].kind!="chorus")
                                for i,p in enumerate(seq) if p.time<=(f.track.elapsed or 0)+.2*s.span))
    n = e.beats-v["start"]
    block, italic, layout = n//8%2, n//16%2, (n//32+v["run"])%3
    v["beat"] = 0. if e.kick or s.drop else v["beat"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.09))
    v["age"] += b
    v["t"] += b
    v["copies"] += b
    # A fresh attack advances a letter, including repeated notes of the same pitch.
    # When the synth rests the kick types the four punches instead.
    struck = h.note or (h.on and abs(h.pitch-v["pitch"])>.22 and v["age"]>.32)
    if struck or s.drop or f.pad["S"].pressed or (e.kick and v["age"]>.77 and not h.on):
        letter = 3 if f.pad["S"].pressed else (v["char"]+1)%4
        v.update(char=letter,age=0.,pitch=h.pitch,count=v["count"]+1)
        v["copies"][letter] = 0.
        if letter==0 or s.drop:
            v["hand"] = (1-2*block)*(-1 if f.reverse else 1)
    age, letter = v["age"], max(0,v["char"])
    low, k, snap = v["low"],v["beat"],v["snap"]
    fly = min(1.,max(0.,(10-s.since)/2))
    go = max(fly,s.drive)
    dim = .14+.86*min(1.,max(0.,s.togo/8))
    i,u,up,face = v["ring"],v["u"],v["up"],v["face"]
    hand = v["hand"]
    size = f.knob["weight"]
    # The fourth punch changes the symmetry of the entire machine.
    turn = letter==3 or fly>.5
    x = u*hand*(up if turn else 1)
    kick = max(0.,1-k/.78)
    # A platen hits both waists together and recoils along the outside of the type.
    recess = np.abs(u)-(1.83-1.4*(1-kick**2)*f.knob["throw"])
    bed = (np.abs(recess)<.14+.16*kick)*kick*go
    paint(rgb,i,c["type"],bed*np.where(face,1.,.29*(fly<.1)))
    # Heavy bass pulls apart two square serifs. Bars have a hollow centre in italic.
    foot = np.abs(x-(1.77-.92*low if not italic else -.46-.92*low))
    serif = (foot<.21+.28*low) & ((foot>.085) | (italic==0))
    backing = np.where(face,.59,.23*(go>.45)*(fly<.1)*(up>0))
    paint(rgb,i,c["carbon"],serif*backing*(.54+.46*low))
    # Each clap ejects two blocks. Hat teeth live in the spaces between them.
    j,z = v["side"],v["z"]
    diagonal = v["dx"]*hand*(v["dy"] if turn else 1)
    slot = np.abs(z-(.92-2.4*snap))
    half = .2+.115*go
    paint(rgb,j,c["paper"],(slot<half)*(diagonal>0)*max(0.,1-snap)*(.46+.27*go))
    floor = np.abs(z+.54-.95*low)
    paint(rgb,j,c["orange"],(floor<.19+.14*low)*(diagonal<0)*go*(.5+.31*low))
    puff = max(0.,1-abs(f.audio.beat-.51)*5)*e.air
    paint(rgb,j,c["type"],(np.abs(3*z-np.rint(3*z))<.115)*puff)
    rgb *= s.light*dim
    # A solid orange impression folds down from the roof, the bottom comes up
    # under it. Each subsequent version leaves another copy in the opposite case.
    if fly>.01:
        step = s.since
        halfturn = 3 if v["run"]%2==0 else 4
        angle = np.pi*step/halfturn
        centre = 2*np.cos(angle)*(-1 if v["run"] in (2,3) else 1)
        distance = np.abs(x+2-centre)
        r = np.minimum(distance,4-distance)
        reach = (.55+.13*low)*size
        ink = np.clip((reach-r)*25,0,1)
        paint(rgb,i,c["orange"],ink*fly*np.where(face,1.,.42*(up==hand)))
        paint(rgb,i,c["type"],(np.abs(r-reach+.09)<.08)*fly*face)
        if v["run"]>=3:
            paint(rgb,i,c["paper"],(np.abs(r-1.8)<.14)*face*fly*.50)
        paint(rgb,j,c["orange"],(np.abs(z)<.395)*fly*(diagonal>0)*.82)
    # A line of type. A short warm offset under the new impression, then
    # the white strike on the front only. Each of the Bs has a different stem.
    loc = ((-1.34,-.09,1.20,-.83),(-.35,1.39,-1.08,1.05),
           (1.48,.68,-.64,-1.28))[layout]
    doubled = f.pad["double"].active or (layout==2 and italic and fly<.1)
    drift = .27*np.sin(v["t"]*.47)*(1-go)
    for m,centre in enumerate(loc):
        old = v["copies"][m]
        main = m==letter
        if not main and (old>1.05 or fly>.1):
            continue
        orient = u*hand*(up if m==3 or fly>.5 else 1)
        shift = .34*(v["pitch"]-.5)+drift if main else 0.
        off = np.abs(orient-centre-shift)
        if doubled:
            off = np.minimum(off,np.abs(orient+centre+shift))
        w = size*(.39+.11*go+.12*np.exp(-old/.3))*(1.15 if m==3 else 1.)
        if not main:
            paint(rgb,i,c["carbon"],(off<w*.77)*face*(1-old/1.05)*dim*s.light*.63)
            continue
        power = max(.46+.38*h.level,np.exp(-age/.62))
        if m==3:
            power = max(.81,power)
        stamp = (off<w)*face
        if italic:
            stamp &= ~v["diagonal"]
        paint(rgb,i,c["orange" if m==3 else "paper"],stamp*power*s.hero_light*(.65 if doubled or fly>.1 else .86))
        paint(rgb,i,c["type"],(np.abs(off-w-.16)<.057)*face*power*s.hero_light)
    # Keep overlapping impressions the colour of the ink, even at the seam.
    np.minimum(rgb, .89, out=rgb)
    rgb *= min(1.,.16+3*f.energy)
