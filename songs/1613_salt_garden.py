"""Jungle in a glass. A few rusty grains fizz and throw up hollow green
and copper-blue tubes. Kicks pump bubbles up the stems, the bass spreads
the roots and a clap buds branches sideways. Each sung phrase opens an eye.
At the drop a canopy knots across the roof and grows back down. The next
garden climbs and hangs at once, then the eye goes hunting through the vines."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"1991 ft Alex Hosking - Jungle (Clean Extended)","artist":"","bpm":174.0,"seconds":226}
SWATCHES = {"iron":"#c84b0a","nickel":"#34fc12","copper":"#008aaa",
            "lime":"#c3ff3f","glint":"#ffffef"}
KNOBS = {"tangle":Knob(1,.5,1.55), "iris":Knob(1,.55,1.6)}
PADS = {"bubble":Pad("fire","lime"),"invert":Pad("toggle","nickel")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    i = np.flatnonzero(z>.03)
    x,y,z = x[i],y[i],z[i]
    u = np.where(np.abs(x)<np.abs(z),x,z)
    # Give each strip its own irregular growth line with short offshoots.
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.uniform(-1.,1.)
    lane = lane[i]
    soil = cube.rng.random(len(i)).astype(np.float32)
    front = np.flatnonzero(z>.79)
    a,b = x[front],y[front]
    arch = np.where(np.abs(a)>np.abs(b),np.sign(a)*(2-b),a)
    # A single path up each post and in to the crown, branching into
    # the depth rails near the roof. The rust is confined to its roots.
    stalk = cube.posts[i] | (cube.corners[i] & (y<0))
    top = ~stalk & (y>0)
    dist = np.where(stalk,.5+.5*y,1+.54*(1-np.abs(u)))
    kink = .084*np.sin(13*dist+lane*4)+.045*np.sin(dist*38+x*3+lane)
    return dict(score=Score(),hero=Hero("voice",310,1180),i=i,x=x,y=y,z=z,
                post=stalk,roof=top,bed=~stalk & ~top,u=u,side=np.sign(x),
                lane=lane,soil=soil,joints=cube.corners[i] & (soil<.61),d=dist+kink+.11*lane,
                knots=np.sin(11*u+7*lane)+.52*np.cos(24*u-5*lane),
                wire=front,arch=arch,iris_y=(b>0) | (np.abs(a)>np.abs(b)),ink=np.empty((5,len(i)),np.float32),
                t=0.,growth=0.,fall=0.,bass=0.,kick=9.,snap=9.,note=9.,pitch=.4,
                look=0.,target=0.,pounce=0.,step=0,hand=1,act=0,start=0)


def soft(d,r):
    return np.clip((r-np.abs(d))*18+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,1180),t=0.,growth=0.,fall=0.,bass=0.,
                 kick=9.,snap=9.,note=9.,look=0.,target=0.,pounce=0.,step=0,act=0,start=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    for key in ("t","kick","snap","note"):
        v[key] += dt
    if s.drop:
        v.update(start=e.beats,act=s.drops,fall=0.,growth=1.5)
        if f.track and f.track.phrase:
            parts = f.track.phrases
            v["act"] = sum(q.kind=="chorus" and (j==0 or parts[j-1].kind!="chorus")
                        for j,q in enumerate(parts) if q.time<=(f.track.elapsed or 0)+.2*s.span)
    if e.kick or s.drop or f.pad["bubble"].pressed:
        v["kick"] = 0.
    if e.snap or s.drop:
        v["snap"] = 0.
        v["hand"] *= -1
    n,act = e.beats-v["start"],v["act"]
    t,k,r = v["t"],v["kick"],v["snap"]
    mode = (s.scene+act)%3
    open_up = min(1.,max(0.,(12-s.since)/4))
    go = max(s.drive,open_up)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.16))
    low = v["bass"]
    # Salts dissolve when the drums go away. New growth pushes the
    # highest tip up to the roof of the tank ahead of the first drop.
    level = min(1.42,.34+.021*t+.24*h.held)
    if s.calm>5 and t>24:
        level = .43+.28*h.held
    build = np.clip(1-s.togo/24,0,1)
    level = max(level,1.43*build)
    v["growth"] += (level-v["growth"])*(1-np.exp(-dt/(4 if level>v["growth"] else 8)))
    hanging = bool(act and s.calm<6 and s.togo>10) ^ f.pad["invert"].active
    v["fall"] += ((1. if hanging else 0.)-v["fall"])*(1-np.exp(-dt/1.8))

    # Each note makes the pupil dart towards a new branch. In the
    # breakdown the lid slowly closes, leaving only the green rim.
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.18 and v["note"]>.26) or s.drop:
        v["pitch"],v["note"] = h.pitch,0.
        v["step"] += 1
        hunt = act and (mode==0 or n//16%2 or act>=3)
        v["target"] = (h.pitch-.5)*1.32+(-1 if v["step"]%2 else 1)*(.36 if not hunt else 1.72)
        if s.drop:
            v["target"] = 0.
    v["look"] += (v["target"]-v["look"])*(1-np.exp(-dt/.16))
    x,y,u = v["x"],v["y"],v["u"]
    lane,grain = v["lane"],v["soil"]
    post,roof,bed = v["post"],v["roof"],v["bed"]
    ink = v["ink"]
    ink.fill(0)
    rust,leaf,blue,lime,white = ink
    # The tube wall winds between the strips. Gaps in the wall leave a
    # hollow centre with brighter growing rims on either side.
    sign = v["side"]*(-1 if n//8%2 else 1)
    d = v["d"]
    if act==2 or mode==2:
        fall = v["fall"]*(sign>0)
    else:
        fall = v["fall"]
    height = d*(1-fall)+(1-d)*fall
    crest = v["growth"]+.13*sign+.075*np.sin(t*.77+lane*3)
    grown = np.clip((crest-height)*10,0,1)
    if hanging and s.since<4:
        grown = np.maximum(grown,np.clip((.26+.42*s.since-(1-d))*9,0,1))
    wind = (4.3+mode)*d+.54*lane+.44*np.sin(d*11+sign*2+t*.64)
    vein = np.sin(wind*3+.72*t*sign)
    width = (.34+.17*low+.17*open_up)*f.knob["tangle"]
    body = post*grown*soft(vein,width)
    leaf += body*(.34+.5*go)*(.48+.52*grain)
    blue += post*grown*soft(vein+.78,.205)*(.51+.33*low)
    lime += post*soft(height-crest,.058)*(.48+.44*h.level)
    # Bubbles of gas and a sideways spray of buds.
    bubble = .07+1.39*k
    if k<1.1:
        lime += post*soft(height-bubble,.102)*(.36+.43*go)
        white += post*soft(height-bubble,.041)*(grain>.74)*.59
    bud = .86-.91*min(1.,r*1.5)
    snap = max(0.,1-r)
    leaf += roof*soft(np.abs(u)-bud,.23)*snap
    lime += (v["side"]==v["hand"])*roof*soft(np.abs(u)-bud,.15)*snap
    # A ragged bed of oxidised salt, fissures widening with the sub.
    crack = v["knots"]+.49*np.sin(5*u-1.14*t)
    rust += bed*(crack<-.68+.50*low)*(.35+.51*go)*(.34+.66*grain)
    leaf += bed*soft(crack-.25,.135+.17*low)*(.38+.55*low)
    lime += bed*soft(np.abs(u)-(.14+.7*low),.135)*(.36+.55*go)
    # First impact ties the two stems across the ceiling. New leaves
    # open in their wake. The third canopy goes acidic from the tips in.
    canopy = max(open_up,.77*v["fall"],.52*max(0.,v["growth"]-.63))
    knot = v["knots"]+.67*np.sin(6*u+t*1.32+lane*2)
    leaf += roof*soft(knot,.42+.23*open_up)*canopy
    blue += roof*(knot<-.81)*canopy
    if open_up:
        lime += roof*soft(knot-.84,.47)*open_up
        leaf += post*soft(d-.86+.19*np.sin(s.since*1.6+sign),.14)*open_up
        if act>=3:
            lime += post*soft(vein+.13,.48)*open_up
    # Mineral flecks at the joints keep the stalks separate.
    ink[:,v["joints"]] *= .02
    ink *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*(1-.23*h.shine)
    # The lid has two white crescents, a dark pupil and one glint.
    j = v["wire"]
    voice = max(h.level,np.exp(-v["note"]/.55))
    pupil = v["look"]+.24*np.sin(t*.73)
    gap = v["arch"]-pupil
    size = (.21+.135*voice+.11*open_up)*f.knob["iris"]
    mask = v["iris_y"]
    ink[:,j[mask & (np.abs(gap)<size+.18)]] = 0
    light = s.hero_light*(.47+.53*voice)
    lime[j] += mask*soft(np.abs(gap)-size,.105)*light
    white[j] += mask*soft(np.abs(gap)-.60*size,.22*size)*light
    white[j] += mask*soft(gap+.04,.032)*light
    palette = np.stack([c[name] for name in ("iron","nickel","copper","lime","glint")])
    rgb[v["i"]] = ink.T @ (palette*min(1.,.2+3*f.energy))
