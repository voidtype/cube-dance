"""Easy. A tangerine jewel on a violet plinth, four nervous fingers and
a bag of sand creeping down from the left. Swap them, hold still, then CLUNK.
The plinth sinks and the stonework starts closing on the thief. The chopped
lead jerks the jewel clear of the jaws. First the lintels come down, then
the side walls close in and finally the whole trap folds diagonally."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Easy - Andy C Remix", "artist":"Mat Zo, Porter Robinson",
        "bpm":174.18, "seconds":317}
SWATCHES = {"jewel":"#ff3d02", "fire":"#ff9d12", "facet":"#fff2ad",
            "sand":"#b78356", "stone":"#5320ed", "edge":"#a978ff"}
KNOBS = {"weight":Knob(1.,.35,1.6), "cut":Knob(1.,.55,1.45)}
PADS = {"steal":Pad("fire","fire"), "crush":Pad("hold","stone")}


def setup(cube):
    x,y,z = cube.xyz.T
    # Signed distance from the plinth, in quarter turns. +2 and -2
    # meet on the lintel opposite the gem.
    front = np.flatnonzero(z>.99)
    u = (np.arctan2(x[front],-y[front])*2/np.pi).astype(np.float32)
    side = np.flatnonzero(cube.rails & (abs(z)<.998))
    return dict(hero=Hero("lead",420,1250),score=Score(),front=front,u=u,
                grain=cube.rng.random(len(u)).astype(np.float32),
                outer=z[front]>1.2,lacing=cube.diagonals[front],
                p=x[front],h=y[front],side=side,z=z[side],top=y[side]>0,
                right=x[side]>0,clock=0.,start=0,door=0.,kick=9.,snap=9.,
                gem=0.,dest=0.,bag=0.,snatch=9.,age=9.,pitch=.5,
                flick=0,bass=0.,step=0,order=0,stolen=False)


def inlay(rgb,i,c,value):
    lit = np.flatnonzero(value>.01)
    if lit.size:
        j = i[lit]
        v = value[lit].astype(np.float32)
        for k in range(3):
            rgb[j,k] += v*c[k]


def wrap(a):
    return a-4*np.rint(a*.25)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(clock=0.,start=0,door=0.,kick=9.,snap=9.,gem=0.,dest=0.,bag=0.,
                 snatch=9.,age=9.,pitch=.5,step=0,order=0,stolen=False,
                 hero=Hero("lead",420,1250))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(order=s.drops,start=e.beats,stolen=True,step=0,bag=1.,dest=-1.05,
                 gem=-.82,age=0.,kick=0.,snap=0.)
        if f.track and f.track.elapsed is not None and f.track.phrase:
            v["order"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                             for k,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.1) or s.drops
    n = e.beats-v["start"]
    v["clock"] += b
    v["age"] += b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["snatch"] = 0. if f.pad["steal"].pressed else v["snatch"]+b
    t,k,q = v["clock"],v["kick"],v["snap"]
    drop = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,drop)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.13))
    bass = v["bass"]
    if s.calm>5 or s.togo<24:
        v["stolen"] = False
    escape = v["stolen"] or v["snatch"]<6
    flip = 1-2*((n//8)%2)
    act = (s.scene+max(v["order"]-1,0))%3
    if e.snap:
        v["flick"] += 1
    # The transfer happens in a fraction of a beat. The fingers freeze
    # on the way out. Only the gem still catches light before the floor gives.
    swap = np.clip((4-s.togo)*2.6,0,1)
    if not escape:
        travel = max(min(.86,(e.beats%96)//4*.04),np.clip(1-s.togo/32,0,1))
        v["bag"] += (travel-v["bag"])*(1-np.exp(-b/.33))
        v["dest"] = -.83*swap
    note = h.note or (h.on and v["age"]>.22 and abs(h.pitch-v["pitch"])>.19)
    if note or f.pad["steal"].pressed:
        v.update(age=0.,pitch=h.pitch,step=v["step"]+1)
        if escape:
            side = 1 if v["step"]%2 else -1
            if act==0:
                v["dest"] = side*(.7+.64*h.pitch)
            elif act==1:
                v["dest"] = (2 if v["step"]%2 else 0)+flip*(h.pitch-.5)*.60
            else:
                v["dest"] = side*(.49+.98*((v["step"]//2)%2))
    # The third getaway slides along the slanting block between calls,
    # and is jolted back into its socket by the next note.
    if escape and act==2 and v["age"]>.24:
        v["dest"] = wrap(v["dest"]+flip*b*(.12+.27*bass))
    v["gem"] = wrap(v["gem"]+wrap(v["dest"]-v["gem"])*(1-np.exp(-b/.077)))
    i,u = v["front"],v["u"]
    x,y = v["p"],v["h"]
    # A weighted plinth. The two levels separate on a kick. The lower
    # ledge falls away after the theft and the inner edge snaps shut.
    recoil = np.exp(-k/.55)
    shake = .27*recoil*np.cos(5*k)
    base = abs(u)
    outside = v["outer"]
    sink = max(0.,1-1.85*s.since) if escape else 1.
    sill = np.where(outside,.49,.36)+shake+.092*bass
    inlay(rgb,i,c["stone"],(base<sill)*sink*(.52+.42*go))
    inlay(rgb,i,c["edge"],(abs(base-sill)<.07)*sink*(.62+.32*e.thump))
    # The stone blocks have thick leading edges and black mortar gaps.
    # A kick forces in one pair and the snare the other. Sub pressure
    # determines how much space the jewel has left.
    press = np.clip(.15+.46*bass*f.knob["weight"]+.34*recoil+.27*drop,0,1)
    v["door"] += (press-v["door"])*(1-np.exp(-b/.085))
    crush = max(v["door"],float(f.pad["crush"].held))
    chop = np.exp(-q/.53)
    if act==0:
        a,d = y,x
    elif act==1:
        a,d = x,-y
    else:
        a,d = .69*(x+y*flip),.69*(y-x*flip)
    which = np.sign(a)
    if n//16%2:
        which *= np.sign(d)
    stop = .82-.89*crush+.24*which*flip*(1-drop)
    against = .96-.89*chop-.13*bass
    gap = np.where(abs(a)<abs(d),abs(a)-stop,abs(d)-against)
    moving = (abs(a)<abs(d)) | (q<1.2)
    if not escape:
        # Only a suggestion of the jaws above the idol.
        gap = abs(x)-.64+.51*chop+.18*bass
        moving = (y>.75) | ((abs(x)>1.) & (y>.09) & (y<.32+.61*crush))
    gap += .075*outside
    depth = .38+.27*go+.13*drop
    slab = (gap>0)&(gap<depth)&moving
    lip = (abs(gap)<.094)&moving
    stone = (.36+.41*go+.23*drop)*(1-.5*v["lacing"])
    inlay(rgb,i,c["stone"],slab*stone)
    inlay(rgb,i,c["edge"],lip*(.54+.34*go))
    # Back teeth follow the motion in depth. The two sets mesh,
    # passing the shock from one side of the truss to the other.
    j,z = v["side"],v["z"]
    run = v["top"] ^ (v["right"] if act==2 else bool(act))
    mark = np.where(run,1.1-1.78*min(1,q),.83-1.42*min(1,k))
    offset = z-mark
    teeth = np.cos(10*offset+np.where(v["right"],0.,np.pi))>.14
    relief = (abs(offset)<.54+.26*drop)
    inlay(rgb,j,c["stone"],teeth*relief*(.42+.53*go))
    inlay(rgb,j,c["edge"],(abs(offset)<.105)*(.46+.4*go))
    if drop:
        inlay(rgb,j,c["fire"],(abs(z+.57*np.cos(s.since*1.57))<.32)*drop)
    # Bag and fingers. A rough hessian collar above a rounded lump.
    if not escape or s.since<1.25:
        bag = (-1.44+.96*v["bag"])*(1-swap) if not escape else 0.
        grain = v["grain"]
        r = u-bag
        cloth = (abs(r)<.17+.042*grain) | ((r<-.21)&(r>-.26))
        inlay(rgb,i,c["sand"],cloth*(.33+.56*grain)*(.5+.5*sink))
        for finger in range(4):
            bent = .069*np.sin(2.48*t+finger*1.7)+.27*chop
            finger_at = 1.5-.194*finger-.47*v["bag"]+bent+.51*swap
            inlay(rgb,i,c["sand"],(abs(u-finger_at)<.038)*(.63+.31*go))
    # Once the counterweight lands, a fracture runs out from the
    # plinth. On the first clap it forks into the lower corners.
    if s.since<3:
        fracture = abs(base-.92*min(1,s.since/.88))
        edge = np.clip((.15-fracture)*16,0,1)*max(0.,1-s.since/3)
        inlay(rgb,i,c["fire"],edge*(.54+.45*outside))
    rgb *= s.light*(.19+.81*np.clip(s.togo/8,0,1))
    # A dark moat round the diamond. Its orange crown and pointed
    # yellow table tip to a new angle on each clear attack.
    flare = max(np.exp(-v["age"]/.39),.7*h.level)
    size = (.194+.056*flare+.059*bass+.036*drop)*f.knob["cut"]
    delta = wrap(u-v["gem"])
    r = delta/size
    wide = np.where(outside,1.,.73)
    gem = abs(r)<wide
    veil = i[abs(r)<1.30]
    rgb[veil] *= .1
    angle = .56*np.sin(t*.92+2.1*v["step"])+.17*e.thump
    facet = abs(r-angle)<.13+.17*flare
    bright = (.77+.29*flare)*max(.36,s.hero_light)
    inlay(rgb,i,c["jewel"],gem*bright)
    inlay(rgb,i,c["fire"],gem*(abs(r)<.57)*bright*(.46+.46*flare))
    inlay(rgb,i,c["facet"],gem*facet*bright*(.32+.65*flare))
    rgb *= min(1.,.22+3.6*f.energy)
