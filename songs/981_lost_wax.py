"""Without. A lost-wax cast of two arms reaching for one another along the lintel.
The fingers melt back to the elbows, leaving ivory drops to run down the two jambs.
The drop splits the clay away from the missing hands. The melody is now a hole with
a pale broken edge. On the second fracture the pieces come away from the feet up,
then tumble in pairs, leaving the empty cast hanging when the drums go."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Without", "artist": "Culprate", "bpm": 120.0, "seconds": 249}
SWATCHES = {"ivory":"#ffdfa2", "kiln":"#cd3016", "clay":"#ff6334", "slip":"#ff9960"}
KNOBS = {"hollow":Knob(1,.48,1.55), "fracture":Knob(1,.15,1.8)}
PADS = {"split":Pad("fire","clay"), "pour":Pad("hold","ivory")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Length measured along each arm, from fingertips to the floor.
    face = np.flatnonzero(z>.76)
    rail = np.flatnonzero((z<=.76)&(z>-.76))
    heel = np.flatnonzero((z<=-.76)&cube.posts)
    u = (abs(x[face])-y[face]+1).astype(np.float32)
    side = np.sign(x[face])
    ridge = ((z[face]>.91).astype(np.float32)-.5)*2
    # Hand-cut ceramic pieces with unequal lengths, one joint in each elbow.
    seams = np.array([0,.34,.64,.98,1.37,1.57,2.04,2.27,2.73,3.03,3.46,4.1],np.float32)
    shard = np.searchsorted(seams,u,side="right")-1
    centre = (seams[:-1]+seams[1:])*.5
    width = np.diff(seams)*.5
    return dict(score=Score(), hero=Hero("lead",315,1090), face=face, side=side, u=u,
                ridge=ridge, seam=centre[shard], width=width[shard], piece=shard.astype(np.float32),
                line=~cube.diagonals[face], rail=rail, along=z[rail], top=np.sign(y[rail]),
                edge=np.sign(x[rail]), heel=heel, back=y[heel], clock=0., bass=0., hand=-1,
                pitch=.4, drop=99., kick=9., snap=9., note=9., start=0, second=False,
                runnels=[], mould=0., latch=0., fall=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",315,1090), drop=99., kick=9., snap=9., note=9., runnels=[],
                 mould=0., start=0, clock=0., second=False, latch=0., bass=0., fall=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    if s.drop or f.pad["split"].pressed:
        v.update(drop=0., start=e.beats, mould=1., runnels=[])
        if s.drop:
            v["second"] = s.drops%2==0
            if f.track and f.track.phrases:
                v["second"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1)>1
    else:
        v["drop"] += b
    d,t = v["drop"],v["clock"]
    count = e.beats-v["start"]
    answer, rotate, act = count//8%2,count//16%2,(count//32+v["second"])%4
    shock = max(0., min(1., (11-d)/3))
    go = max(s.drive,shock)
    firing = d<14 or (s.storm>.57 and s.calm<4 and s.drops>0)
    v["mould"] += (float(firing)-v["mould"])*(1-np.exp(-b/2))
    hard = v["mould"]*(not f.pad["pour"].held)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-b/.16))
    v["fall"] += b*(.24+.78*v["bass"])*go
    v["note"] += b
    if h.note or (h.on and v["note"]>.24 and abs(h.pitch-v["pitch"])>.16):
        v.update(hand=-v["hand"], note=0., pitch=h.pitch)
        if hard<.55:
            v["runnels"] = v["runnels"][-3:]+[[0.,v["hand"],h.pitch]]
    v["latch"] += (v["pitch"]-v["latch"])*(1-np.exp(-b/.085))
    k,snap,low = v["kick"],v["snap"],v["bass"]
    hit = np.exp(-k/.38)
    note = max(np.exp(-v["note"]/.45),h.level*.82)
    heat = min(1.,max(0.,1-s.togo/28))
    power = s.light*(.28+.72*min(1.,max(0.,s.togo/8)))
    # A hand is a stack of parallel rods. Each length retracts separately.
    i,u,hand = v["face"],v["u"],v["side"]
    out,part = v["ridge"],v["piece"]
    chosen = hand==v["hand"]
    drip = .12*np.sin(1.7*t+3*hand+out)
    tip = .16+1.56*heat**1.6 + drip+.11*out+.19*(~chosen)
    elbow = 1.43+.27*low+.33*hit+.17*np.sin(.58*t+hand)
    wax = (u>tip)&(u<elbow)&v["line"]
    lustre = wax*(.47+.22*out+.20*note)*(1-hard)
    for drop in v["runnels"]:
        drop[0] += b
        age,which,p = drop
        gap = 1+(.43+.24*p)*age**2-u+.06*out
        grain = (gap>-.09)&(gap<.39)&(hand==which)&v["line"]
        lustre = np.maximum(lustre,grain*np.clip(1-gap*2,0,1)*(1-hard))
    v["runnels"] = [r for r in v["runnels"] if r[0]<2.65]
    # A negative solo. Each note moves the cavity and lights its two broken lips.
    point = .29+2.18*v["latch"]
    if rotate:
        point = 2.84-point
    p = np.where(chosen,point,2.99-point if answer else point)
    # For the first two beats, tear a single opening from the middle
    # to the elbows before handing the two broken ends back to the lead.
    tear = max(0.,min(1.,(2.6-d)*1.7))
    origin = 3.85 if v["second"] else .05
    p += (origin-p)*tear
    hole = abs(u-p-.065*out)
    radius = (.21+.31*note+tear*(.17+.4*min(1.,d)))*f.knob["hollow"]
    cavity = hole<radius
    lip = (hole>=radius)&(hole<radius+.115+.09*note)
    bitten = (abs(u-tip)<.13)&v["line"]
    accent = np.where(chosen,1.,.34+.45*shock)
    solo = (lip*hard+bitten*(1-hard))*accent*(.56+.78*note+.12*shock)
    # A blow breaks each piece off at a slightly different instant. After
    # the break, clay slips along the two opposing faces of the truss.
    front = 3-u if v["second"] else u
    crack = np.clip((d*2.5-front)*3,0,1)
    angle = (v["fall"]*(1+act*.26)+part*2.4+hand*(.95 if answer else .2))
    shear = .49*np.sin(angle)+.27*out*np.cos(angle*1.3)
    if act==2:
        shear = np.sin(.8*t+hand)*out*.67
    elif act==3:
        shear = np.sin(1.7*t+part*.77)*hand*.75
    tooth = abs((u-v["seam"])/v["width"] - shear*crack*hard*f.knob["fracture"])
    strike = abs(3.-u-3.7*k)<.46
    clap = abs(u-3.65*snap)<.47
    slab = (tooth<.55+.24*low+.14*shock)&(~cavity)
    # Opposite arms shed alternating lumps of clay.
    missing = ((part+answer+np.floor(t*.52)+hand)%5==0)&(shock<.3)
    slab &= ~missing
    ceramic = slab*(.40+.38*go+.24*shock)*(.63+.37*hard)
    ceramic *= np.where(v["line"] | (hard>.5),1.,.18)
    # A hard black joint stays open even when the kiln is at full heat.
    copper = (strike*.86+clap*.64)*go*(~cavity)*(tooth<.87)
    copper += (abs(front-d*2.5)<.54)*.97*(~cavity)
    copper += slab*hard*(.16+.29*low+.32*shock)
    cold = (lustre*(~(cavity & (hard>.5)))+solo)*s.hero_light
    for j in range(3):
        rgb[i,j] = (ceramic*c["kiln"][j]+copper*c["clay"][j])*power + cold*c["ivory"][j]
    # Clay flakes fly back into the depth rails in sync with the bass.
    i,z,up = v["rail"],v["along"],v["top"]
    a = z*up if rotate else z
    shift = (.16+.52*low)*v["edge"]*(1 if answer else -1)
    r = (a-shift)*(1.42+.34*act)+.32*v["fall"]
    chip = abs(r-np.rint(r)) < .076+.052*low+.078*shock
    rear = (.13+.49*go+.21*hard)*chip
    recoil = (abs(z-.79+2.0*(np.where(up>0,snap,k)))<.22)*go
    for j in range(3):
        rgb[i,j] = (rear*c["kiln"][j]+recoil*c["slip"][j]*.66)*power
    i,y = v["heel"],v["back"]
    rgb[i] = ((abs(y+.86-1.95*k)<.27)*go*power*.72)[:,None]*c["clay"]
    rgb *= min(1.,.16+f.energy*3.2)
