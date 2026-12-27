"""See-Line Woman walks in black silk. A fine gold seam sways from strip to
strip and Nina pulls it straight with each syllable. A scarlet hem brushes the
roof on the fourth step. The drop sets the seam walking and spills a pocket of
silver down the legs. The coins bounce, roll along the footlights and scatter.
The second walk crosses feet, the last one kicks the coins back up into the air."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "See-Line Woman - Mochakk Mix", "artist": "Nina Simone, Mochakk", "bpm": 128.0, "seconds": 288}
SWATCHES = {"gold": "#ffa000", "thread": "#ffe28c", "hem": "#eb0a08",
            "silk": "#920410", "silver": "#cdfaff", "heel": "#ff5100"}
KNOBS = {"stride": Knob(1.,.35,1.6), "bounce": Knob(1.,.45,1.7)}
PADS = {"empty purse": Pad("fire","silver"), "curtsy": Pad("hold","hem")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    i = np.flatnonzero(cube.posts)
    # Front left, front right, back right, back left. The outer two
    # strips of the post are the possible positions of the seam.
    leg = np.where(z[i]>0,(x[i]>0).astype(int),2+(x[i]<0))
    posts = (i,leg.astype(np.int8),.5+.5*y[i],abs(z[i])>1.16,abs(x[i])>1.16)
    edges = []
    for top in (True,False):
        j = np.flatnonzero(~cube.posts & ((y>0)==top) & (z>-.98))
        front = z[j]>.98
        u = np.where(front,x[j]/1.3,z[j]/1.3)
        edges.append((j,u,front,np.sign(x[j]),cube.diagonals[j],abs(y[j])>1.16))
    # Carve separate groups of coins from the same line so that both the
    # weight of each bounce and the pause at the top of the arc are visible.
    return dict(hero=Hero("voice",275,1040),score=Score(),posts=posts,edges=edges,
                legs=[np.flatnonzero(leg==k) for k in range(4)],
                t=0.,walk=0,step=9.,snap=9.,call=9.,kick=9.,spill=99.,start=0,
                leg=0,old=1,drop=0,heel=-1,voice=.5,lift=.1,fold=0.,
                coins=[],purse=0)


def add(rgb,i,tone,light):
    j = np.flatnonzero(light>.015)
    rgb[i[j]] += tone*light[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",275,1040),walk=0,step=9.,snap=9.,call=9.,kick=9.,
                 spill=99.,leg=0,old=1,start=0,drop=0,coins=[],lift=.1,fold=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(drop=s.drops,start=e.beats,walk=0,step=0.,coins=[])
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                            for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    v["t"] += b
    v["step"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.kick:
        v["heel"] *= -1
    v["call"] += b
    if h.note:
        v.update(call=0.,voice=h.pitch)
    spill = s.drop or f.pad["empty purse"].pressed
    v["spill"] = 0. if spill else v["spill"]+b
    rich = max(0.,min(1.,(10-v["spill"])/2))
    go = max(rich,s.drive)
    voice = max(np.exp(-v["call"]/.43),h.level*.8)
    act = (max(0,v["drop"]-1)+s.scene)%3
    # In a quiet room she stands still. On the beat one leg passes the
    # other. Keep a reflection on the near side when she turns the corner.
    if s.drop or (e.beat and s.since>.4):
        v["step"] = 0.
        if go>.36 and (s.drops or n%2==0):
            v["walk"] += 1
            order = ((0,1,2,3),(0,2,1,3),(1,0,1,2,3,0))[act]
            v["old"],v["leg"] = v["leg"],order[(v["walk"]-1)%len(order)]
    step = min(v["step"],1.)
    left = v["leg"] in (0,3)
    t = v["t"]
    bend = f.knob["stride"]*(.34+.66*go)*(1-.84*voice)
    curtsy = f.pad["curtsy"].held
    v["fold"] += (float(curtsy)-v["fold"])*(1-np.exp(-b/.26))
    v["lift"] += (e.rumble-v["lift"])*(1-np.exp(-b/.12))
    low = v["lift"]
    i,leg,y,near,outer = v["posts"]
    front = leg<2
    active = (leg==v["leg"]) | (leg==(0 if left else 1))
    passed = (leg==v["old"]) & ~active
    stride = .5+.5*np.cos(np.pi*(2*step-y))
    # Opaque silk. A brass thread snakes between two parallel strips,
    # leaving interrupted backstitches that draw tight under the voice.
    sway = np.sin(3.4*y-1.33*t+leg*np.float32(2.2))*bend
    stitch = np.clip(.5+np.where(outer,np.float32(1),np.float32(-1))*(sway+.16)*4,0,1)
    seam = near*stitch*active*(y<1-.42*v["fold"])
    shine = np.clip(1-abs(y-v["voice"])/(.115+.095*voice),0,1)
    fade = .21+.79*min(1.,s.togo/8)
    add(rgb,i,c["gold"],seam*(.72+.31*low))
    flecks = np.cos(43*y+4*t+leg)>.15
    add(rgb,i,c["gold"],passed*near*flecks*go*(1-step)*.65)
    # Bass draws a garter up the other stocking. The snare snaps it back.
    height = .23+.49*low+.16*stride-.23*e.crack
    band = abs(y-height)
    garter = (band<.115+.036*go)*~active*(front | ((leg==v["old"]) & outer))
    add(rgb,i,c["hem"],garter*(.21+.76*go))
    add(rgb,i,c["thread"],(band<.043)*garter*go)
    # Fourth step catches the hem on a corner. Snare lifts scarlet folds
    # from the rim and the hats pick out a string of gold tacks.
    j,u,face,side,cross,high = v["edges"][0]
    hem = max(0.,1-(n%4+step)/1.55)
    swing = (.64-.86*step**2)*(-1 if left else 1)
    fabric = abs(u-swing)
    reach = .20+.22*low+.17*hem+.24*v["fold"]
    weight = np.where(face,np.float32(1.),np.float32(.13*go))
    add(rgb,j,c["silk"],(fabric<reach)*weight*(.51+.42*go))
    snap = np.clip((.26-abs(abs(u)-1.63*v["snap"]))*13,0,1)
    add(rgb,j,c["hem"],(.82*snap+.62*hem*(abs(u)>.57))*weight*(.47+.53*go))
    tacks = (np.cos(25*u+5*step)>.24)&high&~cross
    add(rgb,j,c["gold"],tacks*weight*min(1.,.17+2.2*e.air))
    # Heel then toe. The foot slides across the floor, doubled in the
    # last chorus. On the break a single toe taps under the seam.
    a,x,onstage,sign,lace,rim = v["edges"][1]
    k = v["kick"]
    shoe = v["heel"]*(.93-.94*min(1.,k*1.46)**2)
    gap = abs(x-shoe) if act!=2 else abs(abs(x)-abs(shoe))
    sole = np.clip((.30-gap)*21,0,1)*onstage
    add(rgb,a,c["heel"],sole*go*max(0.,1-k))
    add(rgb,a,c["gold"],(abs(x)>.78)*~lace*onstage*(sign==(-1 if left else 1))*(.4+.34*e.thump))
    add(rgb,a,c["hem"],(abs(x)<.22+.29*low)*rim*onstage*(.09+.59*go))
    rgb *= s.light*fade
    # A handful at the drop, loose change in response to the singing.
    if spill or (rich and e.beat) or (h.note and s.storm>.63 and go>.48):
        howmany = 6 if spill else 3 if rich else 1
        for m in range(howmany):
            q = v["purse"]%6
            v["coins"].append([.115*m if spill else -.115*m,q])
            v["purse"] += 1
    v["coins"] = [coin for coin in v["coins"][-11:] if coin[0]<3.25]
    glint = np.zeros_like(y)
    silver = np.zeros_like(x)
    for coin in v["coins"]:
        coin[0] += b
        age,q = coin
        if age<0:
            continue
        which = (0,1,0,2,1,3)[q]
        lag = age/(.74+.065*q)
        if lag<2.3:
            lift = 1-lag**2 if lag<1 else .48*f.knob["bounce"]*max(0.,1-((lag-1.57)/.57)**2)
            if act==2:
                lift = 1-((lag-.725)/.725)**2 if lag<1.45 else .26*max(0.,1-((lag-1.84)/.39)**2)
            width = .051+.018*np.cos(13*age+q)
            idx = v["legs"][which]
            disk = np.clip((width-abs(y[idx]-lift))*43,0,1)
            glint[idx] = np.maximum(glint[idx],disk)
        if lag>(1.45 if act==2 else 1):
            roll = (1 if which in (1,2) else -1)*(1-1.22*(lag-(1.45 if act==2 else 1)))
            coinlight = np.clip((.115-abs(x-roll))*23,0,1)*max(0.,1-(lag-1)*.48)
            np.maximum(silver,coinlight,out=silver)
    add(rgb,i,c["silver"],glint*.82*s.light*fade)
    add(rgb,a,c["silver"],silver*np.where(onstage,.78,.29)*(~lace)*s.light*fade)
    # Her voice pulls the thread tight and sends a bright knot up the seam.
    knot = np.clip((.115-abs(y-.08-v["call"]*1.62))*21,0,1)
    add(rgb,i,c["thread"],active*front*(.8*knot+.53*shine*voice)*s.hero_light)
    rgb *= min(1.,.18+3*f.energy)
