"""A lump of egg pasta squeezed between steel rollers. Each rubbery bass note
cranks the sheet down another notch, then the two ends nod and wind back up.
The first drop engages the cutters, spilling ribbons onto the floor. On the
second pass the feed reverses, flinging the cut ends right back over the machine."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Flat Beat - Radio edit","artist":"Mr. Oizo","bpm":129.04,"seconds":316}
SWATCHES = {"egg":"#ffbc00","edge":"#ff6100","flour":"#fff1a7","roller":"#7293c4","chrome":"#dcf7ff"}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    p=np.flatnonzero(cube.posts)
    top=np.flatnonzero(cube.rails & (y>0))
    base=np.flatnonzero(cube.rails & (y<0))
    corner=np.flatnonzero(cube.corners)
    # Separate physical strands. Each keeps its own spring and its own length.
    run=np.empty(cube.n,np.float32)
    for part in cube.runs:
        run[part]=cube.rng.random()
    flat=np.where(abs(x)<abs(z),x,z)
    return dict(score=Score(),bass=Hero("bass",42,226),p=p,top=top,base=base,corner=corner,
                near=z>.72, right=x>0, diag=cube.diagonals, high=y>0, run=run[p],
                y=y[p], sign=np.sign(x[p]), dough=flat[top],tray=flat[base],back=z<-.72,
                t=0.,click=9.,stamp=9.,slap=9.,feed=0.,gear=0.,start=0,
                note=0,pitch=.5,pressed=0.,roller=0.)


def light(rgb,i,c,v):
    j=np.flatnonzero(v>.012)
    k=i[j]
    w=v[j]
    for m in range(3):
        rgb[k,m]+=w*c[m]


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(bass=Hero("bass",42,226),t=0.,click=9.,stamp=9.,slap=9.,feed=0.,gear=0.,
                 start=0,note=0,pitch=.5,pressed=0.,roller=0.)
    h=a["bass"]
    s=a["score"].follow(f,h)
    e,dt=s.ear,f.dt/s.span
    if s.drop:
        a.update(start=e.beats,t=0.,feed=0.,gear=0.,note=0)
    n=e.beats-a["start"]
    a["t"]+=dt
    t=a["t"]
    act=s.scene%4
    spill=min(1.,max(0.,(11-s.since)/3))
    go=max(s.drive,spill)
    warm=min(1.,.15+s.opened/28) if not s.drops else 1.
    cut=bool(s.drops and (s.storm>.58 or spill or (s.drive>.65 and act%2)))
    reverse=s.drops>=2 and (n//16%2==0)
    a["stamp"]=0. if e.kick or s.drop else a["stamp"]+dt
    a["slap"]=0. if e.snap else a["slap"]+dt
    k,b=a["stamp"],a["slap"]
    a["click"]+=dt
    # Distinguish the vowel opening up within a held bass note from a new kick.
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.13 and a["click"]>.24):
        a["note"]+=1
        a["gear"]+=.46+.5*h.pitch
        a.update(pitch=h.pitch,click=0.)
    a["feed"]+=(a["gear"]-a["feed"])*(1-np.exp(-dt/.13))
    a["pressed"]+=(max(h.level,e.rumble)-a["pressed"])*(1-np.exp(-dt/.09))
    a["roller"]+=dt*(.14+.41*go+.28*h.level)
    crank=a["feed"]+a["roller"]
    digest=a["pressed"]
    bite=np.exp(-a["click"]/.38)
    turn=1 if n//8%2 else -1
    # The dough bulges in the middle, leaving two nips of shining metal.
    j,x=a["top"],a["dough"]
    shift=.27*np.sin(crank*1.7)
    distance=abs(x-shift)
    lump=.10+.17*digest+.11*bite+.09*spill
    steel=abs(distance-lump-.14)
    weight=np.where(a["near"][j],1.,.46*go*(~a["back"][j])*(a["right"][j]==bool(n//8%2))*warm)
    light(rgb,j,c["egg"],(distance<lump)*weight*(.58+.26*digest))
    light(rgb,j,c["roller"],(steel<.085)*weight*.81)
    light(rgb,j,c["chrome"],(abs(distance-lump-.12-.08*np.sin(crank*4))<.042)*weight*.93)
    # Each click of the handle alternates the diagonals inside the two housings.
    j=a["corner"]
    top=a["high"][j]
    near=a["near"][j]
    active=(a["right"][j]==bool(a["note"]%2)) ^ a["diag"][j]
    light(rgb,j,c["roller"],top*near*(~active)*(.10+.12*spill))
    light(rgb,j,c["flour"],top*near*active*(.28+.66*bite))
    light(rgb,j,c["edge"],(~top)*near*(active|cut)*(.26+.51*e.thump)*warm)
    # Two sides of the sheet pass through the rollers. At the drop the cutter
    # divides the sheet lengthwise, every strip bouncing at a different speed.
    j,y,r=a["p"],a["y"],a["run"]
    front=a["near"][j]
    side=a["sign"]
    u=.5+(.57*y if reverse else -.57*y)
    if act==2:
        u=np.where(side>0,1-u,u)
    offset=.18*side*np.sin(crank*.88)
    roll=.13+.22*digest+.12*np.sin(crank*1.8+side*turn)
    if cut:
        end=.56+.22*spill+.21*np.sin(t*(1.6+.41*r)+7*r)+.22*digest
        end+=bite*.16*np.cos(r*5)
        comb=u*(2.2+act*.25)+r*1.42-.72*crank+.17*side*turn
        noodle=(u<end) & (abs(comb-np.rint(comb))<.174+.077*spill)
        rim=abs(u-end)<.057
    else:
        length=.13+.54*(1-abs((crank*.33)%2-1))+.1*act
        end=length+offset+.19*bite
        noodle=(u<end)&(u>roll-.08)&(r<.81)
        rim=abs(u-end)<.068
    weight=np.where(front,1.,go*.46*(side*turn>0)*cut)
    light(rgb,j,c["egg"],noodle*weight*(.50+.31*digest)*warm)
    light(rgb,j,c["edge"],rim*weight*.92)
    light(rgb,j,c["roller"],(abs(u-roll)<.062)*weight*.89)
    light(rgb,j,c["chrome"],(abs(u-roll)<.022)*weight*(.4+.56*bite))
    # A clap drives the scraper down, leaving the upper section bare.
    light(rgb,j,c["flour"],(abs(u-1.37*b)<.085)*front*go*.77)
    # The ends fold into nests below. The kick flattens them from both sides.
    j,v=a["base"],a["tray"]
    q=abs(v)
    curl=abs(np.sin(6.1*v+crank*turn))
    fold=(curl<.39+.19*spill)&(q>.48-.35*digest)
    weight=np.where(a["near"][j],1.,.52*go*(~a["back"][j])*(a["right"][j]!=bool(n//8%2))*warm)
    light(rgb,j,c["edge"],fold*weight*(.23+.55*go))
    light(rgb,j,c["egg"],(abs(q-.74+1.37*k)<.16)*weight*go*.88)
    if spill:
        light(rgb,j,c["flour"],(curl>.84)*weight*spill*.62)
    rgb*=s.light*(.24+.76*min(1.,max(0.,s.togo/8)))
    np.minimum(rgb,.88,out=rgb)
    rgb*=min(1.,.23+3.6*f.energy)
