"""FISHER's tug of war. Two halves of the ring plant their heels and lean back on the bass.
The singer joins their hands, the whistling kite jerks its string and the clap travels up it.
At the drop the kite hauls both teams right over the top. Next time one gets a head start,
then they turn cartwheels together and finally exchange ends under a pair of kites."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "World, Hold On (FISHER Rework) (feat. Steve Edwards)", "artist": "Bob Sinclar", "bpm": 127.0, "seconds": 333}
SWATCHES = {"sun": "#ffc400", "coral": "#ff4a26", "white": "#fff3dc", "sky": "#1f8dff", "deep": "#0a3cc8"}


def setup(cube):
    x,y,z = (cube.xyz / 1.3).T
    # Each half is eight arm spans from the ground to the apex.
    u = np.arctan2(np.abs(x), -y) * (8 / np.pi)
    rim = np.flatnonzero(np.abs(z) > .79)
    links = np.flatnonzero(np.abs(z) <= .79)
    return dict(score=Score(), singer=Hero("voice",280,850), kite=Hero("lead",925,2080),
                rim=rim, u=u[rim], side=np.sign(x[rim]), front=z[rim]>0,
                fine=(cube.normals[rim,2]>.05) | cube.diagonals[rim],
                links=links, rope=z[links], high=y[links]>0, hand=np.sign(x[links]),
                t=0., kick=9., clap=9., note=9., end=1, tone=.5, tip=6., target=7., low=0.,
                start=0, pull=0., twist=0., tension=0.)


def paint(rgb,i,c,w):
    j=np.flatnonzero(w>.008)
    at=i[j]
    for k in range(3):
        rgb[at,k]+=c[k]*w[j]


def render(f, rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(t=0., kick=9., clap=9., note=9., pull=0., twist=0., start=0, low=0., tension=0., tip=6., target=7., tone=.5, end=1,
                 singer=Hero("voice",280,850), kite=Hero("lead",925,2080))
    h=a["singer"]
    s=a["score"].follow(f,h)
    e,dt=s.ear,f.dt/s.span
    w=a["kite"].hear(f.audio,e,f.dt,s.span)
    if s.drop:
        a.update(start=e.beats,t=0.,twist=0.)
    a["t"]+=dt
    t,n=a["t"],e.beats-a["start"]
    launch=np.clip((10-s.since)/2,0,1)
    go=max(s.drive,launch)
    act=(s.drops+s.scene)%4
    a["kick"]=0. if e.kick or s.drop else a["kick"]+dt
    a["clap"]=0. if e.snap else a["clap"]+dt
    k,b=a["kick"],a["clap"]
    a["note"]+=dt
    if w.note or (w.on and abs(w.pitch-a["tone"])>.16 and a["note"]>.27):
        a.update(tone=w.pitch,note=0.,end=-a["end"])
        a["target"]=8+a["end"]*(3.55-2.9*w.pitch)
    a["tip"]+=(a["target"]-a["tip"])*(1-np.exp(-dt/.19))
    a["tension"]+=(h.level-a["tension"])*(1-np.exp(-dt/.25))
    low=min(1.,max(e.rumble,f.audio.bass))
    a["low"]+=(low-a["low"])*(1-np.exp(-dt/.10))
    bass=a["low"]
    # The two ranks first rock, then pull one another round the corners.
    i,u,side,front=a["rim"],a["u"],a["side"],a["front"]
    if e.kick:
        a["pull"]=1 if n//2%2 else -1
    lean=a["pull"]*(1-np.exp(-k*10))*np.exp(-k*1.8)*go
    a["twist"]+=dt*(.12+.76*go+1.15*launch)*(-1 if n//16%2 else 1)
    if act==0:
        far=u-side*(1.05*lean+.55*np.sin(.8*t))
    elif act==1:
        far=u-a["twist"]-.44*lean*side
    elif act==2:
        far=u-a["twist"]*side-.83*lean
    else:
        far=u-np.where(front,side,-side)*a["twist"]-.5*np.sin(t*1.5+u*1.4)
    if launch:
        # Both teams are lifted, in successive leaps. The second drop is a canon.
        delay=(side<0)*(.72 if s.drops%2==0 else 0.)
        flight=np.maximum(0.,s.since-delay)
        lift=flight*1.45+.24*np.sin(flight*np.pi)
        far=far*(1-launch)+(u-lift*(side if s.drops==3 else 1))*launch
    far+=np.sin(.44*t+u*1.14)*(.31-.25*go)
    slot=np.floor(far+.5)
    d=np.abs(far-slot)
    team=(slot+2*(side>0)+n//8)%4
    rear=np.where(front,1.,.34*go)
    width=.123+.082*bass+.056*go*e.thump+.08*launch
    body=np.clip((width-d)*36+.5,0,1)
    visible=(front & ((go>.3) | (slot%3!=0))) | ((slot+n//8)%5==0) | ((launch>.5) & (slot%2==0))
    strength=rear*visible*(.55+.28*go+.11*launch)
    for j,name in enumerate(("coral","sun","sky","deep")):
        paint(rgb,i,c[name],(team==j)*body*strength)
    grip=(d>width+.04)*a["fine"]*front*((u<1+7*a["tension"]) | (launch>.5))*(d<.41+.1*launch)
    squeeze=np.clip(1.3-np.abs(u-8*(1-min(1.,h.since/s.span)))*.6,0,1)
    paint(rgb,i,c["white"],grip*(.16+.49*a["tension"]+.36*squeeze+.09*launch))
    # The clap snaps each string from bottom to top, the kick yanks its anchor out.
    snap=np.clip(1.5-np.abs(u-11*b)/1.15,0,1)*go
    paint(rgb,i,c["sky"],snap*front*.72)
    j,z=a["links"],a["rope"]
    hitch=np.abs(z-(.72-2.1*k))
    rope=np.abs(z+.36*a["hand"]*np.sin(t*1.57))
    paint(rgb,j,c["coral"],(hitch<.16+.11*e.thump)*go)
    paint(rgb,j,c["deep"],(rope<.05+.18*bass)*(.32+.5*go))
    paint(rgb,j,c["sun"],(np.abs(z+.7-2*b)<.24)*a["high"]*go)
    rgb*=s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*(1-.21*w.shine)
    # A bright diamond and a segmented tail left along the front rim.
    pos=np.where(side>0,u,16-u)
    wind=max(w.shine,np.exp(-a["note"]/.56),launch)
    head=a["tip"]+.38*np.sin(1.1*t)
    dist=abs(pos-head)
    if s.drops>=4 and go>.5:
        dist=np.minimum(dist,abs(pos-16+head))
    flag=(dist<.54+.26*w.level)*front
    tail=(dist<2.5)*(dist>.76)*((dist*2.1)%1<.52)*front
    paint(rgb,i,c["sun"],(flag+tail*.84)*wind*s.hero_light)
    paint(rgb,i,c["white"],(dist<.32)*front*wind*s.hero_light)
    np.minimum(rgb,.92,out=rgb)
    rgb*=min(1.,.15+3*f.energy)
