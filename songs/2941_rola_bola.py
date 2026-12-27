"""Unsafe. Two white shoes try to stand still on a stack of rola-bolas.
The bass hurls the blue roller from side to side. Kicks compress the stack,
snares tip a yellow board, and the shoes shuffle back into balance.
Five planks spring apart at the first drop. The second tips them in a wave
from bottom to top. On the third the whole tower starts to corkscrew.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Unsafe", "artist": "Apashe, Phace", "bpm": 172.0, "seconds": 249}
SWATCHES = {"tube": "#1454cc", "rim": "#389fff", "board": "#ffcc00", "shoe": "#fbfffd"}
KNOBS = {"wobble": Knob(1., .12, 1.6), "stance": Knob(1., .54, 1.55)}
PADS = {"slip": Pad("fire","tube"), "balance": Pad("hold","board")}
LEVELS = np.arange(5,dtype=np.float32)
RATES = np.array([2.18, 1.66, 1.31, 1.92, 1.12],np.float32)
SIGNS = np.array([-1,1,-1,1,-1],np.float32)


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    post = np.flatnonzero(cube.posts | cube.corners)
    top = np.flatnonzero((z>.68)&(y>.68))
    floor = np.flatnonzero((y<-.68)&(z>.68))
    rail = np.flatnonzero((np.abs(z)<.68)&cube.rails)
    # A plank seen from either side of the truss. Compute both ends, including
    # the crossing point on the inner strip when the board is steeply tilted.
    return dict(score=Score(),bass=Hero("bass",45,246),
                post=post,x=x[post],y=y[post],z=z[post],
                depth=np.where(z[post]>0,1.,.35).astype(np.float32),
                top=top,tx=x[top],tz=z[top],floor=floor,fx=x[floor],fy=y[floor],
                rail=rail,along=z[rail],above=y[rail]>0,right=np.sign(x[rail]),
                t=0.,roll=0.,vel=0.,push=0.,way=1,weight=0.,kick=9.,snap=9.,step=9.,
                act=0,origin=0,which=0,tilt=np.zeros(5,np.float32),omega=np.zeros(5,np.float32),
                up=np.array([1.,0.,0.,0.,0.],np.float32))


def add(rgb,i,col,amount):
    j = np.flatnonzero(amount>.008)
    if j.size:
        rgb[i[j]] += col*amount[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(bass=Hero("bass",45,246), t=0.,roll=0.,vel=0.,push=0.,way=1,
                 weight=0.,kick=9.,snap=9.,step=9.,act=0,origin=0,which=0)
        v["tilt"][:]=v["omega"][:]=0
        v["up"][:]=[1,0,0,0,0]
    h=v["bass"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["t"]+=b
    t=v["t"]
    v["step"]+=b
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap or s.drop else v["snap"]+b
    if s.drop:
        part=s.drops
        if f.track and f.track.phrase:
            ph=f.track.phrases
            part=sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                     for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0))
        v.update(origin=e.beats,act=part,way=1,step=0.,vel=2.8)
        v["up"][:]=1.
        v["omega"][:]=SIGNS*.95
    n=e.beats-v["origin"]
    k,j=v["kick"],v["snap"]
    hit=np.exp(-k/.49)
    crack=np.exp(-j/.47)
    burst=max(0.,min(1.,(10-s.since)*.5))
    go=max(s.drive,burst)
    loud=max(go,.64*s.storm)
    tower=s.since<16 or (s.storm>.56 and s.calm<3)
    act=(v["act"]+s.scene-1)%3 if tower else -1
    mirror=1 if n//8%2 else -1
    balance=f.pad["balance"].held
    # Short bass attacks strike the cylinder. A sustained growl keeps driving
    # the current side until the roller hits a stop and changes direction.
    if h.note or f.pad["slip"].pressed:
        v["way"]*=-1
        v["vel"]=v["way"]*(3.15 if f.pad["slip"].pressed else 1.45+1.13*h.level)
        v["step"]=0.
    v["weight"]+=(max(h.level,e.rumble)-v["weight"])*(1-np.exp(-b/.13))
    low=v["weight"]
    if e.snap:
        v["which"]=(v["which"]+2)%5
        v["omega"][v["which"]]+=v["way"]*1.18
    v["vel"]+=(v["way"]*low*2.1-2.35*v["roll"])*b
    v["vel"]*=np.exp(-b*(4. if balance else 1.65))
    v["roll"]+=v["vel"]*b
    if abs(v["roll"])>.78:
        v["way"]=-np.sign(v["roll"])
        v["roll"]=-.78*v["way"]
        v["vel"]*=-.6
    r=v["roll"]*(.18 if balance else 1.)
    # Five independent angular springs, alternating the axis of balance.
    # Tighten to a single line in the build, fan out on contact.
    tight=min(1.,max(0.,1-s.togo/13))
    want=5 if tower else 1+int(go>.4)+int(s.opened>=8 and go>.58)+int(tight>.36)
    v["up"]+=((LEVELS<want)-v["up"])*(1-np.exp(-b/.85))
    wobble=f.knob["wobble"]*(.06 if balance else 1-.88*tight)
    if act==1:
        sway=np.sin(1.57*s.since-LEVELS*1.42)
    elif act==2:
        sway=np.cos(.9*s.since+LEVELS*1.24)
    else:
        sway=np.sin(t*RATES+LEVELS*2.4)
    target=.18*sway+.22*SIGNS*r+.08*crack*mirror
    v["omega"]+=(target-v["tilt"])*b*11
    v["omega"]*=np.exp(-b*2.9)
    v["tilt"]+=b*v["omega"]
    tilt=.33*np.tanh(v["tilt"]*3.8)*wobble
    stretch=1-.13*hit+.06*np.sin(5*k)*hit
    # Kick rebounds from the bottom. The old top board stays up under the shoes.
    centre=(-.69+.34*LEVELS)*stretch-.086*hit
    if act==1:
        centre+=.11*np.sin(s.since*1.57-1.42*LEVELS)
    cross=np.sin(LEVELS*1.57+(s.since*.72 if act==2 else (n//16%2)*1.57))
    if not tower:
        cross[0]=0.
    # The visible end of each plank cuts across three truss strips at different heights.
    i,x,y,z=v["post"],v["x"],v["y"],v["z"]
    boards=np.zeros_like(y)
    steel=np.zeros_like(y)
    for m in range(5):
        visible=v["up"][m]
        if visible<.04:
            continue
        arm=x*(1-abs(cross[m]))+z*cross[m]
        d=y-centre[m]-tilt[m]*arm
        width=.073+.007*loud+.003*burst
        plank=np.clip((width-np.abs(d))*72,0,1)
        # A bevel glints on alternate boards when they scissor together.
        if m%2:
            plank*=np.where(d>.034,.32,1.)
        tip=(x*mirror>0) == bool(m%2)
        brightness=(.63+.26*loud+.21*burst+.33*crack*tip)*visible
        np.maximum(boards,plank*brightness,out=boards)
        # A blue roller underneath alternating ends, with a dark seam above.
        end=(x*r*SIGNS[m]>.12) | (z<0)
        bush=(np.abs(d+.135)<.033)&end
        np.maximum(steel,bush*visible*(.49+.36*low),out=steel)
    depth=v["depth"]
    add(rgb,i,c["tube"],steel*depth*(boards<.1))
    add(rgb,i,c["board"],boards*depth)
    # Kick jumps two blue end caps on the depth rails. The snare throws
    # a diagonal yellow board back out of the far shoulders.
    i,a,side,up=v["rail"],v["along"],v["right"],v["above"]
    run=np.abs(a-.6+1.36*min(1.,k*1.2))
    add(rgb,i,c["rim"],(~up)*(run<.21+.17*low)*(.26+.54*go))
    recoil=np.abs(a-.51+1.51*j+.19*side*mirror)
    add(rgb,i,c["board"],up*(recoil<.29)*(.47+.49*go))
    if tower:
        add(rgb,i,c["tube"],(np.abs(a-.47*side*np.sin(t))<.19)*(.68+.26*burst))
    rgb*=s.light*(1-.79*tight)

    # The main roller has a revolving highlight and two flanges. Leave a
    # clean silhouette between them even when the lowest board tips into it.
    i,x=v["floor"],v["fx"]
    d=x-r
    radius=.28+.15*low+.055*hit
    edge=np.abs(d)
    rgb[i[edge<radius+.065]]*=.09
    glint=np.abs(d-radius*.61*np.sin(9*r)-.21*(v["fy"]+.9))
    level=s.hero_light*(1-.59*tight)
    add(rgb,i,c["tube"],(edge<radius)*level*(.74+.42*low))
    add(rgb,i,c["rim"],(np.abs(edge-radius)<.049)*level)
    add(rgb,i,c["shoe"],(glint<.045+.063*np.exp(-v["step"]/.36))*level*.91)
    # Shoes counterstep on the lintel. At the drop they hover exactly level
    # while the supports underneath them fly in five different directions.
    i,x=v["top"],v["tx"]
    stance=.32*f.knob["stance"]+.11*crack*(1-burst)
    shift=-.27*r*(1-burst)
    toe=np.abs(np.abs(x-shift)-stance)
    deck=(np.abs(x-shift)<stance+.23)&(v["tz"]<.88)
    add(rgb,i,c["board"],deck*(.48+.36*go)*s.light*(1-.8*tight))
    shoes=toe<.092+.043*hit+.042*burst
    rgb[i[shoes]]*=.09
    add(rgb,i,c["shoe"],shoes*level*(.81+.24*burst))
    rgb*=min(1.,.21+3*f.energy)
