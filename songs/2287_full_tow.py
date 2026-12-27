"""Need U. Two rear-view mirrors on the front of the rig. A black car with peach
headlamps pulls a cherry car on an orange rope, slack along the ground. A*M*E
takes up a little more of it with every syllable. The kick pulls the road under
them, the bass stretches the brake lights and a clap sends a kink down the rope.
At 100% the red car flies the whole length of the road and nearly bumps the
leader. They climb the posts together, turn in across the lintel, then seesaw
on the bends. On the second drop the road folds over and they dive headfirst."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Need U (100%)", "artist": "Duke Dumont, A*M*E", "bpm": 124.0, "seconds": 233}
SWATCHES = {"cherry":"#ff0035", "strap":"#ff7503", "lamp":"#fff1c2", "brake":"#cf0015"}
KNOBS = {"slack": Knob(1., .35, 1.45), "bumper": Knob(1., .6, 1.5)}
PADS = {"yank": Pad("fire","strap"), "overtake": Pad("toggle","cherry")}


def setup(cube):
    x,y,z = cube.xyz01.T
    roads = []
    for high in (y,1-y):
        # Two lanes, measured in edges, from the far bumper to the centre
        # of the front crossbar. Keep the lacing on its own circuit.
        post = cube.posts & (z>.5)
        cross = cube.rails & (abs(x-.5)<abs(z-.5))
        depth = cube.rails & ~cross
        track = post | (depth & (high<.5)) | (cross & (z>.5) & (high>.5))
        i = np.flatnonzero(track)
        d = np.where(post,1+high,np.where(depth,z,2.5-abs(x-.5)))[i]
        outer = ((abs(x-.5)>.47).astype(int)+(abs(z-.5)>.47)+(abs(high-.5)>.47))>=2
        j = np.flatnonzero((cross & (high<.5)) | (depth & (high>.5)))
        road = np.where(cross, abs(x-.5),1.5-z)[j]
        roads.append((i,d,np.sign(x[i]-.5),outer[i],j,road,z[j],high))
    return dict(score=Score(), voice=Hero("voice",330,980), roads=roads, x=x, z=z,
                corners=np.flatnonzero(cube.corners), diag=cube.diagonals,
                rear=np.flatnonzero(cube.posts & (z<.5)), clock=0., kick=9., snap=9.,
                call=9., yank=99., pitch=.5, start=0, side=1, load=0., turn=0., lap=0, tension=0., pull=.5)


def paint(rgb,i,colour,a):
    k=np.flatnonzero(a>.015)
    rgb[i[k]] += a[k,None]*colour


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",330,980), clock=0., kick=9., snap=9., call=9.,
                 yank=99., start=0, load=0., turn=0., lap=0, tension=0., pull=.5)
    h=v["voice"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["clock"]+=b
    if s.drop:
        v.update(start=e.beats,clock=0.,lap=s.drops)
    if (s.drop or not v["lap"]) and f.track and f.track.phrase:
        seq=f.track.phrases
        v["lap"]=max(s.drops,sum(q.kind=="chorus" and (not k or seq[k-1].kind!="chorus")
                                 for k,q in enumerate(seq) if q.time<=(f.track.elapsed or 0)+.2*s.span))
    v["yank"]=0. if s.drop or f.pad["yank"].pressed else v["yank"]+b
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["call"]+=b
    if h.note:
        v.update(call=0.,pitch=h.pitch,side=-v["side"])
    call=max(np.exp(-v["call"]/.39),h.level*.64)
    v["load"]+=(e.rumble-v["load"])*(1-np.exp(-b/.12))
    low=v["load"]
    v["tension"]+=(call-v["tension"])*(1-np.exp(-b/.21))
    v["pull"]+=(v["pitch"]-v["pull"])*(1-np.exp(-b/.25))
    tension=v["tension"]
    n=e.beats-v["start"]
    flip=bool(v["lap"] and v["lap"]%2==0) ^ bool(f.pad["overtake"].active)
    act=s.scene%4
    i,d,sign,outer,j,road,z,y=v["roads"][int(flip)]
    t,age=v["clock"],v["yank"]
    slam=min(1.,max(0.,(10-age)/2))
    go=max(s.drive,slam)
    bend=np.sin(np.pi*t/(2 if act==2 else 4))
    # On the long chorus, first coupled, then staggered, then
    # pulling each other across the corners, then braking in unison.
    stagger=(.05,.21,.08,.25)[act] * (-1 if n//8%2 else 1)
    kick=np.exp(-v["kick"]/.34)
    lift=.15*tension+.12*kick*go
    centre=1.54+.28*v["pull"]+lift+.09*np.sin(t*.49)
    if go>.45:
        centre+=(.14,.16,.34,.22)[act]*bend+.10*(n//16%2)
    lead=np.clip(centre+sign*stagger*go*bend,1.31,2.31)
    slack=(.26+.21*(1-go)+.20*(1-tension)+.19*(1-low))*f.knob["slack"]
    if not v["lap"] or s.calm>5:
        slack+=.48
    slack+=.35*e.lift
    if age<8:
        pull=min(1.,age/1.65)
        gap=.39+1.39*(1-pull**2)+.12*abs(np.sin(age*5))*pull
        lead=1.98+.17*np.sin(age*2.4)+sign*.15*flip*np.sin(age*3.1)
    else:
        gap=.37+slack*(.76+.20*bend)+.12*sign*go*np.sin(t*.9)
    tail=np.maximum(.12,lead-gap)
    a,diff=lead-d,d-tail
    size=f.knob["bumper"]
    rear=(.115+.14*low+.055*slam)*size
    front=(.16+.035*go)*size
    rope=(a>front)&(diff>rear)
    # Narrow braid at rest, unbroken when pulled. A sharp white
    # kink runs back down its length from the headlamps on each clap.
    braid=outer | (np.cos(37*d+6*t)>.70) | (age<2)
    kink=np.abs(a-.15-1.85*v["snap"])
    paint(rgb,i,c["strap"],rope*braid*(.38+.24*tension+.26*go+.28*slam))
    paint(rgb,i,c["lamp"],(kink<.18)*(a>0)*(diff>-.15)*max(0.,.79-v["snap"]*.72))
    paint(rgb,i,c["cherry"],(abs(diff)<rear)*(.64+.30*low+.21*slam))
    paint(rgb,i,c["lamp"],(abs(diff-rear*.7)<.026)*(.35+.5*kick))
    # Headlights separated from the tail bar by a black body.
    paint(rgb,i,c["brake"],(abs(a-front)<.043)*(.52+.49*go))
    paint(rgb,i,c["strap"],(abs(a)<front)*outer*(.28+.45*call))

    # Oncoming road markings rush out from the middle on every kick.
    u=road if n//8%2==0 else 1.5-road
    v["turn"]+=b*(.26+.83*low)*go
    marks=np.cos(19*u-6*v["turn"])>.53
    near=np.where(z>.8,1.,.49)
    paint(rgb,j,c["strap"],marks*(z>.42)*near*(.14+.55*go+.21*slam))
    wave=np.clip((.29-abs(u-1.96*v["kick"]))*20,0,1)
    paint(rgb,j,c["cherry"],wave*(z>.50)*(.26+.62*go))
    hat=max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,3*e.air)
    paint(rgb,j,c["lamp"],(~marks)*(z<.8)*(z>.48)*hat*.71)
    # Rear lamps spread with the sub. Front reflectors catch the clap.
    r=v["rear"]
    paint(rgb,r,c["brake"],(abs(y[r]-.32)<.13*low)*(.22+.53*go))
    m=v["corners"]
    active=(v["x"][m]>.5) ^ (y[m]>.5) ^ bool(n//2%2)
    face=v["z"][m]>.5
    paint(rgb,m,c["cherry"],active*(face | (age<8))*v["diag"][m]*(.26+.63*go+.21*slam))
    paint(rgb,m,c["strap"],(~active)*face*(~v["diag"][m])*(.51*e.crack+.46*slam)*go)
    rgb*=s.light*(.22+.78*np.clip(s.togo/8,0,1))*(1+.16*slam)
    lamp=(abs(a+front*.66)<.072+.055*tension)
    paint(rgb,i,c["lamp"],lamp*(.58+.49*call)*s.hero_light)
    # The answering syllable travels ahead on the opposite verge.
    paint(rgb,i,c["lamp"],(sign==v["side"])*(abs(a+.26+v["call"]*.8)<.11)*call*s.hero_light)
    rgb*=min(1.,.15+3.8*f.energy)
