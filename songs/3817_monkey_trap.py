"""Monkey see, monkey do. A paw slips into a clay jar after a yellow prize.
It comes out in a fist and sticks at the neck. Another monkey copies each
grab, a beat late. At the drop all eight are stuck. First they pull together,
then against one another, then drag the jars sideways round the frame."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Monkey See Monkey Do - Original Mix","artist":"Tommy Trash","bpm":128.0,"seconds":401}
SWATCHES = {"clay":"#ff4114","paw":"#ff8859","fur":"#b1380b","banana":"#ffda00","bite":"#fff2ac"}
KNOBS = {"reach":Knob(1.,.5,1.4),"copy lag":Knob(1.,.25,2.)}
PADS = {"snatch":Pad("fire","banana"),"let go":Pad("hold","paw")}
ORDER = np.array([3,7,5,1,2,6,4,0])


def setup(cube):
    x,y,z = cube.xyz.T
    corner = 4*(x>0)+2*(y>0)+(z>0)
    i = np.flatnonzero(cube.corners)
    j = np.flatnonzero(cube.edges)
    # The lip is a square seen face on. The bait is a small round spot
    # inside its diagonals, kept separate from the rim even at full size.
    face = abs(z[i])>1.27
    lip = face & ~cube.diagonals[i]
    gap = np.hypot(abs(x[i])-1.15,abs(y[i])-1.15)
    a = abs(cube.xyz[j]).argmin(1)
    return dict(score=Score(), hero=Hero("lead",600,1230),jars=(i,corner[i],face,lip,gap),
                arms=(j,corner[j],a,1-abs(cube.xyz[j]).min(1),abs(z[j])>1.15),
                start=0,take=0,step=-1,wait=[],clench=np.zeros(8,np.float32),hot=np.zeros(8,np.float32),
                pulse=8.,slap=8.,time=0.,pitch=.5,age=9.,seen=0)


def paint(rgb,idx,amount,colour):
    take = np.flatnonzero(amount>.008)
    if take.size:
        rgb[idx[take]] += amount[take,None].astype(np.float32)*colour


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(wait=[],pulse=9.,slap=9.,step=-1,start=0,take=0,seen=0,age=9.,hero=Hero("lead",600,1230))
        v["hot"][:] = v["clench"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["age"] += b
    if s.drop:
        v.update(start=e.beats,take=s.drops,wait=[],step=-1)
        if f.track and f.track.phrase:
            v["take"] = max(1,sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1))
        v["clench"][:] = 1
        v["hot"][:] = .86
    n = e.beats-v["start"]
    act = (s.scene+v["take"])%4
    side = (n//8)%2
    blast = min(1.,max(0.,(12-s.since)/4))
    drive = max(blast,s.drive)
    go = max(drive,.65*min(1.,2*f.energy)*e.rumble)
    v["pulse"] = 0. if e.kick or s.drop else v["pulse"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    # Each new pitch gets its own monkey. Its neighbour learns the exact
    # gesture, then the neighbour behind it. Short notes make short grabs.
    v["hot"] *= np.exp(-b/.38)
    v["clench"] *= np.exp(-b/.86)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["age"]>.23) or f.pad["snatch"].pressed:
        step = (v["step"]+(1 if not side else -1))%4
        v.update(step=step,age=0.,pitch=h.pitch,seen=v["seen"]+1)
        target = ORDER[step]
        v["wait"].extend([[target,0.,1.],[target^4,f.knob["copy lag"],.82],
                          [target^1,1.5*f.knob["copy lag"],.59]])
    remain = []
    for monkey,lag,force in v["wait"]:
        if lag<=0:
            v["hot"][monkey] = v["clench"][monkey] = force
        else:
            remain.append([monkey,lag-b,force])
    v["wait"] = remain[-24:]
    if h.on:
        v["hot"][ORDER[v["step"]%4]] = max(v["hot"][ORDER[v["step"]%4]],h.level*.72)
    # After the break they start over. In the build all the fists creep
    # in at once, leaving just the pinpricks of banana.
    count = 1+min(3,max(0,n)//6)
    if s.calm>6:
        count = 2
    chorus = v["take"] and s.storm>.66 and go>.5
    if chorus or blast:
        count = 8
    elif go>.5 and n>=24:
        count = 5+int(n//16%2)
    rank = np.arange(8)
    live = np.zeros(8,np.float32)
    live[ORDER] = np.clip(count-rank,0,1)
    live = np.maximum(live,v["hot"]*(rank%2))
    front = rank%2
    upper = (rank//2)%2
    right = rank//4
    team = (right^upper^side) if act in (0,3) else (upper^side)
    heave = max(0.,1-v["pulse"]/.78)**1.7
    jerk = max(0.,1-v["slap"]/.58)
    # Different teams pull on the kick and snare. On the first downbeat
    # all arms straighten. Later the jar follows the fist out of its seat.
    pull = np.where(team,jerk,heave)
    if act==1 and blast:
        pull = np.maximum(heave,.7*pull)
    strain = (pull*.68+.32*e.rumble)*go
    grasp = v["clench"]
    loose = f.pad["let go"].held
    neck = .04+.51*strain+.08*np.sin(2.5*v["time"]+rank)*go
    if not v["take"]:
        neck *= .83
    elif act==2:
        neck += .17*grasp
    neck *= f.knob["reach"]
    fist = neck+.37*np.maximum(0.,1-2*grasp)*(1-.61*go)
    fist = np.maximum(-.02, fist-.27*grasp)
    if loose:
        fist = .8+.08*np.sin(v["time"]*4+rank)
    axis = (right^upper) if act==1 else (upper^side) if act==3 else np.full(8,(act+n//16)%2)
    weight = live*(.56+.44*front)
    dim = .16+.84*max(0.,min(1.,s.togo/8))
    power = s.light*dim
    # Jar rims and the rope cinched round each neck.
    i,m,face,lip,d = v["jars"]
    rim = lip*weight[m]*(.5+.43*go+.2*strain[m])
    wall = (~face & ~f.cube.diagonals[i])*(upper[m]==side)*(.19+.45*blast)*weight[m]*go*front[m]
    paint(rgb,i,rim+wall,c["clay"])
    rope = f.cube.diagonals[i] & ~face & (team[m]==0)
    paint(rgb,i,rope*weight[m]*(.14+.40*heave)*go*front[m],c["fur"])
    # Broad bent forearm, pink knuckles and three yellow fingers.
    j,mj,a,u,outside = v["arms"]
    main = a==axis[mj]
    dist = u-fist[mj]
    length = .30+.26*strain[mj]+.15*grasp[mj]
    coat = (dist>.19)&(dist<length)&main
    elbow = (abs(dist-length)<.06)&main
    paint(rgb,j,coat*weight[mj]*(.57+.45*go),c["fur"])
    paint(rgb,j,elbow*weight[mj]*(.31+.54*e.rumble),c["paw"])
    # The jars drag their tethers into the depth of the cube on bass.
    taut = (a==2)&(abs(u-.17-.48*strain[mj])<.11+.17*e.rumble)
    paint(rgb,j,taut*weight[mj]*go*(.43+.46*pull[mj]),c["clay"])
    clap = (a!=2)&~main&(abs(u-.88+jerk*.74)<.17)
    if jerk: paint(rgb,j,clap*jerk*weight[mj],c["paw"])
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["pulse"]%1
    hat = max(0.,1-abs(phase-.5)*6)*min(1.,3*e.air)
    if hat: paint(rgb,j,(a==2)*(abs(u-.85)<.11)*hat*weight[mj],c["banana"])
    rgb *= power
    # The bait shines through the fist when it closes.
    hot = v["hot"]
    coin = face & f.cube.diagonals[i] & (d < (.067+.06*hot[m]+.03*blast))
    paint(rgb,i,coin*weight[m]*(.68+.34*hot[m])*s.hero_light,c["banana"])
    grip = main & (abs(dist)<.145+.065*hot[mj])
    fingers = (abs(dist)<.11)&(np.cos(dist*72)>.0)&outside
    glow = weight[mj]*(.51+.38*go+.21*hot[mj])*s.hero_light
    paint(rgb,j,grip*~fingers*glow,c["paw"])
    paint(rgb,j,grip*fingers*glow,c["bite"])
    paint(rgb,j,grip*hot[mj]*glow,c["banana"])
    rgb *= min(1.,.22+f.energy*3)
