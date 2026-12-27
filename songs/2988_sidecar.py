"""Get On It. A tomato-red motorbike and one ridiculous balancing act.
Each corner puts another cream helmet on the stack. The last runner keeps
missing the footrest until the drop, when the riders stand up and open
their arms all across the ceiling. Piano stabs tip the pyramid into every
bend. Next lap it's a wheelie, then they balance head to head."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Get On It", "artist": "Danny Byrd, Brookes Brothers", "bpm": 174.0, "seconds": 244}
SWATCHES = {"suit": "#ff1b02", "boot": "#cd1500", "lamp": "#ffae00", "lid": "#fff6de"}
KNOBS = {"lean": Knob(1.,0.,1.8), "throttle": Knob(1.,.45,1.9)}
PADS = {"hop on": Pad("fire","lid"), "wheelie": Pad("hold","lamp")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T/1.3
    # One turn in four lengths. Zero is the front left wheel.
    a,b = x/np.maximum(abs(x),abs(z)),z/np.maximum(abs(x),abs(z))
    road = np.where(b>=abs(a),1+a,np.where(a>=abs(b),3-b,np.where(-b>=abs(a),5-a,7+b)))/2
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.uniform(-1,1)
    floor = np.flatnonzero(~cube.posts & (y<0))
    roof = np.flatnonzero(~cube.posts & (y>0))
    i = np.flatnonzero(cube.posts)
    return dict(score=Score(),keys=Hero("stab",380,1250),floor=floor,roof=roof,posts=i,
                road=road[floor], along=road[roof], x=x, z=z, y=y[i], lane=lane,
                side=np.where(x[i]>0,1.,-1.).astype(np.float32), front=z[i]>0,
                diag=cube.diagonals, lap=.15, time=0., bend=0., tip=1., hit=9.,
                kick=9., clap=9., rush=99., size=1., extra=0, crew=1, number=0,
                first=0, low=0., turn=0., reach=0., throw=0.)


def add(rgb,i,tone,light):
    j = np.flatnonzero(light>.008)
    rgb[i[j]] += tone*light[j,None]


def wrap(x):
    return x-4*np.rint(.25*x)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(keys=Hero("stab",380,1250),hit=9.,kick=9.,clap=9.,rush=99.,first=0,
                  crew=1,extra=0,size=1.,number=0,reach=0.,turn=0.,throw=0.,bend=0.)
    h = st["keys"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        st.update(first=e.beats,number=s.drops,lap=.5,rush=0.,crew=5,extra=0,tip=1.)
        if f.track and f.track.phrase:
            st["number"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    st["time"] += dt
    st["rush"] += dt
    st["hit"] += dt
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["clap"] = 0. if e.snap else st["clap"]+dt
    if f.pad["hop on"].pressed:
        st["extra"] = (st["extra"]+1)%5
        st["clap"] = 0.
        st["throw"] = 1.
    if h.note or s.drop:
        st["hit"] = 0.
        st["tip"] *= -1
        st["turn"] += .13+.12*h.pitch
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.16))
    st["throw"] *= np.exp(-dt/1.5)
    t, age, low = st["time"],st["rush"],st["low"]
    go = max(s.drive,min(1.,max(0.,(11-age)/3)))
    n = e.beats-st["first"]
    act = (max(0,st["number"]-1)+n//32)%3
    flip = n//8%2
    fan = max(st["throw"],min(1.,max(0.,(14-age)/4)),s.storm*go if s.drops else 0.)
    k, sn = st["kick"], st["clap"]
    stab = np.exp(-st["hit"]/.42)
    # Burn a little stored momentum on each piano strike.
    push = st["turn"]*(1-np.exp(-dt/.18))
    st["turn"] -= push
    prev = st["lap"]
    st["lap"] = lap = (prev+((.096+.19*go+.23*fan)*dt+push*(.32+.68*go))*f.knob["throttle"])%4
    if s.calm>10:
        st["crew"] = 2
    elif int(prev)!=int(lap):
        st["crew"] = min(4+(fan>.6),st["crew"]+1)
    st["size"] += (min(5,st["crew"]+st["extra"])-st["size"])*(1-np.exp(-dt/.51))
    bend = np.cos(np.pi*lap)+.55*st["tip"]*stab
    st["bend"] += (bend-st["bend"])*(1-np.exp(-dt/.21))
    lean = st["bend"]*f.knob["lean"]
    wheelie = max(float(f.pad["wheelie"].held), fan*(act==1)*(.5+.5*np.cos(t*1.56)))
    # Two separate tyres, forked gold light in front, red streak left by
    # the exhaust. The bass chokes the engine into short bursts.
    i, road = st["floor"], st["road"]
    z,x,l = (st[key][i] for key in ("z","x","lane"))
    d = wrap(road-lap)
    tyre = abs(abs(d)-.19)
    frame = (abs(d)<.19)*(abs(l)<.64)
    exhaust = (d<-.25)&(d>-.53-.62*low)&(np.sin(26*d+4*t)>-.25)
    add(rgb,i,c["boot"],exhaust*(.53+.42*go))
    add(rgb,i,c["suit"],frame*(.53+.42*e.thump))
    add(rgb,i,c["lamp"],(tyre<.068)*(.61+.32*low))
    add(rgb,i,c["lid"],(abs(d-.28)<.07)*(.72+.28*stab))
    # Seen from the road, the front kerb jumps up with the kick.
    # The runner's two feet get closer but never quite reach the machine.
    front = z>.78
    feet = np.sin(5*t)
    run = .76*np.sin(1.57*t)-.2*min(1.,s.togo/12)
    runner = abs(x-run-.15*feet*np.sign(l))<.105
    add(rgb,i,c["lid"],front*runner*(.74-.59*fan))
    skid = abs(x-.54*lean)
    add(rgb,i,c["suit"],(skid<.26+.45*low)*front*(.31+.41*low))
    add(rgb,i,c["lamp"],(abs(skid-1.47*k)<.26)*front*go*max(0.,.89-k))
    # The riders stand on shoulders. Boots, red suits and a hard white
    # helmet per rider. The two banks compress against one another as
    # the motorcycle leans. On the snare they all jump the same pothole.
    i,y,side = st["posts"],st["y"],st["side"]
    front,l = st["front"],st["lane"][i]
    hop = max(0.,1-abs(sn-.32)*3)*(.09+.15*go)
    suspension = .105*np.exp(-k/.38)
    stretch = .27+.084*fan+.04*low
    if act==2:
        stretch += fan*.04*side
    tilt = .043*side*lean+.027*l*lean
    ground = -.76+hop-suspension+.32*wheelie*(side>0)
    row = (y-ground)/(stretch+tilt)
    which = np.floor(row)
    frac = row-which
    active = np.clip((st["size"]-which)*2,0,1)*(which>=0)
    if act==2 and fan>.4:
        frac = np.where(side>0,1-frac,frac)
    weight = np.where(front,1.,np.where((side>0)==bool(flip),.22*go,.06))
    weight *= np.where((side>0)==bool(flip),1.,.55+.45*go)
    suit = (frac>.16)&(frac<.50+.11*low)
    lid = (frac>.65)&(frac<.91)
    add(rgb,i,c["suit"],suit*weight*active*(.52+.33*go+.25*stab))
    add(rgb,i,c["lid"],lid*weight*active*(.71+.14*stab))
    # A big stunt on the first two bars. The outside arms spring up
    # together, then the inside arms follow. Later they go end over end.
    if age<8:
        launch = min(1., age*1.23)
        weight = max(0.,min(1.,(8-age)/2))
        direction = 1 if act==0 else side if act==1 else -1
        arm = y*direction
        tip = -.56+launch*(1.19+.23*l+.19*side*lean+.22*stab)
        elbow = tip-(.4+.5*launch+.19*np.cos(t*3+side))
        sweep = front & (arm<tip+.1) & (arm>elbow)
        rgb[i[sweep]] *= 1-.95*weight
        add(rgb,i,c["suit"],sweep*(arm<tip-.14)*weight*.89)
        add(rgb,i,c["lid"],sweep*(arm>tip-.11)*weight*.81)
    # The stab straightens an entire row of arms. Each successive call
    # throws a glove across to the opposite bank at a new height.
    hand = -.52+1.17*h.pitch+.16*st["tip"]*side
    glove = (abs(y-hand)<.15+.11*fan)&front&(side==st["tip"])
    rgb[i[glove]] *= 1-.84*stab
    add(rgb,i,c["lamp"],glove*(.23*h.level+.86*stab))
    # At the drop the pyramid fans out from the two front shoulders.
    # On later laps it wheels backwards or claps hands in the middle.
    i = st["roof"]
    u,l = st["along"],st["lane"][i]
    near = st["z"][i]>.75
    reach = .08+.23*go+.44*fan+.28*e.crack
    st["reach"] += (reach-st["reach"])*(1-np.exp(-dt/.13))
    sway = .12*lean+.13*l*fan
    pos = .5+(.34 if act==2 else .49)*np.sin(np.pi*lap)
    d = abs(wrap(u-pos-sway))
    if act==1:
        d = abs(wrap(u-1+pos+sway))
    if act==2:
        d = np.minimum(d,abs(wrap(u-1+pos+sway)))
    r = st["reach"]
    weight = np.where(near,1.,.15+.64*fan)
    sleeve = (d<r)&(np.cos(15*d-1.5*l)>.02)
    add(rgb,i,c["suit"],sleeve*weight*(.25+.38*go+.45*fan))
    add(rgb,i,c["lid"],(abs(d-r)<.092)*weight*(.35+.45*fan+.16*stab))
    if age<8:
        # Inverted stunt closes the two gloves across the top bar.
        rail = st["x"][i]
        a = abs(rail) if act!=1 else (rail+1)*.5
        join = .14+.73*abs(np.cos(age*1.24)) if act!=0 else .88-.18*stab
        if act==2:
            join = 1-join
        glove = near & (abs(a-join)<.16)
        rgb[i[glove]] *= .1
        add(rgb,i,c["lid"],glove*.84)
    add(rgb,i,c["lamp"],st["diag"][i]*near*max(0.,1-sn)*(.31+.58*go))
    rgb *= s.light*(.20+.80*min(1.,max(0.,s.togo/8)))*min(1.,.12+3.4*f.energy)
