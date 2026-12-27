"""Rave Weapon. The front posts are the forks of a giant red slingshot.
Each stab seats a green pellet, with a buzz of smaller sparks trapped in
the pouch. Bass pulls the elastic into the room, hats tick along its edges.
At the drop the pellet punches out the far face and the bands whip back.
Splinters come racing back towards the crowd. Later shots split in two,
then the whole fork turns upside down and fires from the ceiling.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Rave Weapon", "artist": "Alex Metric", "bpm": 127.98, "seconds": 348}
SWATCHES = {"rubber": "#ff0625", "groove": "#9b001b", "hot": "#ff665f",
            "shot": "#22ff19", "spark": "#adffae"}
KNOBS = {"tension": Knob(1.,.45,1.6), "calibre": Knob(1.,.45,1.65)}
PADS = {"fire": Pad("fire","shot"), "double": Pad("toggle","rubber")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    i = np.flatnonzero(cube.posts)
    j = np.flatnonzero(cube.rails & (abs(z)>.76))
    k = np.flatnonzero(cube.rails & (abs(z)<=.76))
    m = np.flatnonzero(cube.corners)
    # Distances from the target on the far side to every truss, following
    # the steel. Each returning chip takes a different route at the corner.
    splinters = []
    for start in (0,4,2,6):
        for a,b in ((1,2),(1,4),(4,1)):
            route = []
            end = start
            for turn in (a,b,7 ^ a ^ b):
                idx,t = cube.route(end,end^turn)
                route.append((idx,t))
                end ^= turn
            splinters.append(route)
    return dict(score=Score(), riff=Hero("lead",330,1320), post=i, y=y[i], left=x[i]<0, near=z[i]>0,
                rail=j, x=x[j], top=y[j]>0, front=z[j]>0, grain=g.grain[j],
                side=k,z=z[k], high=y[k]>0, west=x[k]<0, rim=m, up=y[m]>0, right=x[m]>0,
                fore=z[m]>0, cross=cube.diagonals[m], paths=splinters,
                t=0.,hit=9.,slap=9.,age=99.,note=9.,pitch=.5,seat=0.,tug=0.,low=0.,begin=0,
                count=0, ratchet=0., slot=-1,  aim=1.,steps=0)


def put(rgb,i,a,col):
    j = np.flatnonzero(a>.01)
    rgb[i[j]] += a[j,None]*col


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(riff=Hero("lead",330,1320),t=0.,hit=9.,slap=9.,age=99.,note=9.,
                 seat=0.,tug=0.,low=0.,begin=0,count=0,ratchet=0.,slot=-1,aim=1.,steps=0)
    h = v["riff"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v["begin"],v["count"] = e.beats,s.drops
        if f.track and f.track.phrase:
            seq = f.track.phrases
            v["count"] = sum(p.kind=="chorus" and (not k or seq[k-1].kind!="chorus")
                             for k,p in enumerate(seq) if p.time <= (f.track.elapsed or 0)) or s.drops
    v["t"] += b
    v["hit"] = 0. if e.kick or s.drop else v["hit"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["age"] = 0. if s.drop or f.pad["fire"].pressed else v["age"]+b
    t,kick,slap,age = v["t"],v["hit"],v["slap"],v["age"]
    n = e.beats-v["begin"]
    turn,flip = n//8%2,n//16%2
    act = (s.scene+v["count"])%4
    double = f.pad["double"].active or (v["count"]%2==0 and v["count"]>0 and s.storm>.43)
    invert = bool(flip) ^ (v["count"]>=3)
    blast = min(1.,max(0.,9-age))
    go = max(s.drive,blast)
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else kick%1
    slot = int(phase*4)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.12))
    low = v["low"]
    # The bass line takes up the slack between kicks in audible increments.
    if slot!=v["slot"]:
        v["slot"] = slot
        if slot and low>.22:
            v["ratchet"] = min(.87,v["ratchet"]+.20*low)
        elif not slot:
            v["ratchet"] *= .18
    stretch = min(1.,max(0.,1-s.togo/24))
    goal = max(stretch,.12+.53*v["ratchet"]+.22*low)
    v["tug"] += (goal-v["tug"])*(1-np.exp(-b/.10))
    recoil = np.exp(-age/3.5)*np.cos(6.28*age) if age<10 else 0.
    tug = min(1.,v["tug"]*f.knob["tension"])
    # Two heavy collars kick up the forks, then spring back. The snare
    # throws them apart. In the break the band hangs off just one catch.
    i,y = v["post"],v["y"]
    if invert:
        y = -y
    bias = np.where(v["left"],1.,-1.).astype(np.float32)
    jump = .79*np.exp(-kick/.42)*go
    anchor = .53-.77*tug-.52*recoil+jump-.33*go
    if act==2:
        anchor *= bias
    split = (.53 if turn else -.53)*np.exp(-slap/.41)
    gap = abs(y-np.clip(anchor+split*bias,-.68,.68))
    width = .255+.14*low-.16*stretch+.095*blast
    hot = gap<width
    near = v["near"]
    put(rgb,i,hot*near*(.78+.39*go),c["rubber"])
    put(rgb,i,(abs(gap-width)<.061)*near*(.53+.38*go),c["hot"])
    if go>.25:
        rubber = abs(y+(.84-1.66*min(1.,kick*1.76)))
        put(rgb,i,(rubber<.21)*(kick<.68)*go*np.where(near,.89,.52*(bias>0 if flip else bias<0)),c["rubber"])
        put(rgb,i,(abs(y+anchor)<.13)*~near*go*(v["left"]==bool(turn)),c["groove"])
    # Knurled grips and the metal catches. A clap releases a catch on
    # alternating forks, then runs out along the upper crosspiece.
    j = v["rim"]
    sleeve = v["up"]==invert
    catch = v["right"]==bool(n%2)
    put(rgb,j,sleeve*v["fore"]*(v["cross"] | (kick<.24))*(.42+.54*low),c["rubber"])
    put(rgb,j,~sleeve*catch*v["fore"]*(~v["cross"] | (slap<.42))*(.41+.58*e.crack),c["hot"])
    # The edges of the elastic stretch along the depth rails. Hats strike
    # the short engraved marks in the gap behind its stretched end.
    j,z = v["side"],v["z"]
    along = .5-z*.5
    length = .16+.58*tug+.15*recoil
    band = (along<length)&(v["high"]==invert)
    groove = np.cos((25-11*tug)*z+4*tug)>-.34
    put(rgb,j,band*groove*(.51+.39*go),c["rubber"])
    hat = max(0.,1-abs(phase-.5)*5.7)*min(1.,3.4*e.air)
    teeth = (np.cos(33*z+3*turn)>.25)&(v["high"]!=invert)
    put(rgb,j,teeth*hat,c["spark"])
    # The lower rail is the pouch. Teeth are drawn in towards the shot.
    i,x,front = v["rail"],v["x"],v["front"]
    pouch = v["top"]==invert
    v["note"] += b
    if h.note or (h.on and v["note"]>.22 and abs(h.pitch-v["pitch"])>.17):
        v["steps"] += 1
        v["note"],v["pitch"] = 0.,h.pitch
        v["aim"] = (1 if v["steps"]%2 else -1)*(.16+.48*h.pitch)
    v["seat"] += (v["aim"]*(1-stretch)-v["seat"])*(1-np.exp(-b/.067))
    aim = v["seat"]+.27*recoil
    call = max(h.level,np.exp(-v["note"]/.43))
    dist = abs(abs(x)-abs(aim)) if double else abs(x-aim)
    rad = (.15+.104*call)*f.knob["calibre"]
    strip = (dist>rad+.106)&(dist<.84-.39*tug)&pouch&front
    put(rgb,i,strip*(.78+.22*low),c["rubber"])
    backhand = abs(abs(x)-1.61*slap)
    put(rgb,i,(backhand<.236)*~pouch*front*(.49+.49*go),c["hot"])
    if act==3:
        put(rgb,i,(np.cos(15*x+3.1*turn)>.32)*~pouch*front*(.38+.45*low),c["groove"])
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1-.15*h.shine)
    # A bright core and an agitated corona, each new attack reseats it.
    ready = min(1., max(0.,age-1))
    grain = v["grain"]
    fizz = (dist<rad+.14)&(np.sin(grain*63+17*t)>.49)
    core = pouch*front*ready*s.hero_light
    put(rgb,i,((dist<rad)|fizz)*core*(.78+.39*call),c["shot"])
    put(rgb,i,(dist<.48*rad)*core*call,c["spark"])
    if blast>0:
        # Flight along the rails, a hard impact and three successive
        # volleys of broken glass coming back from the impact corners.
        shot = (abs(along-(.12+1.36*age))<.28)&((v["high"]==invert)|double)
        rgb[j[shot]] = c["shot"]
        # The pouch contracts into two bright lips as the pellet leaves.
        lips = (abs(abs(x)-.63*min(1.,age*1.55))<.12)&pouch&front
        put(rgb,i,lips*max(0.,1-age),c["spark"])
        impact = max(0.,1-abs(age-.71)/.76)
        put(rgb,i,(abs(x)<.72)*~front*impact,c["shot"])
        put(rgb,v["rim"],(~v["fore"] | v["cross"])*impact,c["spark"])
        for k,route in enumerate(v["paths"]):
            passed = (age-.48-.13*(k%3)-1.82*(k//4))*(1.07+.14*(k%4))
            if not 0<passed<3.6:
                continue
            leg = min(2,int(passed))
            idx,u = route[leg]
            trail = passed-leg-u
            tail = (trail>-.10)*np.clip(1-trail/.56,0,1)
            rgb[idx[tail>.38]] *= 1-.93*blast
            put(rgb,idx,tail*blast,c["shot"])
            put(rgb,idx,(abs(trail)<.085)*blast,c["spark"])
        # The bands slap past each other on the two front posts.
        pulse = abs(y-(.74*np.sin(3.14*age))*(bias if double else 1.))
        stripe = (pulse<.27)&near
        rgb[v["post"][stripe]] *= 1-.94*blast
        put(rgb,v["post"],stripe*blast,c["shot"])
        put(rgb,i,(abs(x)<.29+.32*abs(recoil))*~pouch*front*blast,c["rubber"])
    rgb *= min(1.,.15+3.5*f.energy)
