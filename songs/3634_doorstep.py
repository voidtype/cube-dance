"""Lost. The walker staggers along the mustard kerb and keeps coming
back to his square of light. The mint bird sets off from the very same
step and gets lost in three dimensions. Each chirp gives it a wingbeat.
At the drop the street goes out and its entire flight is written in the
air. Next time the flight unspools backwards, looking for the door.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Lost","artist":"Jeff Samuel","bpm":127.0,"seconds":304}
SWATCHES = {"step":"#ffb112","kerb":"#b96300","mint":"#9dffdd",
            "air":"#00dd9e","dusk":"#008272"}
KNOBS = {"stagger":Knob(1,.2,1.8),"wingspan":Knob(1,.45,1.6)}
PADS = {"home":Pad("fire","step"),"recall":Pad("fire","mint")}


def setup(cube):
    x,y,z=(cube.xyz.astype(np.float32)/1.3).T
    # Door at the left foot, then right, then round the back.
    street=np.flatnonzero(y<-.767)
    a,b=x[street],z[street]
    path=(np.arctan2(a,b)*2/np.pi+.5)%4
    sky=np.flatnonzero(y>-.767)
    front=np.flatnonzero((z>.767)&(y>-.767))
    arc=(np.arctan2(x[front],-y[front])*2/np.pi+.5)%4
    arc=np.where(arc>3.5,arc-4,arc)
    outer=(abs(x)+abs(y)+abs(z)-np.minimum(np.minimum(abs(x),abs(y)),abs(z)))>1.84
    legs={}
    for origin in range(8):
        for bit in (1,2,4):
            dest=origin^bit
            if origin&2 or dest&2:
                idx,u=cube.route(origin,dest)
                legs[origin,dest]=(idx,u.astype(np.float32))
    return dict(hero=Hero("lead",315,810),score=Score(),street=street,path=path,
                sky=sky,front=front,arc=arc,outer=outer,diag=cube.diagonals,
                strip=(np.abs(y)*11+x*7.1+z*4.6).astype(np.float32),
                near=np.where(z[sky]>0,1.,.53).astype(np.float32),
                legs=legs,rng=cube.rng,when=np.full(cube.n,-1000.,np.float32),
                road=np.full(len(path),-1000.,np.float32),route=[],clock=0.,start=0,
                walk=0.,heading=1,steps=0,stumble=0.,kick=9.,call=9.,flap=9.,
                perch=1,dest=3,along=0.,lift=0.,pitch=.5,focus=0.,last=9.,
                memory=99.,second=False,low=0.,gust=1)


def add(rgb,i,colour,alpha):
    k=np.flatnonzero(alpha>.006)
    rgb[i[k]]+=colour*alpha[k,None]


def turn(a,n):
    # Once he's left, the bird can see the step but can't land there.
    # A post at the back always sends him back towards the audience.
    old,here=a["perch"],a["dest"]
    options=[j for j in (here^1,here^2,here^4) if (j!=1 or (here==3 and n//8%2)) and (here,j) in a["legs"]]
    if len(options)>1 and old in options:
        options.remove(old)
    if 1 in options and n%8<4:
        there=1
    elif not here&1 and here^1 in options:
        there=here^1
    elif (here^4) in options and here&1 and (n//8%2 or a["pitch"]>.45):
        there=here^4
    else:
        there=int(a["rng"].choice(options))
    a["route"]=(a["route"]+[(old,here)])[-28:]
    a.update(perch=here,dest=there,along=a["along"]-1)


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",315,810),route=[],clock=0.,start=0,walk=0.,heading=1,
                 steps=0,stumble=0.,kick=9.,flap=9.,call=9.,perch=1,dest=3,along=0.,
                 lift=0.,focus=0.,last=9.,memory=99.,second=False,low=0.)
        a["when"].fill(-1000)
        a["road"].fill(-1000)
    h=a["hero"]
    s=a["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    a["clock"]+=b
    clock=a["clock"]
    a["memory"]+=b
    if s.drop or f.pad["recall"].pressed:
        a.update(memory=0.,second=not a["second"] if not s.drop else s.drops%2==0,start=e.beats)
        if s.drop and f.track and f.track.phrase:
            count=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                      for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
            a["second"]=count>1
    n=e.beats-a["start"]
    act=(n//32+int(a["second"]))%3
    age=a["memory"]
    recall=min(1.,max(0.,(12-age)/4))
    go=max(s.drive,recall)
    a["kick"]=0. if e.kick or s.drop else a["kick"]+b
    a["flap"]=0. if e.snap else a["flap"]+b
    if e.snap:
        a["gust"]*=-1
    a["last"]+=b
    if h.note or (h.on and a["last"]>.22 and abs(h.pitch-a["pitch"])>.14):
        a.update(last=0.,pitch=h.pitch,lift=a["lift"]+.12+.15*h.pitch)
    a["low"]+=(e.rumble-a["low"])*(1-np.exp(-b/.12))
    kick,clap,low=a["kick"],a["flap"],a["low"]
    a["call"]+=b
    # Random step lengths, backward lurches and a firm bias towards home
    # after two bars. On the next phrase he tries the other way round.
    if e.kick or (e.beat and kick>.8):
        bias=1 if n//16%2==0 else -1
        if a["steps"]>=6:
            bias=1 if a["walk"]>2 else -1
        elif a["rng"].random()<.29:
            bias*=-1
        a["heading"]=bias
        a["steps"]+=1
        a["stumble"]+=bias*(.29+.38*a["rng"].random())*(.6+.4*go)
    move=a["stumble"]*(1-np.exp(-b/.23))
    a["stumble"]-=move
    a["walk"]+=move
    if not 0<=a["walk"]<4 or f.pad["home"].pressed:
        a.update(walk=0.,call=0.,steps=0,stumble=0.,heading=1)
    # Heel, then toe, then the loaded wobble between kicks.
    p,i=a["path"],a["street"]
    foot=a["walk"]+.095*f.knob["stagger"]*np.sin(5.7*clock)*(low+.22)
    distance=abs(p-foot-4*np.rint((p-foot)*.25))
    door=np.minimum(p,4-p)
    a["road"][distance<.11+.093*low]=clock
    since=clock-a["road"]
    street=1-min(1.,max(0.,(8-age)/3))
    track=np.exp(-since/(2.6+1.9*low))
    curb=(np.sin(37*p+.68*np.sin(2*clock)+1.9*a["outer"][i])>-.17)
    add(rgb,i,c["kerb"],track*(.46+.49*go)*street*(.09+.91*curb))
    add(rgb,i,c["step"],(distance<.13+.125*e.thump)*(.69+.34*low)*street)
    add(rgb,i,c["step"],(abs(door-1.78*kick)<.25)*max(0.,1-kick)*go*street)
    add(rgb,i,c["step"],(door<.14+.23*np.exp(-a["call"]*3))*(.51+.46*e.thump))
    # A beat can carry him a little way even between calls. Every actual
    # chirp adds an impulse. Record passage on each LED, including turns.
    jump=a["lift"]*(1-np.exp(-b/.14))
    a["lift"]-=jump
    pace=(.15+.24*go+.14*low)*(.85,1.25,1.)[act]
    travel=pace*b+jump
    a["along"]+=travel
    # Dive towards the doorstep and pull up short of touching it.
    if a["dest"]==1 and a["along"]>.72:
        a.update(perch=1,dest=3,along=1-a["along"],lift=.32)
    if a["along"]>=1:
        j,d=a["legs"][a["perch"],a["dest"]]
        a["when"][j[d>1-travel-.05]]=clock
        turn(a,n)
    j,d=a["legs"][a["perch"],a["dest"]]
    gap=a["along"]-d
    a["when"][j[(gap>-.04)&(gap<travel+.075)]]=clock
    # The mint scribble has holes where individual wing feathers lift.
    # At the drop expose every recorded leg, even those flown long ago.
    sky=a["sky"]
    old=clock-a["when"][sky]
    plume=np.clip(1-old/(3.4+1.6*go),0,1)*(old>.29)
    feather=np.cos(a["strip"][sky]+clock*2.2)>-.13
    ink=feather | a["outer"][sky] | a["diag"][sky]
    air=a["near"]*(.43+.54*go)
    add(rgb,sky,c["dusk"],plume*air*ink*1.18)
    add(rgb,sky,c["air"],((old>.29)&(old<1.13))*air*(.46+.32*low))
    if recall:
        drawn=(a["when"][sky]>-1)
        reed=(feather | a["outer"][sky]) if not a["second"] else (~feather | ~a["outer"][sky])
        # Leave the first few inches of each filament black behind the beak.
        reed &= old>.25
        add(rgb,sky,c["air"],drawn*reed*a["near"]*recall*.76)
        if a["route"]:
            route=a["route"]
            leg=int(age*1.5)%len(route)
            origin,dest=route[-1-leg] if a["second"] else route[leg]
            r,u=a["legs"][origin,dest]
            pos=(age*1.5)%1
            if a["second"]:
                pos=1-pos
            add(rgb,r,c["mint"],(abs(u-pos)<.24)*recall*.76)
    # The bird's shadow always crosses the front. The clap opens a pair
    # of wings there, hats leave a comb of tips on the offbeat.
    start=f.cube.corner_xyz[a["perch"]]
    end=f.cube.corner_xyz[a["dest"]]
    x,y,z=start+(end-start)*a["along"]
    target=(np.arctan2(x,-y)*2/np.pi+.5)%4
    if target>3.5:
        target-=4
    a["focus"]+=(target-a["focus"])*(1-np.exp(-b/.085))
    front,arc=a["front"],a["arc"]
    span=arc-a["focus"]
    spread=(.14+.65*min(1.,clap*1.8))*f.knob["wingspan"]
    fan=abs(abs(span)-spread)<.17+.08*low
    add(rgb,front,c["air"],fan*max(0.,1-clap)*(.4+.58*go))
    phase=f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else kick%1
    hat=min(1.,e.air*3.5)*max(0.,1-abs(phase-.5)*5)
    add(rgb,front,c["mint"],(abs(span)<.85)*(np.sin(span*34*a["gust"])>.2)*hat*.48)
    rgb*=s.light*(1-.18*h.level)
    voice=max(h.level,np.exp(-a["last"]*4))
    bright=(.58+.53*voice)*s.hero_light
    add(rgb,front,c["air"],(abs(span)<.135+.08*voice)*bright)
    add(rgb,front,c["mint"],(abs(span)<.083)*bright*.55)
    rgb[j[abs(gap)<.185+.08*voice]]*=.16
    add(rgb,j,c["mint"],(abs(gap)<.095+.07*voice)*bright)
    rgb*=min(1.,.17+3*f.energy)*(.25+.75*min(1.,max(0.,s.togo/8)))
