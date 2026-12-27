"""Redemption. A rusty pan tips towards the audience. The lead scours it in
little loops, leaving clean half-moons that corrode again in the break.
Oil runs down one side over blue gas. The first drop seasons the iron jet black
and cracks an egg into it. It slides downhill, jolted by every note. The second
drop tosses two yolks high, running together and parting on the backbeat."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Redemption","artist":"Wilkinson","bpm":174.0,"seconds":244}
SWATCHES = {"rust":"#fb4807","iron":"#7c9aad","wool":"#bcf6ff","gas":"#064aff",
            "oil":"#20acff","white":"#fff5db","yolk":"#ff7200"}
KNOBS = {"tilt":Knob(1,.3,1.6),"burner":Knob(1,.3,1.55)}
PADS = {"toss":Pad("fire","yolk"),"double":Pad("hold","white")}
N=192
TAU=2*np.pi


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    front=z>.75
    f=np.flatnonzero(front)
    # Angle from the lowest point on the pan, viewed down its tilted axis.
    a=np.arctan2(x[f],-y[f]-.22*(1-z[f]))
    patch=np.sin(14*a+3*np.sin(8*a))+np.sin(29*a+z[f]*5)
    grit=cube.rng.random(len(f)).astype(np.float32)
    floor=np.flatnonzero((y<-.76)&~front)
    handle=np.flatnonzero((y>.75)&~front)
    return dict(score=Score(),hero=Hero("lead",378,1160),face=f,a=a,cell=(a*N/TAU).astype(int)%N,
                patch=patch,grit=grit,lip=(z[f]>.948),flake=patch+.85*grit,
                cells=np.arange(N)*TAU/N,polish=np.zeros(N,np.float32),
                base=floor, jets=np.where(z[floor]<-.76,x[floor],z[floor])*11,
                handle=handle, side=np.sign(x[handle]), along=z[handle],back=z[handle]<-.76,
                posts=np.flatnonzero(cube.posts),y=y,x=x,z=z,clock=0.,brush=0.,
                slip=0.,bounce=0.,salt=9.,snap=9.,fire=9.,way=1,throw=9.,
                start=0,lap=0,weight=0.,note=.4)


def edge(d,r):
    return np.clip((r-abs(d))*17+.5,0,1)


def arc(a,b):
    gap=abs(a-b)
    return np.minimum(gap,TAU-gap)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v["polish"].fill(0.)
        v.update(hero=Hero("lead",378,1160),clock=0.,brush=0.,slip=0.,bounce=0.,salt=9.,
                 snap=9.,fire=9.,throw=9.,way=1,start=0,lap=0,weight=0.,note=.4)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,lap=s.drops,slip=0.,bounce=0.,brush=0.)
        if f.track and f.track.phrase:
            v["lap"]=max(s.drops,sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                                     for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)))
    v["clock"]+=b
    v["weight"]+=(e.rumble-v["weight"])*(1-np.exp(-b/.18))
    t,low=v["clock"],v["weight"]
    act=(s.scene+v["lap"])%4
    n=e.beats-v["start"]
    double=v["lap"]>=2 or f.pad["double"].held
    hot=min(1.,max(0.,(12-s.since)/4))
    go=max(s.drive,hot)
    fried=(s.drops and s.calm<7 and s.togo>28) or f.pad["double"].held
    v["fire"]=0. if e.kick or s.drop else v["fire"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    if e.snap:
        v["way"]*=-1
    v["salt"]+=b
    if h.note or (h.on and abs(h.pitch-v["note"])>.17 and v["salt"]>.28):
        v.update(salt=0.,note=h.pitch)
        v["bounce"]+=.31+.28*h.pitch
    jump=v["bounce"]*(1-np.exp(-b/.105))
    v["bounce"]-=jump
    launch=f.pad["toss"].pressed or (fried and e.snap and n%8>=6 and v["throw"]>3.)
    v["throw"]=0. if launch or (s.drop and double) else v["throw"]+b
    k,r=v["fire"],v["snap"]
    kick=max(0.,1-k)**2
    snap=max(0.,1-r)**2
    face=v["face"]
    pan=np.zeros((len(face),3),np.float32)
    def put(i,key,power):
        if i is face:
            for j in range(3):
                pan[:,j]+=c[key][j]*power
        else:
            rgb[i]+=c[key]*power[:,None]

    # Kick opens the gas jets. Bass pushes the blue skirt up the posts.
    i=v["base"]
    gas=f.knob["burner"]*(.12+.74*go+.14*hot)
    jet=np.sin(v["jets"]+2*t+2.7*kick)
    put(i,"gas",(jet>.55-.32*low)*gas*(.47+.53*kick))
    put(i,"oil",(jet>.79)*gas*kick)
    i=v["posts"]
    y=v["y"][i]
    height=.14+.45*low+.24*kick+.12*v["x"][i]*np.sin(t*1.51)
    flame=np.clip((height-1-y)*16,0,1)
    put(i,"gas",flame*gas*np.where(v["z"][i]>0,1.,.45))
    put(i,"oil",edge(y+1-height,.066)*gas*go)
    # A snare yanks the handle forward from the rim. A line of oil
    # runs from its end before each drop.
    i=v["handle"]
    pull=(v["side"]==v["way"])&~v["back"]
    z=v["along"]
    put(i,"iron",pull*(z>.09-.76*snap)*(.23+.46*go))
    put(i,"wool",pull*edge(z+.74-1.48*min(r,1.),.24)*snap)
    if hot:
        put(i,"gas",~v["back"]*edge(z-.48*np.sin(2.1*t),.47)*hot)

    # A persistent scouring track. A sharp lead attack makes a fresh loop
    # ahead of the wool. Quiet iron loses the sheen from its edges first.
    i,a=v["face"],v["a"]
    pan[:]=rgb[i]
    lip=v["lip"]
    v["brush"]=(v["brush"]+(.16+.46*go)*b+jump)%TAU
    centre=v["brush"]+.46*np.sin(t*3.1)+.26*snap
    clean=v["polish"]
    clean*=np.exp(-b/(7.5 if go>.4 else 1.75))
    if not fried:
        clean[np.cos(v["cells"]-centre)>np.cos(.26+.21*h.level)]=1.
        polished=clean[v["cell"]]
        rock=.6*np.sin(t*.52)*f.knob["tilt"]
        pit=np.cos(a-rock)
        disc=(pit>-.24-.29*low)|(lip&(pit>-.65))
        chips=(v["flake"]>.15+.46*np.sin(t*.53+a))&disc
        metal=disc*(polished>.37)*(lip|(polished>.74))
        put(i,"rust",chips*(1.-polished)*(.45+.41*go+.26*kick))
        put(i,"iron",metal*polished*(.58+.41*go))
        scour=np.cos(a-centre)
        put(i,"wool",(scour>.94+.03*v["grit"])*(.63+.45*h.level))
        put(i,"oil",edge(pit+.56,.12+.29*snap)*(.25+.65*go))
        if s.togo<18:
            run=(18-s.togo)/18
            pour=edge(a-2.9+run*3.04,.36)
            put(i,"yolk",pour*lip*.95)
            pan*=(1-.85*(a>2.9-run*3.04))[:,None]
    else:
        # Oiled black centre, with a blue meniscus. Steam snaps out at
        # opposite ends and the gas comes up behind the airborne egg.
        rim=(np.cos(3*a+.8*t+.7*np.sin(2*a))>.14)&lip
        put(i,"oil",rim*(.42+.4*low))
        put(i,"gas",edge(abs(a)-2.9+min(1.,r)*2.14,.32+.2*go)*min(1.,2*snap+.18))
        if hot:
            close=edge(abs(a)-3.03+min(1.,s.since/2)*2.72,.45)
            put(i,"iron",close*hot)
            put(i,"gas",(np.sin(6*a-t*2)>.47)*hot*.81)
    shade=s.light*min(1.,.19+.81*max(0.,s.togo)/8)
    rgb*=shade
    pan*=shade
    if fried:
        # Gravity slides the white. The yolk is carried a little further
        # by inertia and a new pitched note gives it a separate jolt.
        v["slip"]+=b*(.47+.37*go)+jump
        angle=v["slip"]
        toss=min(1.,v["throw"]/2.6)
        rise=4*toss*(1-toss)
        roll=(.84,1.43,1.89,1.12)[act]*f.knob["tilt"]
        pos=roll*np.sin(angle)+.26*v["way"]*snap
        if n//16%2:
            pos*=abs(np.cos(angle*.5))*1.32
        pos=pos*(1-rise)+np.pi*rise
        if s.since<1.4 and not double:
            pos=2.98*(1-(s.since/1.4)**2)
        for j in range(2 if double else 1):
            at=pos if not j else -pos+.36*np.cos(angle*1.52)
            if double and n//8%2:
                at=pos+j*np.pi
            at=(at+np.pi)%TAU-np.pi
            d=arc(a,at)
            width=(.59 if double else .83)+.16*kick+.12*hot
            white=edge(d,width+.093*v["patch"]+.053*v["grit"])
            yolk_at=(at+.18*np.cos(angle)+(.61*v["note"]-.305)*np.exp(-v["salt"]/.68)+np.pi)%TAU-np.pi
            yolk=edge(arc(a,yolk_at),.27+.09*h.level+.077*hot)
            yolk*=min(1.,s.since*2.6)
            pan*=(1-edge(d,width+.19))[:,None]
            put(i,"white",white*(1-yolk)*(.67+.22*hot+.12*snap)*s.hero_light)
            put(i,"yolk",yolk*1.16*s.hero_light)
    else:
        d=arc(a,(centre+np.pi)%TAU-np.pi)
        put(i,"white",edge(d,.13+.22*np.exp(-v["salt"]/.38))*s.hero_light)
    rgb[face]=pan
    rgb*=min(1.,.16+3.5*f.energy)
