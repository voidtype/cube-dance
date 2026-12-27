"""Body Snatchers steal the eye of the Gutterpunk gargoyle. On every
snarl it spits a scarlet lump down into a drain that kicks it back.
The break sucks the water uphill. The drop fires the eye itself through
the cornice and the other wall wakes up, red bricks coming unstuck.
Later thefts go under the floor, or leave both faces alive and fighting."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Gutterpunk - Body Snatchers Remix","artist":"Noisia","bpm":128.0,"seconds":353}
SWATCHES = {"rust":"#a70a14","spit":"#ff2011","eye":"#ecffb7","slime":"#9fdc00","granite":"#5f4952"}
KNOBS = {"flood":Knob(1,.55,1.6),"fangs":Knob(1,.4,1.8)}
PADS = {"snatch":Pad("fire","eye"),"reverse":Pad("hold","slime")}


def setup(cube):
    x,y,z=(cube.xyz.astype(np.float32)/1.3).T
    a=np.sign(x)
    front=z>.76
    cornice=cube.rails & (abs(x)<abs(z)) & front
    return dict(score=Score(),hero=Hero("lead",318,1090),x=x,y=y,z=z,side=a,
                roof=np.flatnonzero(cornice & (y>0)), drain=np.flatnonzero(cornice & (y<0)),
                shaft=np.flatnonzero(cube.posts & front), stone=np.flatnonzero(cube.corners & front),
                returns=np.flatnonzero(cube.rails & (abs(x)>abs(z))),
                lace=cube.diagonals, row=(.83-y)*4.2+.25*(z>.93),
                throat=-1, start=0, age=99., hit=9., clap=9., suck=0., spit=[], growl=9.,pitch=.5,
                t=0., surge=0., bass=0., bite=0, target=-1, round=0)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",318,1090), throat=-1,start=0,age=99.,hit=9.,clap=9.,
                 suck=0.,spit=[],growl=9.,pitch=.5,t=0.,surge=0.,bass=0.,bite=0,target=-1,round=0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,round=s.drops,spit=[])
        # Keep the direction of a theft when the DJ cues into the second build.
        if f.track and f.track.phrase:
            v["round"]=max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.18*s.span))
    n=e.beats-v["start"]
    mode=(s.scene+v["round"])%4
    v["t"]+=b
    v["age"]+=b
    v["hit"]=0. if e.kick or s.drop else v["hit"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    if e.snap:
        v["bite"]+=1
    # Between drops a single backbeat occasionally steals it again.
    if s.drop or f.pad["snatch"].pressed or (s.storm>.56 and e.snap and n%16==15 and v["age"]>12):
        v.update(age=0.,target=-v["throat"])
    t,k,cl,age=v["t"],v["hit"],v["clap"],v["age"]
    below=v["round"]%2==0
    travel=2.4 if below else .82
    if age>=travel:
        v["throat"]=v["target"]
    face=v["throat"]
    charge=min(1.,max(0.,(10-s.since)/2))
    go=max(s.drive,charge)
    pair=v["round"]>=3 and (charge>.3 or mode==2)
    v["bass"]+=(min(1.,e.rumble)-v["bass"])*(1-np.exp(-b/.1))
    low=v["bass"]
    v["suck"]+=(float(f.pad["reverse"].held or s.togo<16 or s.calm>6 or n//16%4==2)-v["suck"])*min(1.,b*4)
    reverse=v["suck"]>.5
    v["surge"]+=b*(.29+1.35*low)*(1-2*int(reverse))
    flow=v["surge"]
    v["growl"]+=b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.145 and v["growl"]>.23) or s.drop:
        v.update(growl=0.,pitch=h.pitch)
        v["spit"]=v["spit"][-3:]+[[0.,face,h.pitch,reverse]]
    snarl=max(np.exp(-v["growl"]/.36),h.level*.78)
    jaw=min(.72,(.13+.29*low+.21*snarl)*f.knob["fangs"])
    force=min(1.,(.21+.8*low)*f.knob["flood"])

    def ink(i,mask,tone,level):
        j=np.flatnonzero(mask)
        rgb[i[j]]+=c[tone]*level

    # Gutter at the top. The bass shoves a fresh load into the mouth,
    # leaving ragged air pockets. Hats rattle the broken teeth.
    i=v["roof"]
    d=.82-v["x"][i]*face
    if pair:
        d=np.minimum(d,1.64-d)
    food=(d<(.19+1.12*force)) & (np.sin(9*d+flow*4)>-.38)
    ink(i,food,"rust",.7+.52*go)
    ink(i,abs(d-jaw)<.15,"slime",.5+.44*snarl)
    ink(i,(d<jaw) & (np.cos(23*d+v["bite"])>.38),"eye",.26+.73*e.air)
    # Throat and masonry. On the clap the courses hit one another
    # from opposite ends, dropping the mortar joints a row at a time.
    i=v["shaft"]
    side,y=v["side"][i],v["y"][i]
    down=.5*(1-y)
    mouth=side==face
    course=v["row"][i]+.45*np.exp(-cl/.32)*side
    solid=course-np.floor(course)<.68
    loose=(np.floor(course)+v["bite"])%3!=0
    ink(i,~mouth & solid & loose,"granite",.58+.38*go)
    blink=abs(down-(.5 if mode==3 else .12))<.12+.4*low
    ink(i,~mouth & solid & (blink | (charge>.1)),"spit",.38+.43*go+.26*charge)
    ink(i,mouth & (down<jaw),"rust",.58+.62*force)
    ink(i,mouth & (abs(down-jaw)<.066),"spit",1.)
    if cl<.86:
        split=abs(down-.5) if n//8%2 else .5-abs(down-.5)
        ink(i,abs(split-.82*cl)<.113,"slime",(.98-.72*cl)*(.42+.58*go))
    # The kick opens the drain from the middle, then a second splash
    # climbs back up the walls in time with the broken kick pattern.
    if k<.86:
        ink(i,abs(1-down-k*1.17)<.116,"spit",1.17-k)
    j=v["drain"]
    x=v["x"][j]
    centre=.38*face*np.sin(flow*1.9) if mode!=2 else 0.
    distance=abs(x-centre)
    grate=np.cos(x*16+v['bite']*.9)>.25
    ink(j,grate,"rust",.56+.68*force)
    ink(j,(distance<.12+.39*force) & (np.cos(x*16+v['bite']*.9)<-.51),"slime",.38+.37*go)
    if k<.77:
        ink(j,abs(distance-1.33*k)<.18,"eye",.81-k)
    # Fragments turn down the side runs. Stagger the two storeys.
    r=v["returns"]
    up=v["y"][r]>0
    depth=.8-v["z"][r]
    feeding=(v["side"][r]==face)==up
    chips=np.cos(depth*9+np.where(feeding,4*flow,-5*flow))>.27
    ink(r,chips & feeding & (depth<.38+1.03*force),"rust",.48+.51*go)
    ink(r,chips & ~feeding & (depth<.22+1.25*go),"slime",.26+.44*e.crack+.34*charge)
    if charge>.1:
        ink(r,abs(depth-1.62*(age%1))<.18,"spit",charge)
    # The stolen eye leaves two torn jets in its wake, one for each
    # jaw. A kick interrupts the stream from the empty socket.
    if charge>.05:
        q=v["roof"]
        width=abs(v["x"][q])
        spray=np.sin(width*14-7*flow)
        ink(q, (spray>.05) & (width>.13), "slime",.88*charge)
        ink(q, width<.11+.17*e.thump, "spit",1.14*charge)
        ink(i, (abs(down-.18-.59*(age%1))<.135) & (mouth | pair), "slime",charge)
    # The eye travels either straight across or all the way round via
    # both drains. The stolen face leaks for two bars after the transfer.
    j=v["stone"]
    high=v["y"][j]>0
    near=v["side"][j]==face
    cross=v["lace"][j]
    ink(j,~high & ~cross & (near | (charge>.3)),"rust",.56+.73*e.thump)
    ink(j,high & ~near & ~cross,"spit",.36+.41*e.crack+.29*charge)
    ink(j,high & (near | pair) & ~cross,"slime",.64+.39*low)
    ink(j,~high & cross,"spit",.75*charge+.24*e.thump*(k<.24))
    build=.22+.78*max(0.,min(1.,s.togo/8))
    rgb*=s.light*build*(1-.24*snarl)
    if age<travel:
        for route in (["shaft","drain"] if below else ["roof"]):
            q=v[route]
            pos=(np.where(v["side"][q]==face,1-v["y"][q],5+v["y"][q]) if route=="shaft"
                 else (3 if below else 1)-v["x"][q]*face)
            lag=(age/travel)*(6 if below else 2)+.19-pos
            ink(q,(lag>0)&(lag<1.25),"slime",1.13)
            ink(q,abs(lag)<.31,"eye",1.25)
    else:
        ink(j,high & cross & (near | pair),"eye",s.hero_light*(.76+.48*snarl))
    # A new snarl always gets its own falling (or sucked-up) clot.
    for ball in v["spit"]:
        dt,sign,pitch,back=ball
        ball[0]+=b
        a=.115+dt*dt*(.78+.59*pitch)
        gap=(1-down if back else down)-a
        lane=(side==sign) | pair
        ink(i,lane & (abs(gap)<.099+.04*pitch),"spit",1.28*s.hero_light)
        ink(i,lane & (abs(gap-.055)<.041),"eye",s.hero_light)
    v["spit"]=[a for a in v["spit"] if a[0]<1.13]
    rgb*=min(1.,.14+3*f.energy)
