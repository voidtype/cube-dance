"""Begin By Letting Go. Two small lemon wheels wobble across the front,
held upright by a slate blue hand. A sung syllable gives them a push. The
fingers trail further behind each phrase until the hand stays in one corner
and the rider tears a long gold line straight up the post and across the sky.
Pedals alternate under the bass, kick lifts the road and snare flicks spokes
overhead. On the second release the two wheels split to take opposite roads.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Begin By Letting Go", "artist": "Etherwood", "bpm": 173.0, "seconds": 261}
SWATCHES = {"road":"#1d58c8", "hand":"#659bcf", "lemon":"#fff798",
            "gold":"#ff9709", "spoke":"#a6e7ff"}
KNOBS = {"balance": Knob(1,0,2), "coast": Knob(1,.45,1.7)}
PADS = {"release": Pad("fire","gold"), "tandem": Pad("toggle","lemon")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    # Measure the rider's road continuously across both corner pieces.
    front=np.flatnonzero(z>.78)
    X,Y=x[front],y[front]
    road=np.where(abs(X)>abs(Y), np.sign(X)*(2+Y),np.where(Y<0,X,4-X))
    lane=(z[front]-.94)*1.5
    rails=np.flatnonzero(cube.rails & (abs(x)>abs(z)))
    posts=np.flatnonzero(cube.posts & (z<0))
    return dict(hero=Hero("voice",310,805),score=Score(),front=front,u=road,
                lane=lane,rails=rails,depth=z[rails],top=y[rails]>0,foot=np.sign(x[rails]),
                posts=posts,height=y[posts],side=np.sign(x[posts]),clock=0.,walk=0.,
                surge=0.,ride=0.,age=999.,kick=9.,snap=9.,voice=0.,pin=-1.,
                start=0,turn=1,lap=0,grip=1.,pedal=0.,pitch=.5)


def gap(u,a):
    return (u-a+4)%8-4


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,805),clock=0.,walk=0.,age=999.,
                 ride=0.,kick=9.,snap=9.,surge=0.,voice=0.,start=0,grip=1.,lap=0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["clock"]+=b
    v["age"]+=b
    v["kick"]=0. if e.kick else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    if h.note:
        v.update(surge=.15+.24*h.pitch,voice=1.,pitch=h.pitch)
    v["voice"]=max(.64*h.level,v["voice"]*np.exp(-b/.54))
    push=v["surge"]*(1-np.exp(-b/.28))
    v["surge"]-=push
    vocal=v["voice"]
    t=v["clock"]
    if s.drop or f.pad["release"].pressed:
        # The last wobble stops. The hand stays at the foot of the climb.
        number=v["lap"]+1
        if s.drop and f.track and f.track.phrase:
            marks=f.track.phrases
            number=max(number,sum(p.kind=="chorus" and (j==0 or marks[j-1].kind!="chorus")
                                  for j,p in enumerate(marks) if p.time <= (f.track.elapsed or 0)+.08))
        turn=1 if number%2 else -1
        v.update(age=0.,pin=-turn,turn=turn,ride=1.68,start=e.beats,lap=number)
    a=v["age"]
    free=max(np.clip((17-a)/3,0,1),float(a<270 and s.calm<5 and s.drive>.43))
    v["grip"]+=(1-free-v["grip"])*(1-np.exp(-b/(.16 if free else 2.4)))
    flying=1-v["grip"]
    go=max(flying,s.drive*(.4+.60*min(1.,e.rumble*1.58)))
    bass=min(1.,e.rumble*1.2)
    n=e.beats-v["start"]
    act=n//32%3
    tandem=f.pad["tandem"].active or (v["lap"]>=2 and (a<16 or act!=1))
    v["pedal"]+=b*(.22+.36*bass)
    crank=np.sin(np.pi*v["pedal"])
    if not f.freeze:
        v["walk"]+=(b*(.22+.17*go)+push*.64)*f.knob["coast"]
        speed=(1.,.68,1.27)[act] if a>8 else 1.
        v["ride"]+=((1.02 if a<6 else speed*(.56+.34*bass))*b+push)*f.knob["coast"]
    # Training runs, from the bottom rail a little way up each post.
    path=v["walk"]
    reach=np.clip(s.togo/25,0,1)
    wobble=f.knob["balance"]*(.09*np.sin(t*2.3)+.065*crank)
    rider=(1.54+.38*v["pitch"])*np.sin(path*.72)+wobble
    if s.togo<25 and f.track and f.track.phrase:
        home=-1 if sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                       for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))%2==0 else 1
        rider=rider*reach+home*(1-reach)
    direction=1 if np.cos(path*.72)>0 else -1
    if a<999 and flying>.35:
        direction=-v["turn"]
        rider=v["pin"]+direction*v["ride"]
    u=v["u"]
    face=np.zeros((len(u),3),np.float32)
    # Fingers, with black breaks between them. The palm lingers when
    # the child rides off. Each return of the voice curls the fingers.
    away=min(1.,t/144)
    palm=rider-direction*(.49+.64*away-.28*vocal)
    if flying>.35:
        palm=v["pin"]
    distance=gap(u,palm)
    r=abs(distance+v["lane"]*.38)
    fingers=(r<.56)|((r>.65)&(r<.84))|((r>.95)&(r<1.06+.18*vocal))
    hand=(r<.37) if flying>.35 else fingers
    face+=c["hand"]*(hand*(.46+.22*vocal+.11*e.thump))[:,None]

    # A road flexes under a wheel. Each kick lifts the bend up both
    # front posts. Later one side crests half a turn behind the other.
    k=v["kick"]
    kick=abs(abs(u)-(.71+min(2.35,2.45*k)))
    bend=np.clip((.42-kick)*9,0,1)*max(0.,1-k*.81)
    if n//8%2:
        bend*=np.where(u*direction>0,1.,.36)
    face+=c["spoke"]*(bend*go*.69)[:,None]
    snap=v["snap"]
    fan=abs(abs(gap(u,4))-2.9*min(1.,snap))
    face+=c["hand"]*((fan<.38)*max(0.,1-snap)*go*.96)[:,None]
    high=abs(gap(u,4))<1.5+.47*vocal
    # A dotted trail overhead in the quiet passages, then broad arcs
    # answer the rider, folding around the opposite corner.
    road=abs(gap(u,4+.65*np.sin(path)))
    if flying<.5:
        face+=c["road"]*(high*(np.cos(road*10+t*.55)>.06)*(.32+.24*vocal))[:,None]
    else:
        echo=abs(gap(u,4-rider if act==1 else rider+4))
        face+=c["road"]*((echo<.57+.54*bass)*(.55+.27*bass))[:,None]
    # Alternating pedals on the depth rails. The top rims throw
    # separate silver spokes out of the snare's point of contact.
    i,z,side,sky=v["rails"],v["depth"],v["foot"],v["top"]
    shoe=abs(z-side*.56*crank)
    arc=abs(z+.52*side*crank)
    roll=(shoe<.22+.26*bass)&~sky
    crest=(arc<.12+.13*bass)&sky
    trail=abs(z-1+min(2.5,2.46*snap))<.36
    rgb[i]+=c["road"]*((roll|crest)*(.17+.63*go))[:,None]
    rgb[i]+=c["spoke"]*(trail*sky*max(0.,.72-.49*snap)*go)[:,None]
    rgb[i]+=c["gold"]*((shoe<.16)*~sky*(.26+.61*e.thump)*go)[:,None]
    if flying>.2:
        height=v["height"]-v["side"]*.57*crank
        rgb[v["posts"]]+=c["road"]*((abs(height)<.27+.15*bass)*flying*.56)[:,None]
    fade=s.light*(.27+.73*min(1.,max(0.,s.togo/8)))
    rgb*=fade
    face*=fade
    # The rider. A long unbroken gold stroke replaces the wavering
    # footprints the instant the hand comes away.
    for sign in ((1,-1) if tandem else (1,)):
        d=gap(u,sign*rider)*direction*sign
        width=.115+.081*vocal+.04*go
        wheel=abs(abs(d)-(.235+.035*crank))
        if flying>.01:
            length=(3.6 if a<8 else (2.55,1.85,2.88)[act])*(.72 if tandem else 1.)
            length=min(length,v["ride"])
            wake=np.clip((length+d)*3,0,1)*(d<-.34)
            sheen=np.clip(1+d/length,0,1)
            face+=c["gold"]*(wake*(.4+.56*sheen)*flying*fade)[:,None]
        else:
            track=(d<-.5)&(d>-2.15)&(np.cos(d*13)>.05)
            face+=c["gold"]*(track*.34*fade)[:,None]
        face*=np.clip((abs(d)-.48)*12,0,1)[:,None]
        face+=c["lemon"]*((wheel<width)*(.63+.34*vocal)*s.hero_light)[:,None]
        face+=c["gold"]*((abs(d)<.072)*s.hero_light)[:,None]
    if flying>.6:
        # Keep a small pool of blue at the release point, even against
        # the gold road. The wheels themselves take precedence.
        left=(abs(gap(u,v["pin"]))<.31)&(abs(gap(u,rider))>.56)
        if tandem:
            left &= abs(gap(u,-rider))>.56
        face[left]=c["hand"]*(.78+.19*vocal)*fade
    rgb[v["front"]]+=face
    rgb*=min(1.,.16+3.6*f.energy)
