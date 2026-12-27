"""Beg outside the gate. Each plea pays out a few links of chain. The
drawbridge cracks open and a blade of torchlight shows above the boards.
Three false releases in the build. Then the oak falls flat, the hinges
kick back and fire walks out along the boards. Next the two halves fall
separately. Last time the flames climb the chains back into the castle."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Beg - Hot Since 82 Future Mix","artist":"Yousef, Hot Since 82","bpm":122.0,"seconds":410}
SWATCHES = {"oak":"#a4260d","coal":"#e50701","torch":"#ff5803","iron":"#fb9973","hot":"#ffdbab"}
KNOBS = {"slack":Knob(1,.3,1.7),"stride":Knob(1,.5,1.75)}
PADS = {"beg":Pad("fire","hot"),"release":Pad("hold","torch")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    # For each of the two leaves project the free end of a rigid board
    # onto the post (height) and the runway (depth). The hinge never moves.
    posts=np.flatnonzero(cube.posts & (z>0))
    deck=np.flatnonzero(cube.rails & (y<0) & (np.abs(z)<.76))
    head=np.flatnonzero(cube.rails & (y>0) & (z>.76))
    sill=np.flatnonzero(cube.rails & (y<0) & (z>.76))
    sides=np.flatnonzero(cube.rails & (y>0) & (np.abs(z)<.76))
    pins=np.flatnonzero(cube.corners & (z>0))
    return dict(hero=Hero("voice",315,825),score=Score(), x=x,y=y,z=z,
                post=posts,deck=deck,head=head,sill=sill,pins=pins,sides=sides,
                rail=np.abs(x[posts])>.92, diag=cube.diagonals, tall=.5+.5*y[posts],
                run=.5-.5*z[deck], tick=0., fly=0., ask=0., pull=0., flip=1, kick=9.,
                clap=9., step=0., target=0., low=0., drop=0, start=0,
                fall=np.zeros(2), speed=np.zeros(2), echo=np.zeros(2), clicks=0)


def draw(rgb,i,c,p):
    j=np.flatnonzero(p>.01)
    rgb[i[j]]+=c*p[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if f.discontinuity:
        v.update(ask=0.,pull=0.,kick=9.,clap=9.,step=0.,target=0.,start=0,drop=0,clicks=0)
        for a in ("fall","speed","echo"):
            v[a][:]=0
    if s.drop:
        v.update(drop=s.drops,start=e.beats,pull=0.,clicks=0)
        if f.track and f.track.phrase:
            v["drop"]=max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                      for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.15))
    n=e.beats-v["start"]
    scene=(s.scene+max(0,v["drop"]-1))%5
    mirror=1-2*(n//8%2)
    twin=n//16%2
    v["tick"]+=b
    now=v["tick"]
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    k,q=v["kick"],v["clap"]
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.085))
    low=v["low"]
    if h.note or f.pad["beg"].pressed:
        v["ask"]=1.
        v["pull"]=min(.69,v["pull"]+.09+.13*h.pitch)
        v["flip"]*=-1
        v["clicks"]+=1
    v["ask"]*=np.exp(-b/.47)
    if e.beat and h.since>s.span*.45:
        v["pull"]=max(0.,v["pull"]-.13)
    v["pull"]*=np.exp(-b/7)
    ask=max(v["ask"],.52*h.level)
    flare=min(1.,max(0.,(11-s.since)/3))
    go=max(s.drive,flare)
    # The winch takes up a link on every kick. On the floor below,
    # each low pulse advances the line of torches by a different distance.
    if e.kick:
        v["target"]+=.5 if twin else 1.
    v["step"]+=(v["target"]-v["step"])*(1-np.exp(-b/.13))
    v["fly"]+=b*f.knob["stride"]*(.21+.48*low+.56*e.thump)
    # Three attempts at getting in, closer each time. On release let
    # gravity accelerate each leaf, then give it one short rebound.
    strain=0.
    if 0<s.togo<24:
        strain=(.36+.17*int((24-s.togo)//8))*(1-s.togo%8/8)**2
    down=(s.drops and s.storm>.56 and s.togo>16) or flare>0 or f.pad["release"].held
    v["echo"]*=np.exp(-b/.55)
    if s.drop:
        v["fall"][:]=.12
        v["speed"][:]=.25
    for j in range(2):
        freed=down and (v["drop"]!=2 or s.since>.56*j or f.pad["release"].held)
        a=v["fall"][j]
        if freed:
            v["speed"][j]+=b*(1.65+2.65*np.sin(a*1.57))
            a+=v["speed"][j]*b
            if a>=1:
                if v["speed"][j]>.9:
                    v["echo"][j]=1.
                v["speed"][j]=-.18*v["speed"][j] if v["speed"][j]>.6 else 0.
                a=1.
        else:
            want=min(.85,.11+max(strain,v["pull"]*f.knob["slack"]))
            v["speed"][j]=0.
            a+=(want-a)*(1-np.exp(-b/(.2 if want>a else .66)))
        v["fall"][j]=a

    # The oak is strapped with iron. As the top edge falls, its place
    # on the upright becomes a travelling strip of orange light.
    i=v["post"]
    y=v["tall"]
    hand=np.sign(v["x"][i])
    half=(hand>0).astype(int)
    height=np.cos(v["fall"]*np.pi/2)[half]
    links=(y*8+v["step"]*.5+1.4*height+.27*low)%1
    wood=(y<height)&(~v["rail"])&((y*5)%1>.38)
    draw(rgb,i,c["oak"],wood*(.69+.31*low))
    running=down and s.since<2
    draw(rgb,i,c["iron"],v["rail"]*(links<(.74 if running else .28 if down else .37))*(.28+.47*go+.19*ask))
    edge=np.abs(y-height)
    draw(rgb,i,c["torch"],(edge<.08+.16*ask)*(.65+.35*ask))
    draw(rgb,i,c["hot"],(edge<.055)*max(ask,flare))
    # After impact, climbing fire alternates with twin falling embers.
    if down:
        path=y if scene in (2,4) else 1-y
        if flare:
            path=y if v["drop"]==3 else 1-y
        if twin and not flare:
            path=np.where(hand==mirror,path,1-path)
        d=(path-v["fly"]*.68+hand*.23*(1-flare))%1
        if s.since<1.1:
            d=(height-y+.29)%1
        tongues=(d<.18+.21*low)
        draw(rgb,i,c["coal"],tongues*(.75+.23*e.thump))
        draw(rgb,i,c["torch"],(d<.092)*(.76+.28*ask))
        if flare:
            draw(rgb,i,c["hot"],(d<.051)*flare)
    # Bass pushes apart the split sill. Every kick strikes both hinge
    # pins, sending two shoes towards the centre and back.
    i=v["sill"]
    x=v["x"][i]
    dist=np.abs(x) if scene!=3 else np.abs(x+.23*mirror)
    gap=np.abs(dist-(.15+.58*low))
    draw(rgb,i,c["coal"],(gap<.16+.12*go)*(.7+.28*low))
    shoe=np.abs(dist-.84+1.63*min(.52,k))
    draw(rgb,i,c["torch"],(shoe<.23)*max(0.,1-k)*(.43+.69*go))
    i=v["pins"]
    top=v["y"][i]>0
    echo=v["echo"][(v["x"][i]>0).astype(int)]
    draw(rgb,i,c["coal"],(~top)*v["diag"][i]*(.48+.48*low)*((v["x"][i]*mirror>0)|down))
    draw(rgb,i,c["iron"],(~top)*(~v["diag"][i])*np.maximum(echo,e.thump)*go)
    draw(rgb,i,c["torch"],top*v["diag"][i]*(.9*e.crack+.16*ask)*(1-flare))
    # Floor boards, seen in perspective. A torch steps onto alternating
    # boards, then the two lines pass one another along the sides.
    i=v["deck"]
    hand=np.sign(v["x"][i])
    reach=np.sin(v["fall"]*np.pi/2)[(hand>0).astype(int)]
    d=v["run"]
    planks=(d<reach)&((d*8)%1>.28)
    draw(rgb,i,c["oak"],planks*(.36+.57*go))
    draw(rgb,i,c["hot"],(np.abs(d-reach)<.075)*(.46+.54*flare))
    if down:
        step=(d*2+v["fly"]*(hand if scene%2 else mirror)+hand*.23)%1
        draw(rgb,i,c["torch"],(step<.43)*planks)
    # The fallen bridge makes a single U of fire. At impact it is
    # outlined in full. The feet then cross it in alternating pairs.
    if down:
        i=v["sill"]
        beat=(v["x"][i]*1.54+v["fly"]*mirror)%1
        walk=np.maximum((beat<.38)*(.4+.5*low),max(v["echo"]))
        draw(rgb,i,c["torch"],walk)
        draw(rgb,i,c["hot"],(beat<.17)*flare)
        i=v["deck"]
        draw(rgb,i,c["torch"],(d<reach)*flare*(.40+.58*max(v["echo"])))
    # Clap snaps the latch sideways. Hats wink on the teeth of the winch.
    i=v["sides"]
    z=v["z"][i]
    phase=f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else now%1
    hat=max(0.,1-abs(phase-.5)*5)*min(1.,e.air*3)
    draw(rgb,i,c["iron"],((z*4+v["step"])%1<.28)*hat)
    draw(rgb,i,c["coal"],(np.abs(z-.75+2.5*q)<.28)*go)
    i=v["head"]
    x=v["x"][i]
    latch=np.abs(x*mirror-.78+2.65*q)
    draw(rgb,i,c["iron"],(latch<.34)*max(0.,1-q)*(.48+.56*go))
    if down:
        rgb[v["head"]]*=.38
    rgb*=s.light*(.12+.88*min(1.,s.togo/8))*(1+.34*flare)
    # Each request opens a new slit in the gate, one hand's width wider.
    place=(-.59,-.22,.22,.59)[(v["clicks"]+twin)%4]
    glint=np.abs(x-place)
    draw(rgb,i,c["torch"],(glint<.22+.32*h.level)*(.22+.78*ask)*s.hero_light)
    draw(rgb,i,c["hot"],(glint<.13)*ask*s.hero_light)
    rgb*=min(1.,.21+3*f.energy)
