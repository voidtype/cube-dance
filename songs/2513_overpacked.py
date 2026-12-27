"""An overpacked burgundy case. Kicks sit on the lid, a sleeve and a sock
worm out to the singing, and the snare whips a loose orange belt across it.
Two brass catches shut. Half a beat later the lid hits the ceiling. Next time
the left catch jams, sending everything up crooked, then the laundry rains down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "She's Got Issues", "artist": "The Offspring", "bpm": 124.47, "seconds": 229}
SWATCHES = {"leather":"#ae0024","lining":"#ff1030","brass":"#ffab14",
            "belt":"#ff5204","sleeve":"#a0f721","sock":"#fff2bc"}
KNOBS = {"stuffing": Knob(1.,.5,1.55), "bounce": Knob(1.,.55,1.6)}
PADS = {"pop lid": Pad("fire","lining"), "sit": Pad("hold","brass")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    post=np.flatnonzero(cube.posts)
    # The front two rails carry matching halves of the clasps and the handle.
    front=(z>.74)&~cube.posts
    low=np.flatnonzero(front & (y<0))
    high=np.flatnonzero(front & (y>0))
    ends=np.flatnonzero(~front & cube.rails & (abs(x)>.76))
    trim=np.flatnonzero(cube.corners & (z<0))
    return dict(score=Score(),hero=Hero("voice",300,1090),post=post,
                u=(y[post]+.77)/1.54,left=x[post]<0,front=z[post]>0,
                outside=abs(x[post])>.88,low=low,high=high,base=x[low],top=x[high],
                ends=ends,side=x[ends]<0,length=(z[ends]+.77)/1.54,roof=y[ends]>0,
                hinge=trim,hinge_top=y[trim]>0,diag=cube.diagonals,
                pop=99.,age=9.,kick=9.,clap=9.,clock=0.,turn=0,start=0,
                bass=0.,lid=.47,speed=0.,swap=False,voice=0.,peg=0.,
                clothes=np.zeros(2),swing=1.,last=-1)


def ink(rgb,i,tone,w):
    j=np.flatnonzero(w>.008)
    rgb[i[j]]+=tone*w[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(pop=99.,age=9.,kick=9.,clap=9.,turn=0,start=0,speed=0.,lid=.47,last=-1)
        v["clothes"][:]=0
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["clock"]+=b
    t=v["clock"]
    v["kick"]=0. if e.kick else v["kick"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.21))
    v["voice"]+=(h.level-v["voice"])*(1-np.exp(-b/.16))
    v["pop"]+=b
    v["age"]+=b
    if s.drop:
        v.update(start=e.beats,turn=v["turn"]+1,last=-1)
    n=e.beats-v["start"]
    # The long final chorus has no new deck cues. Each eighth bar tries
    # another way of packing it. A heavy hit can blow the catches again.
    repeat=(s.since>24 and s.storm>.63 and n%64<3 and n//64>0
            and n//64!=v["last"] and e.kick and v["pop"]>20)
    if s.drop or repeat or f.pad["pop lid"].pressed:
        v.update(pop=0.,last=n//64,swap=not v["swap"],speed=0.,lid=.015)
    a=v["pop"]
    big=min(1.,max(0.,(11-a)/3))
    go=max(s.drive,big)
    act=(n//32+v["turn"])%3
    crooked=not v["swap"]
    bass,voice=v["bass"],v["voice"]
    kick,clap=v["kick"],v["clap"]
    if e.snap:
        v["swing"]*=-1
    if h.note:
        v["age"]=0.
        v["peg"]=h.pitch
        v["clothes"][int(h.pitch>.4)^int(n//8%2)]=1.
    v["clothes"]*=np.exp(-b/.96)
    # Damped hinge. On the downstroke the heel hits a hard stop at the rim.
    squeeze=max(0.,1.-kick*2.6)*go
    load=min(1.,max(0.,s.togo/12))
    target=(.34+.20*bass+.28*voice+.21*np.sin(t*1.45))*(1-.9*squeeze)*load
    if f.pad["sit"].held:
        target=.025
    step=min(b,.11)
    v["speed"]+=(target-v["lid"])*step*44
    v["speed"]*=np.exp(-step*6/f.knob["bounce"])
    v["lid"]=max(.015,min(.92,v["lid"]+step*v["speed"]))
    j,u,left=v["post"],v["u"],v["left"]
    off=(.38*left if crooked else .0)
    when=a-off
    # A half beat click, a fast launch, two progressively smaller bounces.
    if a<9.5 and not f.pad["sit"].held:
        rise=np.clip((when-.48)*1.75,0,1)
        rebound=np.maximum(0.,when-1.05)
        height=.025+.975*(1-(1-rise)**2)
        height-=.47*np.abs(np.sin(3.6*rebound))*np.exp(-rebound*.62)*f.knob["bounce"]
        home=np.clip((a-7.1)/2.4,0,1)
        height=height*(1-home)+v["lid"]*home
    else:
        height=v["lid"]+.17*np.sin((1.55+.42*act)*t)*(2.*left-1.)
    depth=np.where(v["front"],1.,.09+.12*go+.14*big)
    lid=np.abs(u-height)
    # A dark leather side panel with a double line of piping. Bass expands the gusset.
    gusset=.075+.17*bass+.055*np.sin(t*2.2+left*2)
    ink(rgb,j,c["leather"],(u<gusset)*depth*(.44+.54*go))
    ink(rgb,j,c["lining"],(lid<.104)*depth*(.63+.32*e.thump+.21*big))
    ink(rgb,j,c["brass"],(lid<.028)*depth*.76)
    # The sleeve and sock trail the lid, before flying completely free of it.
    for side,tone in ((True,"sleeve"),(False,"sock")):
        which=side^bool(n//16%2)
        on=(left==which)&v["front"]
        out=v["clothes"][int(side)]
        size=(.11+.32*out+.16*voice)*f.knob["stuffing"]
        dangling=height-.05-u
        if .55<a<8.2:
            flight=((a-.55)*(.43 if side else .32)+.18*side)%1
            dangling=4*flight*(1-flight)-u
            size+=.16
        cuff=(dangling>0)&(dangling<size)&on
        fabric=np.where(v["outside"] | (dangling>size*.63),1.,.08)
        ink(rgb,j,c[tone],cuff*fabric*(.51+.53*out+.25*big))
        ink(rgb,j,c["belt"],cuff*(abs(dangling-size*.72)<.028)*.94)

    # The clasps slide together with each kick. The handle sags between them.
    i,x=v["low"],v["base"]
    dx=np.abs(x)
    shut=max(squeeze,1-load,float(a<.51),float(f.pad["sit"].held))
    centre=.59-.24*shut
    brass=abs(dx-centre)
    band=(dx<.72)&(brass>.14)&(dx>.27)
    ink(rgb,i,c["leather"],band*(.53+.46*bass))
    ink(rgb,i,c["brass"],(brass<.078+.059*shut)*(.55+.52*shut))
    ink(rgb,i,c["belt"],(dx<.071+.097*bass)*(.44+.44*go))
    if a<.5:
        ink(rgb,i,c["sock"],(brass<.068)*.94)
    corner=(dx>.76)&v["diag"][i]
    ink(rgb,i,c["lining"],corner*(.33+.65*e.thump)*go)
    # Orange belt cracks over the top, with a square gold buckle on the end.
    i,x=v["high"],v["top"]
    lash=v["swing"]*x+.87-1.98*clap
    buckle=max(0.,1.24-clap)*go*(a>.5)
    ink(rgb,i,c["belt"],(lash<.05)*(lash>-.58)*buckle)
    ink(rgb,i,c["brass"],(abs(lash)<.103)*buckle)
    sky=min(1.,max(0.,(a-.78)*5))*big
    if sky:
        dx=np.abs(x)
        ink(rgb,i,c["lining"],((dx<.71)|v["diag"][i])*sky*.88)
        ink(rgb,i,c["brass"],(abs(dx-centre)<.104)*sky)
    # The two side seams tear from front to back when the lid comes off.
    i,d=v["ends"],v["length"]
    seam=np.where(v["roof"],sky,.67-.36*sky)
    teeth=((d*7+.23*v["side"])%1<.56)
    ink(rgb,i,c["leather"],teeth*seam*(d>.68-.57*bass)*go)
    impact=np.abs(1-d-1.36*kick)
    ink(rgb,i,c["belt"],(impact<.18)*seam*go*1.2)
    k=v["hinge"]
    ink(rgb,k,c["brass"],(v["hinge_top"]==(sky>.3))*v["diag"][k]*go*.45)
    # Each sung attack pokes out another end of the sleeve. In the build
    # this is the last little bit of colour preventing the case closing.
    rgb*=s.light*(.25+.75*min(1.,max(0.,s.togo/8)))
    i=v["high"] if sky>.3 else v["low"]
    x=v["top"] if sky>.3 else v["base"]
    note=max(np.exp(-v["age"]/.53),voice)
    snag=abs(x-1.17*(v["peg"]-.5))
    ink(rgb,i,c["sleeve"],(snag<.074+.145*note)*note*s.hero_light*(a>.5))
    # A syllable pulls a lime cuff up the post clear of the lining.
    lift=u-height
    cuff=(left==(v["peg"]<.48))&v["front"]&(lift>.12)&(lift<.12+.34*note)
    ink(rgb,j,c["sleeve"],cuff*note*s.hero_light*(1-big))
    rgb*=min(1.,.18+3.1*f.energy)
