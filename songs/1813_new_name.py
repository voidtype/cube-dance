"""I Can Be Your Future. A passport for a new identity. Each syllable turns
a fountain pen through another loop of a salmon signature over sea-green
engraving. The bass opens the rosette and the snare clicks the plate round
a notch. One corner stays cut out. At the drop the press comes down, the
blank becomes a pink photograph and the curves mesh into one turning seal.
The seal stamps copies round the other three corners and peels apart again.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "I Can Be Your Future - Radio Edit", "artist": "Mozey/Shady Novelle",
        "bpm": 175.0, "seconds": 157}
SWATCHES = {"etch": "#00d9ad", "ink": "#ff634c", "photo": "#ff0074", "nib": "#fff1d9"}
KNOBS = {"petals": Knob(1.,.45,1.63), "script": Knob(1.,.4,1.7)}
PADS = {"stamp": Pad("fire","photo"), "mirror": Pad("toggle","etch")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    # Face-on polar engraving. The four rods of the truss pick out
    # different radii of the same curve. Fold the plate back at the sides.
    depth=cube.rails & (abs(x)>abs(z))
    i=np.flatnonzero(~depth & ~cube.corners)
    j=np.flatnonzero(depth)
    p=np.flatnonzero(cube.corners)
    theta=np.arctan2(y[i],x[i])
    seat=np.where(y>0,np.where(x<0,0,1),np.where(x>0,2,3))
    return dict(hero=Hero("voice",315,820),score=Score(),i=i,j=j,p=p,
                angle=theta,radius=np.hypot(x[i],y[i])+.54*(abs(z[i])-1.),
                front=z[i]>0,x=x[i],y=y[i],near=z[p]>0,seat=seat[p],
                lace=cube.diagonals[p],angle_p=np.arctan2(y[p],x[p]),edge=seat[j],depth=1-z[j],
                inset=np.maximum(1-abs(x[i]),1-abs(y[i])), quadrant=seat[i],
                pen=1.5,turn=0.,push=0.,t=0.,drag=0.,kick=9.,clap=9.,age=9.,
                last=.4,low=0.,press=99.,start=0,copy=0,stamp=np.zeros(4,np.float32))


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",315,820),press=99.,start=0,copy=0,age=9.,
                 push=0.,drag=0.,kick=9.,clap=9.,low=0.)
        v["stamp"][:]=0.
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["t"]+=b
    v["press"]+=b
    v["age"]+=b
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.15))
    v["stamp"]*=np.exp(-b/3)
    if s.drop or f.pad["stamp"].pressed:
        v.update(start=e.beats,press=0.,turn=np.pi/4,pen=2.36,copy=0,push=0.)
        v["stamp"][0]=1.
    a=v["press"]
    n=e.beats-v["start"]
    lock=min(1.,max(0.,(13-a)/4))
    weight=max(s.drive,lock)
    low,k,r=v["low"],v["kick"],v["clap"]
    act=(s.scene+s.drops)%4
    if e.snap:
        v["drag"]+=.24+.14*(n//8%2)
        if a>1.6 and (s.storm>.42 or lock):
            v["copy"]=(v["copy"]+(1 if n//8%2 else 3))%4
            v["stamp"][v["copy"]]=1.
    if h.note or (h.on and abs(h.pitch-v["last"])>.18 and v["age"]>.32):
        v["push"]+=.42+.85*h.pitch
        v.update(last=h.pitch,age=0.)
    way=-1 if f.pad["mirror"].active else 1
    flick=v["push"]*(1-np.exp(-b/.14))
    click=v["drag"]*(1-np.exp(-b/.106))
    v["push"]-=flick
    v["drag"]-=click
    v["turn"]=(v["turn"]+way*(b*(.055+.099*weight)+click))%(2*np.pi)
    v["pen"]=(v["pen"]-way*(b*(.13+.23*h.level)+flick))%(2*np.pi)
    i,j,p=v["i"],v["j"],v["p"]
    front,theta,rho=v["front"],v["angle"],v["radius"]
    def add(idx,tone,amount):
        q=np.flatnonzero(amount>.012)
        loc,m=idx[q],amount[q].astype(np.float32)
        for ch in range(3):
            rgb[loc,ch]+=tone[ch]*m

    # The engraver has two wheels. Their lobes slip past one another
    # until the plate clamps down and they share a spindle.
    turn=v["turn"]
    petals=(5,4,7,6)[act]
    twist=(.27+.14*low)*f.knob["petals"]
    base=theta-turn
    centre=1.107+.09*np.sin(2*base+v["t"]*.29)
    curl=twist*np.cos(petals*base)
    seam=rho-centre-curl
    other=theta+turn+.14*np.sin(v["t"]*.7)
    line=rho-1.13+twist*.82*((1-lock)*np.cos((petals+2)*other)+lock*np.cos(petals*base))
    width=.054+.032*weight+.025*lock
    fine=np.clip(.5+27*(width-abs(seam)),0,1)
    rose=np.clip(.5+30*(width*.75-abs(line)),0,1)
    if n//16%2:
        fine=np.maximum(fine,.72*np.clip(.5+34*(.034-abs(seam-.19)),0,1))
    opening=(v["quadrant"]==0)&(v["inset"]<.43)
    light=np.where(front,1.,.17*weight*(v["quadrant"]==n//8%4))
    light*=np.where(opening,.12+.88*lock,1.)
    add(i,c["etch"],fine*light*(.65+.32*weight))
    add(i,c["ink"],rose*light*(.46+.38*weight)*(1-.7*fine))
    # Kick rocks the heavy platen. A single broad pressure line skews
    # through the engraving, changing its hinge every two bars.
    x,y=v["x"],v["y"]
    hinge=.44 if n//8%2 else -.44
    press=(y+hinge*x if act!=2 else x-hinge*y)+1.1-2.76*k
    contact=np.clip((.35-abs(press))*16,0,1)*max(0.,1.-k)
    add(i,c["photo"],contact*light*weight)
    # A clap throws the registration marks down the side. The bass
    # makes the two ends of the ribbon bow into and out of alignment.
    z=v["depth"]
    upper=v["edge"]<2
    split=np.where(upper,1.,-1.)
    bow=.45+.91*low+.28*split*np.sin(turn*2)
    wave=abs(z-2.34*r)
    hat=max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,e.air*3.)
    add(j,c["etch"],(abs(z-bow)<.108)*weight*(.4+.54*low))
    add(j,c["ink"],(wave<.238)*max(0.,1-r)*(.29+.71*weight))
    add(j,c["nib"],(abs(z-.27)<.067)*hat*upper)
    # The photo mount stays hollow. Only the cross braces move in the
    # three other corners until the print comes off the press.
    seat,near,lace=v["seat"],v["near"],v["lace"]
    corner=.5+.5*np.cos(2*turn+seat*np.pi/2)
    add(p,c["etch"],(seat!=0)*near*lace*corner*(.4+.54*weight))
    add(p,c["ink"],(seat==0)*near*(~lace)*(.5+.41*e.lift))
    if a<50 or s.storm>.48:
        photo=np.maximum(v["stamp"],np.array([lock,0.,0.,0.]))
        stamp=photo[seat]*near
        add(p,c["photo"],stamp*1.23)
        image=photo[v["quadrant"]]*front
        add(i,c["photo"],image*(v["inset"]<.38+.24*low))
        add(i,c["nib"],image*(abs(v["inset"]-.45)<.045))
    if lock:
        add(i,c["photo"],(abs(seam+.21)<.079)*lock*front)
        add(j,c["photo"],(abs(z-1+np.cos(a*1.57)*.71)<.25)*lock)
    dim=.18+.82*np.clip(s.togo/8,0.,1.)
    rgb*=dim*s.light

    # A syllable advances the nib. The stroke curls back on itself and
    # fades to salmon. Held notes pull the loop down in a long flourish.
    dist=way*(theta-v["pen"])+.38*(rho-1.08)*np.sin(6*theta+v["t"]*.8)
    dist=(dist+.34)%(2*np.pi)-.34
    length=(.49+.61*h.level+.37*h.held)*f.knob["script"]
    script=np.clip(1-dist/length,0,1)*(dist>0)
    glow=max(h.level,np.exp(-v["age"]/.33))
    nib=np.clip((.14+.13*glow-abs(dist))*20,0,1)
    # Leave a sliver of untouched paper ahead of the point. While the
    # tip turns a corner, carry it over the brass rim of the mount.
    ahead=front & (dist<-.2) & (dist>-.34)
    rgb[i[ahead]]*=.055
    gap=np.cos(v["angle_p"]-v["pen"])
    add(p,c["nib"],near*(~lace)*np.clip((gap-.985)*95,0,1)*glow*s.hero_light)
    add(i,c["ink"],script*front*(.72+.26*glow)*s.hero_light)
    add(i,c["nib"],nib*front*(.64+.67*glow)*s.hero_light)
    rgb*=min(1.,.12+3.7*f.energy)
