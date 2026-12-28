"""Two rubber moons over a bent violet horizon. Kicks bounce them on their own
shadows, the bass bulges their cheeks and claps knock them together. Each syllable
sinks a fresh pair of lime fangs into the ceiling. The hook flips the moons over
and slams them low. Next time they leapfrog, then the whole horizon turns over."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Anaconda", "artist": "Nicki Minaj", "bpm": 130.0, "seconds": 260}
SWATCHES = {"gum": "#ff007e", "rim": "#fe1b39", "shine": "#ff91d2", "pool": "#6300ff",
            "bite": "#aeff09"}
KNOBS = {"bounce": Knob(1, .4, 1.4), "squash": Knob(1, .25, 1.45)}
PADS = {"slap": Pad("fire", "shine"), "flip": Pad("toggle", "pool")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    face = np.flatnonzero(z>.76)
    side = np.flatnonzero((abs(x)>.78) & (z<=.76))
    paths=[]
    for up in (1,-1):
        zz,yy = z[side], y[side]*up
        active = (yy<-.77) | (zz<-.82)
        paths.append((side[active],np.where(zz<-.8,3+yy,1-zz)[active]))
    return dict(paths=paths, fx=x[face], fy=y[face], score=Score(), hero=Hero("voice",390,1140), x=x,y=y,z=z, face=face,
                trim=np.flatnonzero(cube.diagonals & (z>.78)),
                time=0., kick=9., clap=9., age=9., count=0, start=0, bass=0., passage=0,
                word=0, fang=0., old=0., lean=0., squeeze=0.)


def edge(d,w):
    a=(w-np.abs(d))*28+.5
    return np.clip(a,0,1,out=a)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(time=0., kick=9., clap=9., age=9., count=0, start=0, bass=0., passage=0,
                 word=0, fang=0., old=0., lean=0., squeeze=0., hero=Hero("voice",390,1140))
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, passage=s.drops, count=0)
        if f.track and f.track.phrase:
            ph=f.track.phrases
            v["passage"]=sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                             for j,p in enumerate(ph) if p.time <= (f.track.elapsed or 0)) or s.drops
    v["time"]+=b
    t=v["time"]
    if e.kick or s.drop:
        v["kick"]=0.
        v["count"]+=1
    else:
        v["kick"]+=b
    v["clap"]=0. if e.snap or f.pad["slap"].pressed else v["clap"]+b
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.14))
    kick,clap,bass=v["kick"],v["clap"],v["bass"]
    n=e.beats-v["start"]
    rot,answer=n//8%2,n//16%2
    act=s.scene%3
    hit=min(1.,max(0.,(11-s.since)/3))
    go=max(hit,s.drive)
    big=max(hit,s.storm if s.drops else 0.)
    third=v["passage"]==3
    high=f.pad["flip"].active ^ bool(third and n//4%2==0 and big>.55)
    stagger=bool((v["passage"]==2 and big>.55) or answer or act==2)
    direction=(-1 if v["count"]%2 else 1)*(-1 if rot else 1)
    v["lean"]+=(direction-v["lean"])*(1-np.exp(-b/.18))
    v["squeeze"]+=((np.exp(-clap/.26))-v["squeeze"])*(1-np.exp(-b/.048))
    squeeze=v["squeeze"]*f.knob["squash"]
    # A kick compresses both ellipses against the floor before they leave it.
    squash=(np.exp(-kick/.17)+.44*np.exp(-s.since/.67))*f.knob["squash"]
    impact=max(0.,1-clap*1.62)
    i=v["face"]
    x,y=v["fx"],v["fy"]*(-1 if high else 1)
    slide=.105*v["lean"]+.06*np.sin(t*1.54)
    theta=np.pi*min(1.,s.since/1.65) if s.drops else 0.
    shimmy=np.sin(2*np.pi*(1.85*clap+.08))*np.exp(-clap/.49)
    hot=np.zeros_like(x)
    lip=np.zeros_like(x)
    candy=np.zeros_like(x)
    shade=np.zeros_like(x)
    sky=np.zeros_like(x)
    # The visible arcs are intersections of the truss with the two moving discs.
    for sign in (-1,1):
        late=stagger and sign==direction
        u=np.clip((kick-(.22 if late else .07))/(1.27 if late else .94),0,1)
        jump=4*u*(1-u)*(.39+.24*go+.30*big)*f.knob["bounce"]
        if stagger and not late:
            jump*=.49
        cx=sign*(.655-.28*squeeze+.087*shimmy)+slide
        cy=-.58+jump-.21*squash+.12*np.sin(t*.8+sign*1.08)
        if s.since<1.6:
            cy-=.29*np.cos(s.since*np.pi*1.7)*np.exp(-s.since)
        r=.505+.145*bass+.053*go+.077*big
        rx=r*(1+.31*squash-.19*squeeze)
        ry=r*(1-.26*min(1.4,squash)+.32*squeeze)
        a,d=(x-cx)/rx,(y-cy)/ry
        radius=np.sqrt(a*a+d*d)
        shell=np.clip((1-radius)*24,0,1)
        # Separated highlights spin from the belly to the rim on the flip.
        gloss=edge(a*sign*np.cos(theta)+d*np.sin(theta)-.48,.16)*shell
        # A purple crescent cut into the back moon makes the turn visible.
        if (sign>0) ^ bool(rot) ^ bool(high):
            shade += shell*edge(radius-.76,.10)
            shell *= 1-.95*edge(radius-.76,.13)
        np.maximum(hot,shell, out=hot)
        np.maximum(lip,edge(radius-1.11,.063+.04*big),out=lip)
        np.maximum(candy,gloss,out=candy)
        np.maximum(shade,edge(x-cx,.12+.21*bass+.11*squash)*(y<-.78),out=shade)
        np.maximum(sky,edge(x-cx,.09+.13*big)*(y>.79),out=sky)
    # A clap leaves a hard seam between the moons and a shock along the floor.
    seam=abs(x-slide)
    slit=np.clip((seam-.093-.092*impact)*40,0,1)*(y<0)+(y>=0)
    pulse=edge(seam-1.8*clap,.185)*impact*(y<-.74)
    moon=(.46+.25*go+.14*big+.12*e.thump)
    pink=hot*slit*moon
    red=lip*slit*(.63+.3*go)
    white=candy*slit*(.33+.39*big)+pulse*.68
    violet=shade*(1-.77*hot)*(.48+.5*go)+sky*(.16+.45*big)
    for ch in range(3):
        rgb[i,ch] = (pink*c["gum"][ch]+red*c["rim"][ch]+white*c["shine"][ch]+violet*c["pool"][ch])
    # Ripples on the bent horizon down both sides, up the posts at the far end.
    j,path=v["paths"][int(high)]
    ring=path-2.22*kick
    wave=edge(ring,.26+.18*big)+.57*edge(ring+.61,.12)
    bend=path*1.32-.33*np.sin(1.57*t)-.51*bass
    broken=edge(bend-np.rint(bend),.11+.07*big)
    rgb[j] = c["pool"]*((wave*(.26+.57*go)+broken*(.19+.36*bass+.12*big)))[:,None]
    rgb[j] += c["gum"]*(edge(path-2.9*clap,.2)*go*.69)[:,None]
    j=v["trim"]
    below=v["y"][j]*(-1 if high else 1)<0
    rgb[j] += c["shine"]*(np.where(below,impact,.68*e.air)*(.31+.46*go))[:,None]
    dim=.21+.79*min(1.,max(0.,s.togo/8))
    rgb*=s.light*dim*(1+.14*hit)
    # Vocal chops bite into the roof, the previous tooth leaving a purple bruise.
    v["age"]+=b
    if h.note:
        v["word"]+=1
        v.update(age=0.,old=v["fang"],fang=(.14+.39*h.pitch)*(-1 if v["word"]%2 else 1))
    power=max(h.level,np.exp(-v["age"]/.42))
    q=abs(x-v["fang"])
    fangs=edge(q-.117-.059*power,.055+.053*power)*(y>.78)
    bruise=edge(x-v["old"],.19)*(y>.78)*np.exp(-v["age"]/.67)
    rgb[i] += c["pool"]*(bruise*dim*s.hero_light*.6)[:,None]
    rgb[i] += c["bite"]*(fangs*(.36+.79*power)*s.hero_light*dim**.6)[:,None]
    rgb*=min(1.,.15+3*f.energy)
