"""Shiba San turns the two dance floors of Dare You 2 Move onto their sides.
Pink chalk does a short shuffle up the left wall. Lime copies every step on the
right, dragging its heel to the sub, then starts cutting in early and backwards.
One leg balances the other floor above it. At the drop a giant square tread
stomps out towards the crowd and splits into two boots doing heel-toe doubles."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Dare You 2 Move (feat. Problem) - Shiba San Remix",
        "artist": "Destructo/JasonMartin/Shiba San", "bpm": 123.0, "seconds": 335}
SWATCHES = {"pink":"#ff0065","lime":"#bafb00","chalk":"#fffbe5"}
KNOBS = {"stride":Knob(1.,.4,1.6),"bounce":Knob(1.,.2,1.45)}
PADS = {"stomp":Pad("fire","lime"),"switch":Pad("toggle","pink")}


def setup(cube):
    x,y,z=(cube.xyz.astype(np.float32)/1.3).T
    # A pair of square dance floors sharing the crowd's sightline. Distance
    # runs up the front, across the top, down the back and along the bottom.
    u=np.where(abs(y)>abs(z),np.where(y>0,3-z,z-1),np.where(z>0,y,4-y))
    walls=[]
    # Rotate the battle a quarter turn on the longer breakdown and replies.
    cross=[]
    for sign in (-1,1):
        i=np.flatnonzero(sign*y>.77)
        cross.append((i,np.where(abs(x[i])>abs(z[i]),
            np.where(x[i]>0,3-z[i],z[i]-1),np.where(z[i]>0,x[i],4-x[i]))))
    for side in (-1,1):
        i=np.flatnonzero(side*x>.77)
        walls.append((i,u[i],z[i]>.68,abs(x[i])>.96))
    rail=np.flatnonzero(cube.rails & (z>.78))
    depth=np.flatnonzero(cube.rails & (abs(x)>.79))
    front=np.flatnonzero(z>.78)
    return dict(score=Score(),hero=Hero("stab",260,1480),x=x,y=y,z=z,u=u,
                walls=walls,cross=cross,front=front,rail=rail,depth=depth,
                sole=np.where(abs(x)>abs(y),y,x),
                t=0.,last=9.,heel=9.,snare=9.,start=0.,steps=[],echo=[],
                pos=[-.68,.68],count=0,stomp=99.,beat=0,drag=0.,foot=0)


def paint(rgb,i,col,mask):
    k=np.flatnonzero(mask>.007)
    rgb[i[k]] += mask[k,None]*col


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",260,1480),heel=9.,snare=9.,steps=[],echo=[],
                 start=0.,last=9.,stomp=99.,pos=[-.68,.68],count=0,drag=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,dt=s.ear,f.dt/s.span
    v["t"]+=dt
    v["last"]+=dt
    v["stomp"]+=dt
    if s.drop:
        v.update(start=e.beats,steps=[],echo=[],foot=0)
    n=e.beats-v["start"]
    if e.kick or s.drop:
        v.update(heel=0.,beat=n,foot=1-v["foot"])
    else:
        v["heel"]+=dt
    v["snare"]=0. if e.snap else v["snare"]+dt
    lead=int(n//8%2)^int(f.pad["switch"].active)
    flip=n//16%2
    scene=s.scene%4
    timing=(2.,1.5,1.,.5)[scene]
    hit=s.drop or f.pad["stomp"].pressed
    if hit or (e.kick and s.storm>.66 and s.drops and n%2==0 and v["stomp"]>1.3):
        v["stomp"]=0.
    rush=min(1.,max(0.,(11-s.since)/3))
    drive=max(s.drive,rush)
    k,clap=v["heel"],v["snare"]
    tones=(c["pink"],c["lime"])
    v["drag"]+=(e.rumble-v["drag"])*(1-np.exp(-dt/.12))
    sub=v["drag"]
    still=max(0.,min(1.,(9-s.togo)/3))

    # Record the shuffle and play it back on the other square, including
    # the space between syllables. A staccato note changes the leading foot.
    def step(j,dest):
        start=v["pos"][j]
        v["steps"].append([j,start,dest,0.])
        v["pos"][j]=dest

    if h.note or (h.on and v["last"]>.32 and abs(h.pitch-v.get("pitch",.5))>.21):
        v.update(last=0.,count=v["count"]+1,pitch=h.pitch)
        sign=1 if v["count"]%2 else -1
        dest=sign*(.24+.8*h.pitch+.35*(scene==2))*f.knob["stride"]
        step(lead,dest)
        v["echo"].append((v["t"]+timing,1-lead,(-1 if flip else 1)*dest*1.24))
    while v["echo"] and v["echo"][0][0]<=v["t"]:
        _,j,dest=v["echo"].pop(0)
        step(j,dest)
    v["steps"]=[q for q in v["steps"][-6:] if q[3]<1.1]
    for q in v["steps"]:
        q[3]+=dt

    # Kick folds the square up under the dancer's heel. On alternate
    # eights only the toe stays planted, and the back rail comes loose.
    sideways=bool((scene in (1,3)) ^ bool(flip))
    for j,(i,u,near,out) in enumerate(v["walls"]):
        side=tones[j]
        active=j==lead
        heel=(j==v["foot"])
        bounce=min(1.,k*1.38)
        reach=(.20+.33*sub+.39*heel*(1-bounce))*f.knob["bounce"]
        pos=-.75+1.38*np.sin(np.pi*bounce)*(.5+sub*.5)
        if flip and not active:
            pos=-pos
        body=abs(u-pos)
        sole=(body<reach)*(.53+.45*heel+.22*e.thump)
        weight=1. if active or s.drops else .63
        if sideways:
            sole *= (abs(u)>.36)
        paint(rgb,i,side,sole*(.19+.81*drive)*weight)
        # The floor is outlined on one chord, then switches from inside to out.
        rim=(out if active else ~out)&(abs(u)<(2.8 if scene!=1 else 1.7))
        groove=abs(u*.82+(.55 if j else -.55)*sub)
        rim &= (groove-np.floor(groove)<(.38 if sideways else .48))
        if s.calm>5 or (not active and not s.drops and s.opened<24):
            rim &= False
        paint(rgb,i,side,rim*(.16+.38*drive+.24*rush))
        # Snare scoops a long hook out of the top of each square.
        hook=abs(u-(2.35-min(1.,clap*1.75)*1.58))
        paint(rgb,i,tones[1-j],(hook<.46)*max(0.,1-clap)*(.4+.52*drive))
    # Offbeat hat scuffs the ceiling, sub slides the two heels apart.
    i=v["rail"]
    x,y=v["x"][i],v["y"][i]
    d=abs(x)
    hat=max(0.,1-abs(f.audio.beat-.5)*4)*min(1.,e.air*3.3)
    paint(rgb,i,c["chalk"],(y>0)*(abs(4*d-np.rint(4*d))<.18)*hat)
    slide=.12+.53*sub
    for j in (0,1):
        power=(.51+.5*sub)*(.33+.67*drive)
        foot=(abs(d-slide)<.245)&(y<0)
        toe=(abs(d-(.7-slide))<.13)&(y>0)
        if scene in (2,3):
            foot=(abs(x-(-1 if j else 1)*(.62-slide))<.18)&(y<0)
            paint(rgb,i,tones[1-j],foot*power)
        else:
            paint(rgb,i,tones[j],(foot|toe)*((x>0)==j)*power)

    # Stomp straight through the front. Pressure kicks back into the
    # depth rails, the tread lifts in two halves, then lands heel first.
    age=v["stomp"]
    if age<2:
        rgb *= .27+.67*min(1.,age*1.28)
        i=v["front"]
        side=v["x"][i]>0
        split=(s.since>3.7 or flip)
        delay=.32*side if split else 0.
        phase=np.maximum(0.,age-delay)
        lift=np.sin(np.pi*np.clip((phase-.28)/1.6,0,1))**2
        off=v["sole"][i]
        tread=abs(off*2.35-np.rint(off*2.35))
        flat=(tread<.32)|(phase<.18)
        for j in (0,1):
            print_=(side==j)*flat*np.clip(1.2-lift*2,0,1)
            tint=tones[j^lead] if split else tones[v["foot"]]
            paint(rgb,i,tint,print_*(.84+.25*rush))
        paint(rgb,i,tones[1-v["foot"]],(tread>.395)*max(0.,1-age*1.65))
        i=v["depth"]
        z=v["z"][i]
        delay=.32*(v["x"][i]>0) if split else 0.
        lift=np.sin(np.pi*np.clip((age-delay-.28)/1.6,0,1))**2
        groove=abs(z-.88+1.6*lift)
        paint(rgb,i,tones[v["foot"]],(groove<.32)*.86)
        paint(rgb,i,c["chalk"],(groove<.074)*.64)
    rgb *= s.light*(1-.96*still)
    # Balance on the leading post for the dare.
    if still:
        i=v["front"]
        sway=.27*np.sin(v["t"]*2.8)
        leg=(v["x"][i]*(2*lead-1)>.93)&(v["y"][i]<.8)
        plank=abs(v["y"][i]-.86+sway*v["x"][i])<.12
        weight=still*min(1.,max(0.,s.togo/5))
        paint(rgb,i,tones[lead],leg*weight*.64)
        paint(rgb,i,tones[1-lead],plank*weight*.84)
    # Chalk stays in front of both boots. The latest scuff on each
    # side holds its place until another move starts.
    for j,(i,u,near,out) in enumerate(v["walls"]):
        if sideways:
            i,u=v["cross"][j]
        now=v["pos"][j]
        for dancer,start,dest,elapsed in v["steps"]:
            if dancer!=j:
                continue
            w=min(1.,elapsed/(.30 if j==lead else .42))
            now=start+(dest-start)*(1-(1-w)**2)
            scuff=(u-start)*(u-now)<0
            paint(rgb,i,tones[j],scuff*(1-elapsed/1.1)*.72*(1-still)*s.hero_light)
        gap=abs(u-now)
        dot=gap<(.18+.075*(j==lead))
        if still<.2:
            rgb[i[gap<.32]]*=.16
        paint(rgb,i,c["chalk"],dot*(1-still)*(.76+.44*(j==lead))*s.hero_light)
    rgb *= min(1.,.13+f.energy*3.7)
