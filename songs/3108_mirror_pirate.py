"""Pirate Bay at midnight. The frigatebird is a gap between two moonlit wing tips.
The hook picks a fish by pitch. As the snare plunges the bird down, a second
pair of wings comes up from its reflection and makes off with the catch.
On the drop their flame throats drum against one another and the bay tips upside
down. The next raid scissors past on opposite diagonals, tossing fish overhead."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Pirate Bay VIP", "artist": "Netsky", "bpm": 174.0, "seconds": 274}
SWATCHES = {"bay": "#2835ed", "plume": "#b1edff", "fish": "#baff24",
            "fire": "#ff3903", "bill": "#ffb649"}
KNOBS = {"wingspan": Knob(1., .5, 1.45), "tide": Knob(1., .2, 2.)}
PADS = {"raid": Pad("fire", "fish"), "invert": Pad("toggle", "bay")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    beam = np.flatnonzero(cube.rails|cube.corners)
    front = np.flatnonzero(((z>.8)&(np.abs(y)>.8)))
    post = np.flatnonzero(cube.posts)
    # Unfold the four sides of the harbour into one continuous shoreline.
    a = np.where(np.abs(z)>np.abs(x),np.where(z>0,x,4-x),np.where(x>0,2-z,6+z))
    return dict(score=Score(),hero=Hero("lead",300,1100),x=x,y=y,z=z,beam=beam,front=front,
                shore=a[beam],post=post,face=np.flatnonzero(z>.78),diag=cube.diagonals,
                flank=np.flatnonzero(cube.rails & (abs(x)>abs(z))),
                low=np.where(abs(y[beam])>.91,0.,.39).astype(np.float32),
                glide=0.,water=0.,note=9.,pitch=.5,marks=[],kick=9.,snare=9.,take=1,
                fast=0.,base=0.,charge=0.,strike=99.,raids=0,start=0,time=0.,bank=0.)


def add(rgb,i,tone,a):
    j=np.flatnonzero(a>.008)
    rgb[i[j]]+=a[j,None]*tone


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",300,1100),note=9.,marks=[],kick=9.,snare=9.,fast=0.,
                 base=0.,charge=0.,strike=99.,raids=0,start=0,time=0.,bank=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    # Listen for the sustained return of the bass through the two drum fills.
    # The VIP has no phrase map, and the hats keep going through the break.
    v["time"]+=b
    v["strike"]+=b
    w=f.audio.wave
    if w is not None and len(w)>32:
        mono=np.mean(w,axis=1)
        integral=np.cumsum(mono)
        bass=float(np.mean(np.abs(integral[12:]-integral[:-12]))/12)
    else:
        bass=.15*e.rumble
    v["fast"]+=(bass-v["fast"])*(1-np.exp(-b/.73))
    v["base"]+=(bass-v["base"])*(1-np.exp(-b/14))
    rise=v["fast"]>max(.085,1.58*v["base"]) and v["time"]>12 and v["strike"]>40
    if s.drop or (rise and (e.kick or e.beat)):
        v.update(strike=0.,start=e.beats,raids=v["raids"]+1)
    t,n=v["strike"],e.beats-v["start"]
    fan=max(0.,min(1.,(16-t)/6))
    go=max(s.drive,fan)
    v["charge"]+=(min(1.,max(0.,(v["fast"]-.062)*11))-v["charge"])*(1-np.exp(-b/2))
    raid=max(fan,go*v["charge"],.6*s.storm if s.drops else 0.)
    flip=bool(v["raids"]%2) ^ f.pad["invert"].active
    up=-1 if flip else 1
    mirror=n//8%2
    act=(n//32+v["raids"])%4
    cross=(v["raids"]>0 and not v["raids"]%2) ^ bool(n//16%2)
    v["kick"]=0. if e.kick or t==0 else v["kick"]+b
    v["snare"]+=b
    if (e.snap and v["snare"]>.62) or f.pad["raid"].pressed or t==0:
        v.update(snare=0.,take=-v["take"])
    k,clap=v["kick"],v["snare"]
    v["note"]+=b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.24):
        v.update(note=0.,pitch=h.pitch)
        v["marks"]=v["marks"][-2:]+[[0.,1.56*h.pitch-.78]]
    v["glide"]+=b*(.16+.28*go)
    v["bank"]+=(.29*np.sin(v["glide"])-v["bank"])*(1-np.exp(-b/.5))
    v["water"]+=b*(.2+.54*go+e.rumble*.81+.58*e.thump)*f.knob["tide"]*(-1 if mirror else 1)
    x,y,z=v["x"],v["y"],v["z"]

    # The bass gathers and scatters fish. The bright leading edge is a nose and
    # the dim forked tail is printed on the outside two strips only.
    i=v["beam"]
    shore=v["shore"]
    u=(shore*(1.5 if act<2 else 2.)-v["water"]+v["low"])%1
    run=(y[i]*up<0)&(z[i]>-.48)
    head=np.clip((.21+.115*e.rumble-u)*25,0,1)
    tail=(u>.44)&(u<.55)&(v["low"]==0)
    school=(head*(.88-1.26*u)+tail*.34)*run
    add(rgb,i,c["bay"],school*(.69+.47*go))
    add(rgb,i,c["fish"],(u<.098)*run*(.29+.35*e.thump+.14*go))
    # The wing folds around its black centre when it dives, then opens with a snap.
    i=v["front"]
    span=(.51+.13*np.sin(v["glide"]*1.7)+.16*e.air)*f.knob["wingspan"]
    span*=1-.65*max(0.,1-abs(clap-.42)*2)
    gap=abs(x[i]-v["bank"])-span
    wing=y[i]*up>0
    cover=(gap>0)*wing*(~v["diag"][i] | (fan>.4))
    add(rgb,i,c["bay"],cover*(.62+.28*go))
    add(rgb,i,c["plume"],(abs(gap)<.076)*wing*(.69+.15*e.air))
    i=v["flank"]
    hooks=(abs(z[i]-.62+.48*e.crack)<.24)&(y[i]*up>0)
    add(rgb,i,c["bay"],hooks*(x[i]*v["take"]>0)*(.42+.30*go))
    add(rgb,i,c["plume"],hooks*(z[i]>.45)*(x[i]*v["take"]>0)*e.air*.43)

    # Two breakers meet the bird and its reflection. Bass sets sea level, kick
    # curls a breaking crest up and over it. Change which shore gets there first.
    i=v["post"]
    sign=np.sign(x[i])
    lean=.17*sign*np.cos(v["glide"])*(1 if not mirror else -1)
    level=-.72+.52*e.rumble+lean
    wave=y[i]*up-level
    breaker=.83*np.sin(np.pi*min(1.,k/.96))
    curl=wave-breaker
    height=.16+.11*go
    water=(abs(wave)<height)*(.52+.35*go)*((z[i]>0)|(sign==v["take"]))
    add(rgb,i,c["bay"],water)
    add(rgb,i,c["plume"],(abs(curl)<.125)*max(0.,1-k)*(.36+.36*go)*(z[i]>0))
    add(rgb,i,c["bay"],(abs(curl+.21)<.095)*go*max(0.,1-k)*(z[i]>0))
    if clap<1.64:
        # Hit the water at half a beat. The opposite bird comes back with the catch.
        p=min(1.,clap/.56)
        hgt=1.-1.87*p*p if clap<.56 else -.87+1.83*(1-(1-(clap-.56)/1.08)**2)
        from_left=sign==v["take"]
        gap=y[i]*up-np.where(from_left,hgt,-hgt)
        bank=np.where(z[i]>0,1.,.09*go)
        bird=(abs(gap)<.28)*bank
        rgb[i]*=(1-.94*bird[:,None])
        add(rgb,i,c["plume"],(abs(gap)<.11)*bank*.83)
        steal=from_left if clap<.56 else ~from_left
        add(rgb,i,c["fish"],(abs(gap+.185)<.10)*steal*bank)
    rgb*=s.light*(.2+.8*min(1.,max(0.,s.togo/8)))

    # Throat skins are offset ellipses. When they meet, carve out a sharp dark
    # seam. A kick squeezes the upper pouch, a backbeat answers from below.
    if raid>.08:
        i=v["face"]
        for j,punch in enumerate((np.exp(-k/.48),np.exp(-clap/.55))):
            side=up*(1-2*j)
            cy=side*(.87-.25*punch)
            cx=(.69*side*np.cos(v["glide"]*.81) if cross else .19*v["take"])
            if t<3:
                cy=side*(.86-.47*np.sin(np.pi*t/3))
            dist=np.hypot((x[i]-cx)*.82,y[i]-cy)
            r=.45+.32*punch+.19*fan+.13*e.rumble
            d=r-dist
            membrane=(d>0)&(y[i]*side>.075)
            rib=np.sin(d*19-3*v["water"])
            rgb[i]*=(1-.86*membrane*raid)[:,None]
            add(rgb,i,c["fire"],membrane*raid*(.76+.25*punch)*np.where(rib>-.34,1.,.065))
            add(rgb,i,c["bill"],(abs(d)<.058)*raid*.85)
    # Pitch is a place on the front rail. Each fish breaks the surface in its
    # own dark pocket and leaves an echo in the other bird's sky.
    i=v["front"]
    for mark in v["marks"]:
        age,spot=mark
        mark[0]+=b
        scale=max(0.,1-age/1.22)
        d=x[i]-spot-.13*np.sin(age*4)
        catch=(abs(d)<.21*scale+.055)&(y[i]*up<0)
        rgb[i[catch]]*=1-scale
        add(rgb,i,c["fish"],catch*scale)
        add(rgb,i,c["plume"],catch*(abs(d)<.09)*scale*.76)
        if .3<age<.75:
            add(rgb,i,c["fish"],(abs(x[i]+spot)<.14)*(y[i]*up>0)*scale*.85)
    v["marks"]=[m for m in v["marks"] if m[0]<1.22]
    np.minimum(rgb,1.,out=rgb)
    rgb*=max(.38,min(.92,3*f.energy))*s.hero_light
