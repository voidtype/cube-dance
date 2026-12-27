"""Airplane, from the end of the runway. Paired white approach lights skip
inwards on the synth notes, down the posts and in along the sill. The dark
belly descends between port and starboard lights. Green threshold, red stop.
The wheels leave two blue skid marks and the engines throw their thrust
towards the crowd. On the next pass one wheel touches before the other,
then the plane pulls up with the runway reflected in its underside."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Airplane", "artist": "Sub Focus", "bpm": 174.0, "seconds": 347}
SWATCHES = {"xenon":"#deffff", "smoke":"#337aff", "edge":"#153bce",
            "port":"#ff1826", "starboard":"#00ff94"}
KNOBS = {"glide":Knob(1,.5,1.6), "jet":Knob(1,.35,1.6)}
PADS = {"land":Pad("fire","smoke"), "bank":Pad("hold","starboard")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Fold two parallel runways over the sides, with their thresholds
    # facing one another. Distance increases back up the approach.
    front = z>.78
    vertical = cube.posts | cube.corners
    approach = np.flatnonzero(front & (vertical | (y<-.79)))
    u = np.where(vertical,.5*(1+y)+.5,abs(x)*.5)[approach]
    post = np.flatnonzero(vertical)
    tyre = np.flatnonzero(cube.rails & (abs(x)>.79))
    cross = np.flatnonzero(cube.rails & (abs(z)>.79) & (abs(x)<=.79))
    return dict(score=Score(), hero=Hero("lead",358,755),
                guide=approach, u=u, lamp=np.rint((u-.02)*9).astype(int),
                stem=(np.abs(x[approach])+np.abs(z[approach])+np.abs(y[approach])>2.38),
                post=post,y=(y[post]+1)*.5, wing=x[post], near=front[post],
                tyre=tyre, side=x[tyre], top=y[tyre]>0, depth=(z[tyre]+1)*.5,
                cross=cross, x=x[cross], high=y[cross]>0, fore=front[cross],
                clock=0., note=9., pitch=.4, step=13, kick=9., snare=9., low=0.,
                height=1., start=0, passno=0, age=999.,  ready=False, lean=1.)


def add(rgb,i,tone,a):
    j = np.flatnonzero(a>.008)
    if j.size:
        v = a[j].astype(np.float32,copy=False)
        ids = i[j]
        for k in range(3):
            rgb[ids,k] += tone[k]*v


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(note=9.,step=13,kick=9.,snare=9.,height=1.,start=0,passno=0,
                 age=999.,ready=False,low=0.,hero=Hero("lead",358,755))
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["clock"]+=b
    v["age"]+=b
    # Later the heavy drums return in an unmarked bridge.
    if s.calm>12 and v["age"]>32 and s.drops:
        v["ready"]=True
    touch = s.drop or f.pad["land"].pressed or (v["ready"] and e.beat and s.drive>.76 and s.togo>24)
    if touch:
        v.update(age=0.,start=e.beats,passno=v["passno"]+1,ready=False,height=0.)
        if s.drop and f.track and f.track.phrase:
            v["passno"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    age,n=v["age"],e.beats-v["start"]
    second=v["passno"]>=2
    bank=bool(f.pad["bank"].held or (second and age<12) or n//16%2)
    fan=min(1.,max(0.,(13-age)/3))
    go=max(s.drive,fan)
    v["low"]+=(min(1.,e.rumble*1.45)-v["low"])*(1-np.exp(-b/.14))
    low=v["low"]
    v["kick"]=0. if e.kick or touch else v["kick"]+b
    v["snare"]=0. if e.snap else v["snare"]+b
    if e.snap:
        v["lean"]*=-1
    k,r=v["kick"],v["snare"]
    v["note"]+=b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.155 and v["note"]>.25):
        v.update(note=0.,pitch=h.pitch,step=(v["step"]-(2 if h.pitch>.58 else 1))%14)
    hit=max(h.level,np.exp(-v["note"]/.42))
    t=v["clock"]
    roll=(n//8%2)*2-1
    # Approach, flare, go around. Power pulls the nose up after touchdown.
    target=.92-.105*((n//8)%7)
    if s.togo<48:
        target=.08+.84*(s.togo/48)**f.knob["glide"]
    elif age<16:
        target=min(1.,max(0.,(age-(3 if second else 7))*.16))
    elif s.calm>8:
        target=.77+.12*np.sin(t*.31)
    v["height"]+=(target-v["height"])*(1-np.exp(-b/1.25))
    altitude=v["height"]
    # The landing gear jolts down on the kick. The snare kicks a pair of
    # red and green wingtip lights out from the belly in opposite directions.
    i,y,wing=v["post"],v["y"],v["wing"]
    tilt=(.19*bank+.09*e.crack)*v["lean"]
    off=y-altitude-tilt*wing
    front=np.where(v["near"],1.,.06+.145*go+.20*fan)
    gear=abs(off+.07+.33*e.thump)<(.048+.095*low)
    add(rgb,i,c["smoke"],gear*front*(.37+.53*go))
    thrust=abs(y-(1.06-1.51*k))<(.115+.084*low)
    add(rgb,i,c["edge"],thrust*front*(.34+.7*go))
    gap=abs(abs(off)-.79*r)
    tips=(abs(off)<.089+.063*low)*(.58+.4*e.crack)
    tips=np.maximum(tips,(gap<.108)*max(0.,1-r)*go)
    for side,colour in ((wing<0,"port"),(wing>0,"starboard")):
        add(rgb,i,c[colour],side*tips*front)
    if fan:
        # Reverse thrust rolls up the posts as soon as the tyres bite.
        delay=(wing>0)*(.58 if second else 0.)
        surge=(age-delay)*.5
        offset=surge-np.floor(surge)-.72*y
        spray=(offset>=0)&(offset<.32)&(surge>=0)
        add(rgb,i,c["smoke"],spray*front*fan*.96)
        add(rgb,i,c["xenon"],spray*(offset<.082)*front*fan*.84)
    # The skids start at the back and widen at the threshold. The
    # reflected tread on the roof peels away on the second pass.
    i,z,top=v["tyre"],v["depth"],v["top"]
    delay=(v["side"]>0)*(.58 if second else 0.)
    wheel=(age-delay)*.64
    rubber=(z<wheel)&(z>wheel-2.5)&~top
    add(rgb,i,c["smoke"],rubber*(.92-.33*z))
    add(rgb,i,c["xenon"],(abs(z-wheel)<.10)*~top*.83)
    a=z if not second else np.where(top,1-z,z)
    jet=(t*.49 if age>14 else age*.68)-a-delay
    jet=jet-np.floor(jet)
    strength=np.where(top,.19+.68*second,.95)*(.18+.59*go+.22*fan)
    add(rgb,i,c["smoke"],(jet<(.10+.16*low)*f.knob["jet"])*strength)
    add(rgb,i,c["xenon"],(jet<.075)*fan*strength*.78)
    # In the long instrumental passages the plane rolls inverted for
    # eight bars. The tyre pattern comes back overhead as landing lights.
    inverted = bool(v["passno"] and age>16 and s.scene%3==1 and go>.4)
    if inverted:
        add(rgb,i,c["starboard"],top*(abs(z-.21-.52*low)<.11)*go*.64)
    # Red stop bar on the snare. Bass moves the gap between the two
    # landing wheels. Paired taxi lights sit outside the black fuselage.
    i,x,high=v["cross"],v["x"],v["high"]
    rail=np.where(v["fore"],1.,.06+.065*go+.26*fan)
    d=abs(x)
    wheels=abs(d-(.14+.50*low))<.14+.055*go
    stop=(abs(x-roll*.35*bank)<max(0.,.91-1.26*r))
    green=(age<2.5 or 2<s.togo<10)
    add(rgb,i,c["starboard"] if green else c["smoke"],wheels*(high==inverted)*rail*(.55+.45*go))
    add(rgb,i,c["port"],stop*(high!=inverted)*rail*(not green)*(.44+.48*go))
    taxi=abs(5*x-np.rint(5*x))<.12
    add(rgb,i,c["edge"],taxi*(d>.45*(1-altitude))*rail*(.59+.34*go))
    if age<10:
        width=.18+.57*min(1.,age/2.6)
        flare=abs(d-width)<.24
        add(rgb,i,c["starboard"] if age<2.5 else c["port"],flare*(high==second)*rail*.8)
    rgb*=s.light*(.14+.86*min(1.,max(0.,s.togo/8)))*(1-.2*hit)*(.83+.29*fan)
    # White sequenced flashers. One new pair on every note, with a
    # staggered blue afterimage. Between calls the approach keeps running.
    i,u,lamp=v["guide"],v["u"],v["lamp"]
    delta=(lamp-v["step"])%14
    bead=abs(9*(u-.02)-lamp)<.32
    scan=abs(u-(1.5-1.5*((t*.25)%1)))
    lit=(delta==0)|(scan<.085)
    tail=(delta>0)&(delta<=3)
    add(rgb,i,c["edge"],tail*bead*(.38+.35*go)*s.hero_light)
    add(rgb,i,c["xenon"],lit*(bead|v["stem"])*(.57+.63*hit)*s.hero_light)
    rgb*=min(1.,.16+3*f.energy)
