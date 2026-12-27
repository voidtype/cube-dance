"""Four lifetimes to fly home. A cream egg between two leaves on the front
hatches a monarch. Each whistle opens its wings and nudges it further.
It settles, leaving a dot for the next generation. At the drop every dot
hatches at once. On the return journey two migrations meet over the crowd."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Love Generation - Radio Edit", "artist":"Bob Sinclar/Gary Pine", "bpm":128.0, "seconds":218}
SWATCHES = {"leaf":"#18b337","monarch":"#ff3400","sun":"#ff8d00","egg":"#fff6bf"}
KNOBS = {"wings":Knob(1.,.58,1.42),"breeze":Knob(1.,.25,1.8)}
PADS = {"hatch":Pad("fire","sun"),"return":Pad("toggle","leaf")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    # Project the four corners onto the path so a pair of wings can turn
    # from the sill to the post without disappearing in the join.
    m=np.maximum(abs(x),abs(y))
    X,Y=x/m,y/m
    arc=np.where(abs(X)>abs(Y),np.sign(X)*(2+Y),np.where(Y>0,4-X,X))
    front=np.flatnonzero(z>.78)
    branch=np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    back=np.flatnonzero((z<-.78)&~cube.corners)
    # Give each parallel strip its own wing contour.
    rib=np.where(m>.94,1.,np.where(m>.86,.77,.54)).astype(np.float32)
    return dict(score=Score(),hero=Hero("lead",540,1340),front=front,back=back,branch=branch,
                rib=rib,arc=arc.astype(np.float32),z=z,x=x,y=y,
                speck=cube.rng.random(cube.n)<.24,stage=0,egg=0,flap=0.,heading=1,
                flight=0.,age=9.,pitch=.45,ink=np.zeros(8,np.float32),kick=9.,clap=9.,
                tail=0.,wind=0.,bloom=99.,start=0,way=1,low=0.,burst=0.)


def dab(rgb,i,c,a):
    j=np.flatnonzero(a>.01)
    rgb[i[j]]+=c*a[j,None]


def wrap(d):
    return d-8*np.rint(d*.125)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",540,1340),stage=0,egg=0,flap=0.,heading=1,flight=0.,
                 age=9.,pitch=.45,kick=9.,clap=9.,tail=0.,wind=0.,bloom=99.,
                 start=0,way=1,low=0.,burst=0.)
        v["ink"].fill(0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop or f.pad["hatch"].pressed:
        v.update(bloom=0.,start=e.beats,wind=0.,burst=1.,stage=v["stage"]+1)
        v["ink"].fill(1.)
    age=v["bloom"]
    v["bloom"]+=b
    n=e.beats-v["start"]
    scene=(n//32+v["stage"])%5
    twin=v["stage"]%2==0 and v["stage"]>0
    hatch=max(0.,min(1.,(11-age)/3))
    go=max(s.drive,hatch)
    v["burst"]+=(go*max(hatch,min(1.,.05+s.opened/16))-v["burst"])*(1-np.exp(-b/1.6))
    flock=v["burst"]
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.18))
    low=v["low"]
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    kick=max(0.,1-v["kick"]/.84)
    clap=max(0.,1-v["clap"]/.95)
    v["age"]+=b
    note=h.note or (h.on and v["age"]>.22 and abs(h.pitch-v["pitch"])>.098)
    if note:
        v.update(age=0.,pitch=h.pitch)
    whistle=max(np.exp(-v["age"]/.35),h.level)
    way=-1 if f.pad["return"].active else 1
    if e.beat and n%16==0:
        v["way"]=-1 if scene in (2,4) and n%32==16 else 1
    v["flap"]+=b*(.44+.49*flock+.12*h.level)
    v["wind"]+=b*(.11+.28*flock+.24*hatch)*v["way"]*way*f.knob["breeze"]
    v["tail"]+=b
    # Just before handing over, fold right down to a spot. Take off from
    # that same spot with the next whistle. Four handovers make a lap.
    if v["flight"]<1.:
        v["flight"]=min(1.,v["flight"]+b*(.119+.112*go+.11*h.level)+.105*note)
        if v["flight"]>=1.:
            v["egg"]=(v["egg"]+2*v["heading"])%8
            v["ink"][v["egg"]]=1.
            v["tail"]=0.
    elif v["tail"]>.46 and (note or v["tail"]>1.6):
        v["flight"]=0.
        v["heading"]=way
    t=v["flight"]
    fwd=t*t*(3-2*t)
    q=(v["egg"]+2*v["heading"]*fwd if t<1 else v["egg"])%8
    v["ink"]*=np.exp(-b/22)
    v["ink"][v["egg"]]=1.
    # Branches in perspective. Leaves open in pairs from a dark vein
    # on each bass swell. Kicks shake the lower boughs towards the front,
    # claps scatter flecks of pollen back through the upper ones.
    i=v["branch"]
    z,x,y=v["z"][i],v["x"][i],v["y"][i]
    p=z+.12*x*np.sin(v["flap"]*2.1)+.32*(n//8%2)-.14
    leaf=abs(p*1.47-np.rint(p*1.47))
    leaves=(leaf>.075)&(leaf<.16+.15*low)
    light=np.where(z>0,1.,.48)*(.27+.66*flock)
    dab(rgb,i,c["leaf"],leaves*light*(.55+.43*low))
    jump=abs(z-.8+1.63*kick)
    scatter=abs(z+.8-1.6*clap)
    dab(rgb,i,c["sun"],(y<0)*(jump<.32)*kick*go)
    dab(rgb,i,c["egg"],(y>0)*(scatter<.39)*(.27+.73*v["speck"][i])*clap*go)
    # Each old resting place leaves a sprig and an egg.
    i=v["front"]
    u,r=v["arc"][i],v["rib"][i]
    site=np.rint(u).astype(int)%8
    dist=abs(u-np.rint(u))
    mark=v["ink"][site]
    sprig=(dist>.09)&(dist<(.21+.14*low)*r)
    dab(rgb,i,c["leaf"],sprig*mark*(.67+.27*low)*(1-.67*hatch))
    dab(rgb,i,c["egg"],(dist<.045)*mark*.80*(1-.86*hatch))
    # The flock. On long choruses the mass breaks into two streams,
    # comes to roost on the lintel, then dives from both upper corners.
    wind=v["wind"]
    if scene==0:
        trail=abs(wrap(u-4)) - wind
    elif scene==2 or twin:
        trail=abs(wrap(u)) - wind
    elif scene==3:
        trail=u-.49*np.sin(wind*2.6+np.rint(u)*.88)
    elif scene==4:
        trail=abs(abs(wrap(u))-2.)+wind
    else:
        trail=u-wind
    spacing=1. if hatch or n//16%2 else 1.60
    group=np.rint(trail/spacing)
    d=abs(trail-spacing*group)
    open_=.5+.5*np.cos(6.283*v["flap"]+group*(1.3-.9*hatch))
    size=(.095+.115*open_+.078*low+.08*hatch)*r*f.knob["wings"]
    wing=(d>.044)&(d<size)
    pale=(d>size*.74)&v["speck"][i]
    dab(rgb,i,c["monarch"],wing*(.4+.28*open_+.25*hatch)*flock)
    dab(rgb,i,c["sun"],wing*(d<size*.55)*flock*.58)
    dab(rgb,i,c["egg"],wing*pale*flock*.89)
    # A second, much smaller generation in the distance.
    j=v["back"]
    w=v["arc"][j]*.75+wind*.52
    far=abs(w-np.rint(w))
    dab(rgb,j,c["monarch"],(far>.025)*(far<.145)*flock*(.32+.31*hatch)*(v["rib"][j]>.7))
    # Kicks open the lower pair, claps fold the upper pair over the roof.
    base=abs(abs(wrap(u))-(.43+1.25*(1-kick)))
    top=abs(abs(wrap(u-4))-(.36+1.48*(1-clap)))
    dab(rgb,i,c["sun"],(base<.33*r)*kick*go)
    dab(rgb,i,c["leaf"],(top<.325*r)*clap*go)
    rgb*=s.light*(.2+.8*np.clip(s.togo/8,0,1))
    # Monarch in front, with a cream thorax and a dark, spotted border.
    # Each clear note snaps both wings wide, even in a glide.
    gap=abs(wrap(u-q))
    spread=.5+.5*np.sin(6.283*v["flap"])
    radius=(.51+.48*spread+.42*whistle)*f.knob["wings"]
    radius*=.13+.87*min(1.,4.5*min(t,1-t))
    width=radius*r*(1+.18*np.sign(wrap(u-q))*(2*v["pitch"]-1))
    power=s.hero_light
    rgb[i]*=(1-.99*(gap<width+.24))[:,None]
    a=(gap>.155)&(gap<width)
    dab(rgb,i,c["monarch"],a*power*1.23)
    dab(rgb,i,c["sun"],a*(gap<width*.47)*(.37+.6*whistle)*power)
    dab(rgb,i,c["egg"],((gap<.075)|(a&(gap>width*.84)&v["speck"][i]))*power*(.73+.4*whistle))
    rgb*=min(1.,.17+3.1*f.energy)
