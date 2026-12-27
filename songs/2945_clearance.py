"""Headroom. A scarlet and white clearance bar sways on two chains above a
lorry. Growls shove the cab forward, kicks punch the twin headlamps through
the dark, snares whip the chains. The first impact unhooks one end. The next
drags the bar down a post and rolls the steel roof off in a shower of sparks.
On the return both halves break free and ski out under the wheels.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Headroom", "artist": "Audio", "bpm": 174.0, "seconds": 336}
SWATCHES = {"stop": "#ff0804", "paint": "#fff5df", "steel": "#648592", "tail": "#ac0013"}
KNOBS = {"swing": Knob(1., .1, 1.8), "rev": Knob(1., .4, 1.7)}
PADS = {"smash": Pad("fire","stop"), "brakes": Pad("hold","tail")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Unfold the front from the middle of the lintel towards each wheel.
    i = np.flatnonzero(z>.68)
    a,b = x[i],y[i]
    u = np.where(b>=np.abs(a),a,np.sign(a)*np.where(-b>np.abs(a),4-np.abs(a),2-b))
    bevel = .51*(np.maximum(np.abs(a),np.abs(b))-z[i])
    post = np.flatnonzero(cube.posts & (z>0))
    k = np.flatnonzero(np.abs(z)<=.68)
    foot = np.flatnonzero((z>.68)&(y<-.68))
    return dict(score=Score(),growl=Hero("bass",58,250),front=i,u=u,bevel=bevel,
                grain=cube.rng.random(len(i)).astype(np.float32),diag=cube.diagonals[i],
                post=post, side=np.sign(x[post]), high=y[post],
                road=k, depth=z[k], roof=y[k]>0, bank=np.sign(x[k]),
                foot=foot, across=x[foot], lamp=(np.abs(y[foot])-z[foot]),
                after=np.zeros((cube.n,3),np.float32),
                kick=9.,jerk=9.,crash=99.,rev=9., lean=0.,speed=0.,low=0.,
                travel=0., t=0.,hit=1, stage=0,start=0)


def add(rgb,i,c,a):
    hot=np.flatnonzero(a>.012)
    if hot.size:
        rgb[i[hot]] += a[hot,None]*c


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v["after"].fill(0)
        v.update(growl=Hero("bass",58,250),kick=9.,jerk=9.,crash=99.,rev=9.,
                 speed=0.,lean=0.,low=0.,travel=0.,stage=0,start=0)
    h=v["growl"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["t"]+=b
    for key in ("kick","jerk","crash","rev"):
        v[key]+=b
    if h.note:
        v["rev"]=0.
        v["speed"]+=v["hit"]*(.46+.81*h.level)
    if e.kick:
        v["kick"]=0.
    if e.snap:
        v["jerk"]=0.
        v["hit"]*=-1
        v["speed"]+=1.2*v["hit"]
    if s.drop or f.pad["smash"].pressed:
        step=s.drops
        if s.drop and f.track and f.track.phrase:
            parts=f.track.phrases
            step=sum(p.kind=="chorus" and (not j or parts[j-1].kind!="chorus")
                     for j,p in enumerate(parts) if p.time<=(f.track.elapsed or 0))
        v.update(stage=max(1,step),start=e.beats,crash=0.,kick=0.,jerk=0.,speed=2.6,lean=0.)
    if s.calm>6 and v["crash"]>12:
        v.update(stage=0,crash=99.)
    n=e.beats-v["start"]
    age, stage, t=v["crash"],v["stage"],v["t"]
    rush=max(0.,min(1.,(11-age)*.5))
    go=max(s.drive,rush)
    turn=1 if n//8%2==0 else -1
    brakes=f.pad["brakes"].held
    v["low"]+=(max(h.level,e.rumble)-v["low"])*(1-np.exp(-b/.16))
    low=v["low"]
    k,j=v["kick"],v["jerk"]
    roar=max(np.exp(-v["rev"]/.56),low)
    v["travel"]+=b*(.09+.24*go+.51*low)*(-.4 if brakes else 1)*f.knob["rev"]
    v["speed"]=(v["speed"]-2.8*v["lean"]*b)*np.exp(-.59*b)
    v["lean"]+=v["speed"]*b
    lean=np.tanh(v["lean"])*f.knob["swing"]
    # Front axle and rear lights. On a kick the headlamps flare apart and rebound.
    i,x=v["foot"],v["across"]
    centre=.56+.30*np.exp(-k/.43)+.066*np.sin(t*1.5)
    r=np.abs(np.abs(x)-centre)
    bumper=(np.abs(x)<.37+.16*low)&(v["lamp"]>.04)
    add(rgb,i,c["steel"],bumper*(.39+.43*low))
    add(rgb,i,c["tail"],(r<.27)*(.62+.52*go))
    beam=np.abs(np.abs(x)-centre-v["lamp"]*.31)
    add(rgb,i,c["stop"] if brakes else c["paint"],(beam<.107+.11*np.exp(-k/.44))*(.29+.49*np.exp(-k/.75)+.13*rush))
    # The rear wheels and sheeting slide towards the crowd. A scrape follows
    # a different seam on each pass, left, right, or both on the last pass.
    i,z,top=v["road"],v["depth"],v["roof"]
    pos=v["travel"]
    distance=(z-pos+.19*v["bank"]*turn)
    wheel=np.abs(distance-np.rint(distance))
    add(rgb,i,c["tail"],(~top)*(wheel<.106+.049*low)*(.61+.69*go))
    nose=-.57+1.13*roar
    peel=top & ((v["bank"]==turn)|(stage>=3))
    if stage:
        ridge=np.abs(z-.62*np.cos(1.82*age+v["bank"]*1.46))
        add(rgb,i,c["steel"],peel*(ridge<.32)*(.46+.52*go))
        add(rgb,i,c["paint"],peel*(ridge<.14)*rush)
    else:
        add(rgb,i,c["steel"],top*(np.abs(z-nose)<.165)*(.44+.44*low))
    # Two hanging chains. On the snare the kickback races to the bottom link.
    i,y,side=v["post"],v["high"],v["side"]
    length=.62+.33*side*lean+.48*low+.29*go
    link=np.sin(18*y+side*lean*2+4*np.exp(-j/.55))>.22
    add(rgb,i,c["steel"],link*(1-y<length)*(.54+.49*go))
    if j<1.25:
        lash=np.abs(y-.78+1.36*j+.16*side*turn)
        add(rgb,i,c["paint"],(lash<.19)*(.31+.32*go)*min(1.,(1.25-j)*3))
    # Cab pillars surge upward together. The return stroke is black.
    height=-.56+.96*roar+.15*np.sin(pos*3.14)*side
    pillar=(y<height)&(y>height-.27-.16*go)
    add(rgb,i,c["stop"],pillar*(.49+.51*go))
    add(rgb,i,c["paint"],pillar*(height-y<.067)*roar)
    shade=.18+.82*min(1.,max(0.,s.togo/9))
    rgb*=shade*s.light

    # The bar pivots around the front corners and folds down the sides.
    i,u=v["front"],v["u"]
    gap=.51*lean+.16*np.sin(.41*t)
    split=stage>=3 or (stage==2 and s.scene%3==2)
    if stage==1:
        gap+=1.14*np.sin(min(age,4.)*.82) if age<4 else .77*np.sin((age-4)*.52)
    elif stage>=2:
        arc=1-np.cos(min(age,4.6)*np.pi/4.6)
        gap=gap*.47+turn*(1.09*arc if age<4.6 else 1.25+.93*np.cos(.51*(age-4.6)))
    if split:
        q=np.abs(u)-abs(gap)
    else:
        q=u-gap
    bar=((q>=0)&(q<1.03)) if split else (np.abs(q)<1.03)
    stripe=np.sin(9.2*(q+v["bevel"]))>0
    # Keep the enamel unbroken on the near face, with black clearance on both sides.
    rgb[i[bar]]*=.06
    level=(.56+.15*roar+.26*rush)*s.hero_light*(.23+.77*shade)
    add(rgb,i,c["stop"],bar*stripe*level*1.17)
    add(rgb,i,c["paint"],bar*(~stripe)*level*.74)
    if stage:
        # White shavings fly off the moving contact, thinning to a red wake.
        point=np.abs(q-1.04) if split else np.abs(q+turn*1.04)
        debris=point-.33*np.sin(v["grain"]*29+age*4.8)
        hot=(debris<.32+.21*roar)&(~bar)
        add(rgb,i,c["stop"],hot*(.55+.44*go)*s.light*shade)
        add(rgb,i,c["paint"],hot*(v["grain"]>.58)*(.35+.45*rush+.19*e.air)*s.light*shade)
        add(rgb,i,c["stop"],v["diag"]*rush*.73)
    # Smooth the hard overlaps of headlamps, sparks and paint on the same corner.
    np.minimum(rgb,.84,out=rgb)
    rgb*=min(1.,.17+3*f.energy)
    v["after"] += (rgb-v["after"])*(1-np.exp(-b/.12))
    rgb[:] = v["after"]
