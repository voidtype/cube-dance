"""Don't you dare. The high voice pokes a white fingernail into warning tape.
The sub stretches the stripes, a kick knocks on the sill and the snare cracks a
reel. At the drop the tear runs outwards, whips round both corners and lashes
down the posts. After the break the floor tears upwards to meet it."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Don't You - State of Mind Remix", "artist": "Black Sun Empire, State of Mind", "bpm": 174.0, "seconds": 354}
SWATCHES = {"tape": "#ffaf00", "tear": "#fff7c2", "finger": "#ff0536", "bruise": "#a60220", "nail": "#c4faff"}
KNOBS = {"stretch": Knob(1,.55,1.6), "reach": Knob(1,.55,1.4)}
PADS = {"rip": Pad("fire","tape"), "two hands": Pad("toggle","finger")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Two equal paths from the top seam, round the shoulders, to the sill.
    u = np.where(cube.posts, 1-y*.5, np.where(y>0, abs(x)*.5, 2-abs(x)*.5))
    u[cube.corners] = (1-.5*y+.5*np.sign(y)*(abs(x)-1))[cube.corners]
    face = (z>0) & ~((abs(z)<abs(x)) & cube.rails)
    side = cube.rails & (abs(z)<abs(x))
    return dict(score=Score(), hero=Hero("voice",325,860), u=u, x=x, y=y, z=z, face=face,
                front=np.flatnonzero(face), depth=np.flatnonzero(side),
                side=side, seam=.045*np.sign(x)*(1-abs(z))*5, cross=cube.diagonals,
                hand=1, aim=1.45, tip=1.45, hit=9., kick=9., rip=99.,
                slap=9., end=1, t=0., stretch=0., roll=0., start=0, drop=0)


def ink(rgb, tone, a, where=None):
    i = np.flatnonzero(a>.018)
    j = i if where is None else where[i]
    scale = a[i].astype(np.float32)
    for k in range(3):
        rgb[j,k] += tone[k]*scale


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hit=9.,kick=9.,slap=9.,rip=99.,start=0,drop=0,hero=Hero("voice",325,860))
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,drop=s.drops)
        if f.track and f.track.phrase:
            v["drop"]=sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                          for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1)
    n=e.beats-v["start"]
    if s.drop or f.pad["rip"].pressed:
        v["rip"]=0.
    else:
        v["rip"]+=b
    v["t"]+=b
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["slap"]=0. if e.snap else v["slap"]+b
    if e.snap:
        v["end"]*=-1
    v["hit"]+=b
    if h.note:
        v["hand"]*=-1
        v.update(aim=1.36-.9*h.pitch,hit=0.)
    r,t=v["rip"],v["t"]
    burst=max(0.,min(1.,(11-r)/3))
    go=max(burst,s.drive)
    torn=burst>0 or (s.drops and s.storm>.58 and s.drive>.35)
    double=v["drop"]>=2 and torn
    act=s.scene%4
    x,y,z,u=v["x"],v["y"],v["z"],v["u"]
    face,side=v["face"],v["side"]
    low=min(1.,e.rumble)
    v["stretch"]+=(low-v["stretch"])*(1-np.exp(-b/.18))
    bass=v["stretch"]
    v["roll"]+=b*(.14+.55*bass*go)*(-1 if n//8%2 else 1)
    jab=max(h.level,np.exp(-v["hit"]/.42))
    target=1.46-(1.54-v["aim"])*f.knob["reach"]*(.68+.32*jab)
    if not torn:
        target-=.29*(1-np.cos(.53*t))*(1-.7*jab)
    v["tip"]+=(target-v["tip"])*(1-np.exp(-b/.085))
    tip=v["tip"]
    # The two halves recoil with a damped bounce. Later one lags the other,
    # or the snare pins one end and only its twin can move.
    front=v["front"]
    xf,uf,seam=x[front],u[front],v["seam"][front]
    if torn:
        offset=(xf<0)*(.8 if n//8%2 else 0.)
        if act==1:
            offset=(xf>0)*np.pi
        lag=r*(1.54 if act!=3 else 2.36)+offset
        cut=.76+.43*np.sin(lag)+.2*bass
        if act==2:
            cut=np.where(xf*v["end"]>0, .47+.25*e.crack,cut)
        if r<2:
            cut=1.4*(1-np.exp(-r*2.5))+.22*np.sin(5*r)
        reach=.8+.34*bass+.2*burst
    else:
        cut=.0
        reach=.61+.18*go+.17*e.lift+.13*jab*(xf*v["hand"]>0)
    pitch=(4.8-1.4*bass)/f.knob["stretch"]
    for reverse in range(1+int(double)):
        gap=(2-uf if reverse else uf)-cut
        stripe=(gap*pitch+seam+v["roll"])%1.
        tape=(gap>=0)&(gap<reach)
        ink(rgb,c["tape"],tape*(stripe<.53)*(.55+.22*go+.21*burst),front)
        if torn:
            ink(rgb,c["tear"],tape*(gap<.14)*.95,front)
        else:
            ink(rgb,c["finger"],tape*(gap>reach-.08)*.8,front)
    # Snare spins the reels. Bass pays out lengths of striped stock along
    # the depth rails, the kick punches twin red knuckles across the floor.
    j=v["depth"]
    d=(1-z[j])*.5
    active=(x*v["end"]>0)^(y<0)
    pull=(d*4.5-v["roll"]*np.sign(x[j]*y[j]))%1.
    ink(rgb,c["tape"],(pull<.45)*(d<.09+.48*bass+.1*burst)*(active[j] | (burst>.5))*(.24+.47*go),j)
    ink(rgb,c["finger"],(pull>.78)*(d<.17+.38*bass)*~active[j]*go*.72,j)
    snap=v["slap"]
    whip=abs(d-1.42*snap)<.24
    ink(rgb,c["tear"],active[j]*whip*(.24+.68*go),j)
    hub=f.cube.corners & (active ^ bool(n//16%2))
    ink(rgb,c["finger"],hub*v["cross"]*(.2+.43*bass+.35*e.crack)*(.28+.72*go))
    kick=v["kick"]
    floor=(y<0)&f.cube.rails&~side
    knuckle=abs(abs(x)-min(.9,1.75*kick))
    ink(rgb,c["finger"],floor*(knuckle<.23+.06*low)*(kick<.84)*(.45+.5*go)*np.where(z>0,1.,go*.62))
    ink(rgb,c["bruise"],floor*(abs(x)<.06+.38*bass)*(z>0)*(.42+.45*go))
    if burst or (torn and n//16%2):
        back=(z<0)&f.cube.posts
        ink(rgb,c["tape"],back*(abs(y-.46*np.sin(t*1.3+x))<.43)*(.38+.43*burst))
    rgb*=s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1-.17*jab)
    # Pale nail on the end of a red finger. Punch a black outline through
    # the tape so even a short syllable has a distinct leading edge.
    both=f.pad["two hands"].active or double or (torn and n//8%2)
    gap=u-tip
    finger=face&(gap>-.06)&(gap<.38+.14*jab)
    if not both:
        finger &= x*v["hand"]>0
    rgb[finger]*=.08
    ink(rgb,c["finger"],finger*(gap>.14)*(.55+.45*jab)*s.hero_light)
    ink(rgb,c["nail"],finger*(gap>=0)*(gap<.14)*(.42+.76*jab)*s.hero_light)
    rgb*=min(1.,.21+3*f.energy)
