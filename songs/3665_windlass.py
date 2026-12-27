"""Tourniquet. A steel windlass turns half a revolution per squeal, biting
through a scarlet column. The kick piles up under the strap. Only thin pink
jets escape until the pin slips. The first release hits the roof, the second
forks, the third ricochets off the opposite foot. On the last drop the
band itself runs loose and cuts great black bites out of the returning flood."""
from math import sin, cos, pi, exp
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Tourniquet", "artist": "Knife Party", "bpm": 128.0, "seconds": 317}
SWATCHES = {"clot": "#bc0006", "jet": "#ff1408", "spray": "#ff7377", "steel": "#ffe9e5"}
KNOBS = {"bite": Knob(1.,.45,1.5), "pressure": Knob(1.,.4,1.6)}
PADS = {"slip": Pad("fire","steel"), "clamp": Pad("hold","clot")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Distances downstream from the two front wrists, through their
    # elbows, over the roof, down the other three uprights.
    active = np.flatnonzero(z>.03)
    paths = []
    for side in (1,-1):
        dx,dz = 1-side*x[active],1-z[active]
        crown = dx+dz+abs(y[active]-1)
        up = np.where((dx<.3)&(dz<.3),y[active]-1,crown)
        paths.append((up.astype(np.float32),crown.astype(np.float32)))
    post = np.flatnonzero(cube.posts)
    bottom = np.flatnonzero(cube.rails & (y<0) & (z>-.57))
    upper = np.flatnonzero(cube.rails & (y>0) & (z>-.57))
    return dict(score=Score(),hero=Hero("lead",290,1170),growl=Hero("bass",45,237),
                post=post,front=z[post]>0,hand=np.sign(x[post]),y=y[post],
                wire=(abs(x[post])-.89)*6+(z[post]-.89)*2,
                bottom=bottom,upper=upper,flat=np.where(abs(x)<abs(z),x,z),
                z=z,paths=paths,active=active,
                face=np.where(z>.72,1.,.48).astype(np.float32),
                t=0.,start=0,visit=0,age=999.,kick=9.,snap=9.,note=9.,low=0.,
                pitch=.5,turn=0.,goal=0.,lock=.24,step=0,jerk=0.,bolts=[],grip=0.)


def bar(d,w,edge=36):
    return np.clip((w-abs(d))*edge+.5,0,1)


def paint(rgb,i,amount,c):
    for k in range(3):
        rgb[i,k] += amount*c[k]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",290,1170),growl=Hero("bass",45,237),
                 t=0.,start=0,visit=0,age=999.,kick=9.,snap=9.,note=9.,low=0.,
                 pitch=.5,turn=0.,goal=0.,lock=.24,step=0,jerk=0.,bolts=[],grip=0.)
    h,bass = v["hero"],v["growl"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    bass.hear(f.audio,e,f.dt,s.span)
    v["t"] += dt
    v["age"] += dt
    if s.drop:
        v.update(visit=s.drops,start=e.beats)
        if f.track and f.track.phrase:
            ps = f.track.phrases
            v["visit"] = sum(p.kind=="chorus" and (j==0 or ps[j-1].kind!="chorus")
                             for j,p in enumerate(ps) if p.time<=f.track.phrase.time)
    if s.drop or f.pad["slip"].pressed:
        v.update(age=0.,goal=v["turn"]-5.,lock=0.,step=0,bolts=[0.])
    age, visit, t = v["age"], v["visit"], v["t"]
    n = e.beats-v["start"]
    release = min(1.,max(0.,(11-age)/3))
    go = max(s.drive,release)
    flip = (n//16+visit//2)%2
    sign = 1-2*flip
    path,roof = v["paths"][flip]
    split = visit==2 or (visit>=3 and n//8%2)
    red,jet,pink,steel = c["clot"],c["jet"],c["spray"],c["steel"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    k,clap = v["kick"],v["snap"]
    v["low"] += (e.rumble-v["low"])*(1-exp(-dt/.11))
    low = v["low"]
    v["jerk"] = 1. if bass.note else v["jerk"]*exp(-dt/.37)
    shove = v["jerk"]
    v["note"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.14 and v["note"]>.21):
        v.update(note=0.,pitch=h.pitch,step=v["step"]+1)
        if age>1.4:
            v["goal"] += 1 if n//8%2==0 else -1
    v["turn"] += (v["goal"]-v["turn"])*(1-exp(-dt/(.35 if age<1.4 else .087)))
    hit = max(exp(-v["note"]/.36),h.level*.58)
    grip = min(1.,max(0.,(24-s.togo)/22))
    v["grip"] += (float(f.pad["clamp"].held)-v["grip"])*(1-exp(-dt/.18))
    target = max(v["grip"],grip,(.18+.57*((v["step"]%16)/16))*(1-release))
    v["lock"] += (target-v["lock"])*(1-exp(-dt/.38))
    lock = min(.99,v["lock"]*f.knob["bite"])
    punch = f.knob["pressure"]

    # Reservoir. The bass growl clenches a fist on the floor, and the
    # kick ejects two hard scarlet slugs away from the wrist.
    i = v["bottom"]
    floor = v["flat"][i]
    near = v["z"][i]>.72
    d = np.where(near,1-sign*floor,1-floor)
    if n//8%2:
        d = abs(floor)*2
    clench = bar(d-.36-.44*(1-low),.17+.19*low+.13*shove)
    force = bar(d-.18-2.23*k,.29+.09*low)*max(0.,1.25-k)
    field = np.where(near,1.,.26+.44*go)
    paint(rgb,i,clench*field*(.46+.49*go),red)
    paint(rgb,i,force*field*(.36+.83*go),jet)
    paint(rgb,i,bar(d-.33-2.23*k,.036)*go*field,pink)

    # One wrist fills. Opposite it an inverted pressure gauge drops
    # a notch on each chirp. During the break it drains to a single line.
    i,y,front = v["post"],v["y"],v["front"]
    main = (v["hand"]==sign)&front
    other = ~main & front
    lane = v["wire"]
    pivot = .13*sin(.63*t)+.27*(v["pitch"]-.5)
    radius = (.29-.111*lock)*f.knob["bite"]
    q = y-pivot
    bottom = (q<0)&(y>-.39-.54*low-.24*go)
    thrust = bar(y+.92-min(.91,k*2.72),.36)*max(0.,1-k)
    paint(rgb,i,main*bottom*(.59+.56*low+.38*shove),red)
    paint(rgb,i,main*thrust*(.5+.84*go),jet)
    head = bar(y+.74-2.34*k,.23*(1-lock)+.055)
    leak = (q>0)&main
    paint(rgb,i,leak*head*(1-lock)*punch,pink)
    gauge = .62-.18*(v["step"]%7)-.36*shove
    paint(rgb,i,other*bar(y-gauge,.12+.13*low)*(.26+.69*go),jet)
    paint(rgb,i,other*bar(y-gauge-.19,.039)*(.25+.5*hit),steel)
    echo = (~front)&(v["hand"]!=sign)
    paint(rgb,i,echo*bar(y+.68-1.75*k,.22)*go*.62,red)

    # The snare rips across the roof. The offbeat hats prick holes in it.
    i = v["upper"]
    a = v["flat"][i]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    hat = max(0.,1-abs(phase-.5)*5)*min(1.,3*e.air)
    cut = a*sign if not split else abs(a)*2-1
    jaw = bar(cut-.77+2.6*clap,.41)*max(0.,1.11-clap)
    teeth = abs(np.sin(12*a+.82*v["step"]))<.34
    paint(rgb,i,jaw*v["face"][i]*(.31+.74*go)*(1-teeth*.8),jet)
    paint(rgb,i,teeth*hat*(.18+.53*go),pink)
    paint(rgb,i,bar(cut-.52+.23*sin(t),.19)*(.31+.54*low)*v["face"][i],red)

    # On release an advancing front follows the truss over the top.
    # Later impacts come from the opposite foot and meet it overhead.
    if e.kick and age>.39:
        v["bolts"] = v["bolts"][-2:]+[0.]
    v["bolts"] = [b+dt for b in v["bolts"] if b<2.18]
    blood = np.zeros_like(path)
    for b in v["bolts"]:
        frontedge = -1.74+3.42*b
        gap = path-frontedge
        if visit==3 and n//8%2:
            gap = abs(path-1.6)-abs(frontedge-1.6)
        wave = bar(gap,.24+.14*low+.33*release,9)
        if split:
            wave = np.maximum(wave,bar(v["paths"][1-flip][0]-frontedge,.29,11))
        strength = max(0.,1-b*.37)*(.2+.65*go+.4*release)
        np.maximum(blood,wave*strength,out=blood)
    blood *= np.where(path<0,1.,(1-.91*lock))
    j = v["active"]
    blood *= v["face"][j]
    if release:
        # Pool at the impact corner while the loose strap lashes back.
        splash = bar(roof-.52-.48*sin(age*2.28),.58+.19*low)
        blood += splash*release*.83
    paint(rgb,j,blood*punch,jet)
    if release:
        # A hard white core breaks the band. The spray travels sideways
        # after the impact, thinning to a red rim at the far corner.
        lift = min(1.,(age%2)*1.52)
        rise = bar(path+1.67-lift*1.65,.39,13)*(path<.14)
        fan = bar(roof-.18-1.63*max(0.,(age%2)-.46),.29,14)
        paint(rgb,j,(rise+.76*fan)*release,pink)
        paint(rgb,j,(path<0)*release*(.61+.38*shove),jet)
    if age<4. or (visit>=4 and go>.6):
        strap = (age*2.26)%6-1.34
        gap = path-strap
        rgb[j[abs(gap)<.29]] = 0
        paint(rgb,j,bar(gap+.28,.055)*v["face"][j]*.78,pink)
    rgb *= s.light*(1-.71*grip)
    # A dark pressure band, with a handle seen edge-on every half turn.
    i = v["post"]
    band = main&(abs(q)<radius+.043)
    if age>1.4:
        rgb[i[band]] = 0
    angle = v["turn"]*pi
    reach = (.25+.27*hit+.23*release)*cos(angle)
    along = q-.086*lane*sin(angle)
    pin = bar(along-reach*.5,abs(reach)*.5+.037)
    knob = bar(along-reach,.093+.04*hit)
    paint(rgb,i,main*np.maximum(.46*pin,knob)*(.61+.46*hit)*s.hero_light,steel)
    if age<2.:
        paint(rgb,i,other*bar(q+reach,.094)*.84,steel)
    rgb *= min(1.,.16+3*f.energy)
