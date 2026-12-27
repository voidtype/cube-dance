"""One stroke through a bound tatami roll. Wheat stalks on one front post,
a steel edge rising on the other. Mota's syllables pick out the red bindings
one by one. A cut runs from high guard to the opposite foot and hangs there
for a beat before the top slips. The kick knocks the pieces down in steps.
On the second drop two blades cross and the rolls fall in opposite directions.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Way Of The Warrior", "artist": "James Marvel, MC Mota", "bpm": 172.0, "seconds": 293}
SWATCHES = {"wheat":"#ffb434", "reed":"#a44708", "seal":"#ff1003",
            "steel":"#6688a8", "edge":"#e0faff"}
KNOBS = {"slip": Knob(1,.25,1.45), "blade": Knob(1,.4,1.6)}
PADS = {"cleave": Pad("fire","edge"), "twins": Pad("toggle","seal")}


def restart(v):
    v.update(hero=Hero("voice",280,820), age=99., hand=1, beat=0, kick=8.,
             cut=9., syll=8., cord=2, t=0., fall=0., count=0, step=0, chapter=0)


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    i = np.flatnonzero((z>0)&(cube.posts|cube.corners))
    r = np.flatnonzero(cube.rails)
    rear = np.flatnonzero(cube.posts&(z<0))
    # Coordinates of both possible diagonal strokes, unrolled over the front.
    rim = np.flatnonzero((z>.72)&(cube.posts|cube.corners|(cube.rails&(abs(x)<abs(z)))))
    v = dict(score=Score(), i=i, right=x[i]>0, y=(y[i]+1)*.5,
             slope=((z[i]-.91)*.51+(abs(x[i])-.91)*.23),
             fibre=(.42+.58*a.lane[i]).astype(np.float32), grain=a.grain[i],
             r=r, top=y[r]>0, face=abs(x[r])<abs(z[r]), close=z[r]>0,
             u=np.where(abs(x[r])<abs(z[r]),x[r],z[r]), dust=a.grain[r],
             rim=rim, down=(1-y[rim])*.5, across=x[rim]*.5,
             rear=rear, ry=(1+y[rear])*.5, rx=x[rear]>0)
    restart(v)
    return v


def paint(rgb, i, c, a):
    j = np.flatnonzero(a>.01)
    power,led = a[j].astype(np.float32,copy=False),i[j]
    for k in range(3):
        rgb[led,k] += c[k]*power


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        restart(v)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["age"] += b
    v["kick"] += b
    v["cut"] += b
    v["syll"] += b
    if e.beat:
        v["beat"] += 1
    if s.drop or f.pad["cleave"].pressed:
        if s.drop:
            v["chapter"] = s.drops
            if f.track and f.track.phrase:
                parts = f.track.phrases
                v["chapter"] = max(s.drops, sum(p.kind=="chorus" and
                    (j==0 or parts[j-1].kind!="chorus") and p.time<=(f.track.elapsed or 0)+.25*s.span
                    for j,p in enumerate(parts)))
        v.update(age=0., beat=0, hand=-1 if v["chapter"]%2==0 else 1, step=0, cut=0., kick=0.)
    t,age,n = v["t"],v["age"],v["beat"]
    opening = age<1.08
    twin = (v["chapter"]>=2 and s.storm>.46) or f.pad["twins"].active
    blast = min(1.,max(0.,(12-age)/4))
    drive = max(s.drive,blast)
    fight = s.storm>.52 and s.drops>0
    act = (n//32 + int(twin))%4
    if e.kick and age>1.3:
        v["kick"] = 0.
        v["step"] += 1
    if e.snap and age>2:
        v["cut"],v["hand"] = 0.,-v["hand"]
    if h.note and not opening:
        v["count"] += 1
        v["cord"] = (v["cord"]+1+int(3*h.pitch))%5
        v["syll"] = 0.
    k,cut = v["kick"],v["cut"]
    side = 1 if (n//16+max(1,v["chapter"]))%2 else -1
    kick = max(0.,1-k/.88) if not opening else 0.
    bass = 0.8 if opening else e.rumble
    v["fall"] += (v["step"]-v["fall"])*(1-np.exp(-b/.15))
    # The slanted seam cuts across the actual rods of the post. Only the
    # detached top slides sideways, one strip after another, onto the sill.
    i,right,y = v["i"],v["right"],v["y"]
    home = right==(side>0)
    slip = min(1.,max(0.,(age-1.08)/1.34))**2
    move = slip*f.knob["slip"] if age<3.3 else 0.
    slant = v["slope"]*v["hand"]
    high = y>.53+slant
    split = abs(y-.53-slant)
    shade = np.where(home,1.,1. if twin else .62 if drive>.48 and n>=8 and (fight or n//8%2) else 0.).astype(np.float32)
    height = y+slant*.42
    if age<3.3:
        shade *= (~high)|(v["fibre"]>move*.85)
        height += high*move*.42
        shade *= split>.027+.13*move
    elif fight or drive>.48:
        # Successive cuts leave slices. They settle a notch on each kick.
        fall = v["fall"]*.19 + .13*kick
        if act==1:
            fall = np.where(right,fall,-fall)
        elif act==2:
            height = np.abs(height-.5)*1.48
        elif act==3:
            fall += .14*np.sin(2*np.pi*y+v["fall"])
        height = height+fall
        chunks = height*(3+n//8%2)
        shade *= np.abs(chunks-np.rint(chunks))>.113+.065*kick
    hue = (.4+.34*drive+.22*blast)*shade*v["fibre"]
    twine = abs(height*5-np.rint(height*5))
    cord = twine<.092+.09*bass
    paint(rgb,i,c["wheat"],(~cord)*hue*(.82+.18*v["grain"]))
    paint(rgb,i,c["seal"],cord*shade*(.68+.54*bass))
    paint(rgb,i,c["edge"],(split<.027)*float(age<3.3)*(.95-.48*slip)*(home|twin))
    # Raise the blade on the free post. A cool glint inches up the steel.
    guard = min(1.,1-s.togo/40) if s.togo<40 else .43+.33*np.sin(t*.12)
    if age>3 and not twin:
        steel = abs(y-(.2+.59*guard))
        paint(rgb,i,c["steel"],(~home)*(steel<.26)*(1-.74*shade)*.61)
        paint(rgb,i,c["edge"],(~home)*(steel<.046)*.76)
    # Sill lacquer rolls apart under each footfall. Falling straw catches
    # on the lower rail. The bass opens the two shutters above the mat.
    r,u,top,face = v["r"],v["u"],v["top"],v["face"]
    near = face&v["close"]
    x = u*side
    floor = np.abs(abs(u)-(.16+.69*(1-kick)))
    kickline = (floor<.105+.19*kick)*(~top)*(near|(~face & (u>.31)))
    paint(rgb,r,c["seal"],kickline*(.33+.8*kick)*drive)
    edge = .12+.51*bass
    shutters = (abs(x)<edge)&(abs(x)>.075)&top
    if act%2:
        shutters = (abs(x)>(1-edge))&top
    paint(rgb,r,c["reed"],shutters*near*(.34+.6*drive))
    paint(rgb,r,c["seal"],shutters*(~face)*(u>.36)*(.22+.6*drive))
    if blast:
        # Two rails show the reflected sword sliding out of the cut.
        reflection = (abs(u-.48+.64*move)<.38)&(~face)&(top==twin)
        paint(rgb,r,c["steel"],reflection*blast*.76)
    if age<3.3:
        fragments = abs(x+.92-.95*move)
        paint(rgb,r,c["wheat"],near*(~top)*(fragments<.52)*(.35+.6*slip))
    elif drive>.25:
        chips = (abs(x+.54-.31*np.sin(t))<.34+.25*kick)&(~top)&near
        paint(rgb,r,c["wheat"],chips*(v["dust"]<.43+.37*kick)*drive)
    if fight and (twin or act==2):
        path = v["ry"]+np.where(v["rx"],1.,-1.)*.2*v["fall"]
        paint(rgb,v["rear"],c["reed"],(abs(path*3-np.rint(path*3))<.092)*.56*drive)
    # The sword hangs for a beat in the cut. After that each snare draws
    # the bright leading edge and leaves a long dim spine of blued steel.
    if cut<1.12:
        stroke = min(.98,cut*4.8) if opening else cut*1.87
        for hand in ((1,-1) if twin else (v["hand"],)):
            d = v["down"]+.5+hand*v["across"]
            behind = stroke*2+.19-d
            strength = (1. if opening else max(.0,1-cut*.92))*(.35+.65*drive)
            blade = (behind>0)&(behind<(1.15 if opening else .76)*f.knob["blade"])
            paint(rgb,v["rim"],c["steel"],blade*(.52 if opening else .33)*strength)
            paint(rgb,v["rim"],c["edge"],(abs(behind-.22)<.116)*strength*(.85 if opening else .56))
    build = .32+.68*max(0.,min(1.,s.togo/8))
    rgb *= s.light*build
    # The voice stamps a vermilion seal across the binding, ivory at its centre.
    if not opening:
        hit = max(.68*h.level,np.exp(-v["syll"]/.51))
        mark = abs(y-(v["cord"]+.5)/5-slant)
        pick = home if not fight else (right==bool(v["count"]%2)) | twin
        stamp = pick*hit*s.hero_light
        paint(rgb,i,c["seal"],(mark<.145)*stamp*.82)
        paint(rgb,i,c["edge"],(mark<.052)*stamp*.66)
    rgb *= min(1.,.17+3.9*f.energy)*(.76+.17*blast)
