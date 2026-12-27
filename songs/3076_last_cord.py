"""Get Free. A whale rolls under a tightening orange ghost net. A white dive
lamp works up one cord at a time. Her voice opens a pale line from the centre
of the roof that runs down the posts and cuts the mesh. When the last cord
snaps the flukes slap flat, orange knots fly apart and the whale breaches
through green foam. The second breach corkscrews, flukes chasing the head.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Get Free - Andy C Remix", "artist":"Major Lazer", "bpm":176.0, "seconds":331}
SWATCHES = {"night":"#0923aa", "back":"#095dfa", "cord":"#ff5207",
            "lamp":"#fff3d9", "foam":"#06ffac", "spray":"#c0fff5"}
KNOBS = {"tension":Knob(1.,.55,1.48), "leap":Knob(1.,.68,1.3)}
PADS = {"snip":Pad("fire","lamp"), "breach":Pad("fire","foam")}


def setup(cube):
    x,y,z = (cube.xyz/1.30).astype(np.float32).T
    # Work mostly on the audience face. Let the depth beams carry the
    # escaping knots and the spray into the other three sides.
    u = np.where(cube.posts,np.sign(x)*(2-y),np.where(y>0,x,np.sign(x)*(4-abs(x))))
    u = np.where(cube.corners,np.sign(x)*np.where(y>0,1.,3.),u).astype(np.float32)
    face = cube.posts | cube.corners | (abs(x)<abs(z))
    i = np.flatnonzero(face & (z>0))
    j = np.flatnonzero(~(face & (z>0)))
    return dict(hero=Hero("voice",314,950),score=Score(),x=x,y=y,z=z,
                front=i,far=j, arc=u[i],across=abs(u[i]),cross=cube.diagonals[i],
                grain=cube.rng.random(cube.n).astype(np.float32),
                skew=(.067*cube.normals[:,0]+.045*cube.normals[:,1]).astype(np.float32),
                rear=np.where(z[j]>0,.77,.43).astype(np.float32),
                time=0.,note=9.,release=9.,kick=9.,snap=9.,cut=9.,jump=99.,
                side=1,aim=.56,beam=.56,roll=1,low=0.,start=0,number=0)


def ink(rgb,i,col,a):
    k = np.flatnonzero(a>.015)
    rgb[i[k]] += a[k,None]*col


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",314,950),time=0.,note=9.,release=9.,kick=9.,
                 snap=9.,cut=9.,jump=99.,start=0,number=0,low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    for w in ("kick","snap","cut","jump","time","note"):
        v[w] += b
    if s.drop:
        v.update(start=e.beats,number=s.drops)
    if s.drop or f.pad["breach"].pressed:
        v["jump"] = 0.
    if h.note or f.pad["snip"].pressed:
        v.update(note=0.,release=0.,side=-v["side"],aim=.64+1.92*h.pitch)
    if not h.on:
        v["release"] += b
    if e.snap or f.pad["snip"].pressed:
        v.update(snap=0.,cut=0.,beam=v["side"]*v["aim"])
    if e.kick or s.drop:
        v.update(kick=0.,roll=-v["roll"])
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.17))
    low,t = v["low"],v["time"]
    k,p = v["kick"],v["snap"]
    tail = np.exp(-k/.47)
    n = e.beats-v["start"]
    act = n//32%3
    jump = v["jump"]
    burst = np.clip((10-jump)/2,0,1)
    drive = max(burst,s.drive)
    free = jump<13 or (v["number"] and s.storm>.56 and s.calm<5)
    twist = (v["number"]==2) ^ bool(n//16%2)
    # A slow breath against the net, a fast arch in the clear.
    i,j = v["front"],v["far"]
    u,d = v["arc"],v["across"]
    x,y = v["x"][i],v["y"][i]
    a = .14*np.sin(.78*t)+.1*low
    breathe = .13*np.sin(.39*t)+.16*h.level
    lean = .21*np.sin(.4*t) if not free else .27*np.sin(jump*1.57)
    if free:
        cycle = (jump/(8 if act==0 else 4 if act==1 else 6))%1
        height = 4*cycle*(1-cycle)
        centre = -.83+2.04*height*f.knob["leap"]
        if twist:
            centre = centre-.54*np.sin(jump*1.57)*x
    else:
        centre = -.82+breathe
    # The backbone has two tapered ends and a moving highlight where
    # it breaks the surface. The dark underbelly sinks on each kick.
    ridge = y-centre-lean*x+.18*x*x+.21*tail
    wide = .24+.19*low+.055*drive
    body = np.clip((wide-abs(ridge))*14,0,1)
    if not free:
        body *= (abs(x-.46*np.sin(.39*t))<.48+.31*low)|(d<2.9)
    ink(rgb,i,c["night"],body*(.70+.37*low))
    ink(rgb,i,c["back"],body*np.clip(.5+ridge*1.45,0,1)*(.66+.38*tail))
    fluke = abs(abs(x)-(.17+.62*min(1.,k*1.7)))<.21+.15*low
    slam = (d>2.82)*fluke*max(0.,1-k/1.12)
    ink(rgb,i,c["foam" if free else "back"],slam*(.5+.77*drive))
    # Two diagonal families of rope. Each cut opens a hole that propagates
    # towards both adjacent knots and recoils at the ends.
    if not free or jump<3.:
        recoil = min(1.,v["cut"]/1.38)
        shift = .15*np.sin(t*.78)+.20*low+.2*tail
        gap = abs(u-v["beam"])
        pull = np.sign(u-v["beam"])*np.maximum(0,.73-gap)*recoil
        warp = (u+shift+v["skew"][i]+pull)*f.knob["tension"]
        weft = (u-shift-v["skew"][i]*1.5+.20*x+pull)*1.33
        cut = (gap<.83*recoil)*(v["cut"]<2.5)
        net = (abs(warp-np.rint(warp))<.076)|(abs(weft-np.rint(weft))<.049)
        knot = v["cross"] & ((x*v["side"]>0)|(y<0))
        release = max(0,1-jump/2.6) if free else 1.
        ink(rgb,i,c["cord"],(net|knot)*(~cut)*release*(.52+.37*drive+.2*e.crack))
        snip = (abs(gap-recoil*.98)<.15)*max(0.,1-v["cut"]/1.68)
        ink(rgb,i,c["lamp"],snip)
        far = v["z"][j]+.34*v["y"][j]-.26*v["x"][j]+a
        ropes = (abs(far*2-np.rint(far*2))<.065)&(v["z"][j]>-.38)
        ink(rgb,j,c["cord"],ropes*v["rear"]*release*(.35+.56*drive))
        if free:
            outward = abs(v["z"][j]-1+.9*jump)<.18
            ink(rgb,j,c["cord"],outward*release*1.35)
    if free:
        # Wave pursues the head. Snare sends spray down in separate fans.
        wake = y-centre+.25+.13*np.sin(5*x+jump*2)+v["skew"][i]-.24*x
        crest = np.clip((.19+.105*low-abs(wake))*14,0,1)
        ink(rgb,i,c["foam"],crest*(.85+.34*burst))
        ink(rgb,i,c["spray"],(abs(wake)<.054)*(.66+.52*burst))
        splash = (abs(d-.4-2.25*min(1,p/1.6))<.54)*(v["grain"][i]>.35)
        ink(rgb,i,c["spray"],splash*max(0.,1-p/1.9))
        # Second breach has an inverted wake wrapping round behind it.
        yy,xx,zz = v["y"][j],v["x"][j],v["z"][j]
        water = yy-(-.83+2.04*height*f.knob["leap"])*(-1 if twist else 1)+.38*xx+.32*zz
        surface = (np.abs(water)<.20+.12*burst)&((zz>-.5)|(xx* v["roll"]>0))
        ink(rgb,j,c["foam"],surface*v["rear"]*(.67+.4*low))
        jet = np.abs((zz+.32*xx)*1.5-jump*.57)
        ink(rgb,j,c["back"],(abs(jet-np.rint(jet))<.076)*(zz>-.25)*v["rear"]*(.47+.37*tail))
        if burst:
            ink(rgb,i,c["foam"],(d<.36+low*.26)*burst)
            ink(rgb,j,c["spray"],(v["grain"][j]>.93)*(yy<.75)*burst*.78)
    else:
        # A long submerged flank, visible through the sides of the net.
        flank = v["y"][j]+.91+.26*v["z"][j]-.17*low-.22*tail
        ink(rgb,j,c["night"],(abs(flank)<.16)*(v["z"][j]>-.4)*(.36+.42*low)*v["rear"])
    rgb *= s.light*(.21+.79*np.clip(s.togo/8,0,1))*(1-.19*h.shine)
    # The singer opens the bar in the roof. Its trailing edge drops away
    # once the vowel ends. The diver's lamp changes cord on each syllable.
    end = min(2.84,.19+1.76*v["note"])
    start = max(0.,end-.30-.39*h.level,1.63*v["release"])
    bar = (d<end)&(d>start)&((u*v["side"]>0)|(end<1.05)|(h.level>.63))
    glow = max(h.level,np.exp(-v["note"]/.68))
    ink(rgb,i,c["spray" if free else "lamp"],bar*(.46+.68*glow)*s.hero_light)
    spot = abs(u-v["side"]*(v["aim"]+.11*np.sin(t*2)))
    ink(rgb,i,c["lamp"],np.clip((.119+.17*glow-spot)*16,0,1)*s.hero_light*(.67+.6*glow))
    rgb *= min(1.,.16+3.7*f.energy)
