"""Electron. The front rails mirror a phosphor screen. Every lead attack fires a turquoise
particle through the two violet slits and leaves a grain at a likely fringe. Bass stretches
the fringes. When the observer's white eye opens at the drop all that probability collapses
into two columns. Snare blinks let the bands back out. On the return the eye watches from
below and the two images peel apart in opposite directions."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Electron - Original Mix", "artist": "NERO", "bpm": 174.0, "seconds": 281}
SWATCHES = {"electron":"#03ffda", "fringe":"#008f9f", "slit":"#690bff", "eye":"#e7fffa"}
KNOBS = {"spacing": Knob(1,.58,1.55), "exposure": Knob(1,.3,2.1)}
PADS = {"observe": Pad("hold","eye"), "beam": Pad("fire","electron")}
CELLS = 96


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    axis = abs(cube.xyz).argmin(1)
    # Coordinates of the screen and its reflection. The folds at the corners carry
    # the fringe across the posts even in a section with very little bass.
    face = (axis!=2) | cube.corners
    i = np.flatnonzero(face & ((z>0) | ((z<-.92) & cube.posts & (abs(x)>.92))))
    j = np.flatnonzero(~face & (abs(x)>.92))
    u = np.where(cube.posts[i],np.sign(x[i])*(1.04-.77*(1-abs(y[i]))),x[i])
    sample = np.linspace(-1,1,CELLS,dtype=np.float32)
    return dict(score=Score(), hero=Hero("lead",346,1060), i=i, j=j, x=x[i], y=y[i],
                near=z[i]>0, post=cube.posts[i], rim=abs(z[i])>.92, diag=cube.diagonals[i],
                u=u, row=sample, cell=np.clip(((u+1)*.5*CELLS).astype(int),0,CELLS-1),
                screen=np.zeros(CELLS,np.float32), z=z[j], beam=np.sign(x[j]), rail=y[j]>0,
                slit=abs(x[j])>.92, t=0., begin=0, kick=9., snap=9., shot=9., low=0.,
                watch=0., pitch=.5, spot=0., gun=1, aim=0., rounds=[], bottom=False)


def bar(d,w):
    return np.clip((w-abs(d))*47+.5,0,1)


def ink(rgb,i,c,a):
    k = np.flatnonzero(a>.009)
    j,v = i[k],a[k].astype(np.float32)
    for ch in range(3):
        rgb[j,ch] += c[ch]*v


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",346,1060), kick=9.,snap=9.,shot=9.,low=0.,begin=0,
                 watch=0.,rounds=[],bottom=False)
        v["screen"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    if s.drop:
        v.update(begin=e.beats,watch=1.,bottom=s.drops%2==0)
        if f.track and f.track.phrase:
            v["bottom"] = sum(p.kind=="chorus" and (not m or f.track.phrases[m-1].kind!="chorus")
                              for m,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.35*s.span)>=2
        v["screen"].fill(0)
    n = e.beats-v["begin"]
    mode = (s.scene+2*v["bottom"])%4
    invert = 1-2*v["bottom"]
    wide = min(1.,max(0.,(10-s.since)/2))
    go = max(wide,s.drive)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.28))
    low,t = v["low"],v["t"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["shot"] += b
    kick,snap = v["kick"],v["snap"]
    # The first two beats of observation are absolute. Thereafter every clap briefly
    # closes the eyelid. Longer looks alternate with free diffraction in eight beat phrases.
    blink = 0. if s.since<2 else max(0.,1-abs(snap-.37)*2.4)
    look = max(wide,float(n//8%2==0 and s.storm>.6 and s.drops>0)*go)
    look = max(look*(1-blink),float(f.pad["observe"].held))
    v["watch"] += (look-v["watch"])*(1-np.exp(-b/.23))
    eye = v["watch"]
    # Unequal distances from each slit measured in wavelengths. Accumulate individual
    # landings instead of filling the stripes in one go.
    pitch = (.31+.11*low+.045*np.sin(.37*t))*f.knob["spacing"]
    bias = .16*np.sin(t*.43) if mode in (1,3) else 0.
    v["screen"] *= np.exp(-b/(6*f.knob["exposure"]))
    fire = f.pad["beam"].pressed
    if h.note or fire or s.drop or (h.on and abs(h.pitch-v["pitch"])>.17 and v["shot"]>.32):
        v.update(shot=0.,pitch=h.pitch,gun=-v["gun"])
        fringe = v["row"]-bias
        prob = np.cos(np.pi*fringe/pitch)**8
        forecast = np.exp(-((abs(fringe)-.43)/.105)**2)
        prob = (1-eye)*prob+eye*forecast
        idx = int(f.cube.rng.choice(CELLS,p=prob/prob.sum()))
        v["rounds"] = v["rounds"][-5:]+[[0.,idx,v["gun"]]]
    v["aim"] += ((v["pitch"]-.5)*.65-v["aim"])*(1-np.exp(-b/.22))
    i,u,y = v["i"],v["u"],v["y"]
    near,post = v["near"],v["post"]
    # On each kick a packet passes through the central plate. At the second drop
    # the upper and lower packets strike the screen from opposite directions.
    j,z = v["j"],v["z"]
    across = np.where(v["rail"] & v["bottom"],-z,z)
    beam = bar(across-.92+1.93*kick,.19+.17*low)*max(0.,1-.64*kick)
    slit = bar(abs(z)-.23,.067+.044*e.air)
    ink(rgb,j,c["slit"],slit*v["slit"]*(.36+.64*go))
    ink(rgb,j,c["electron"],beam*(.33+.63*go)*v["slit"])
    for particle in v["rounds"]:
        age,idx,side = particle
        particle[0] += b
        if age<.74:
            d = z-.94+2.55*age
            split = (v["beam"]==side) | (z<0)
            ink(rgb,j,c["eye"],bar(d,.10)*split*(.78+.28*h.level))
        if age<.74<=particle[0]:
            v["screen"] += bar(v["row"]-v["row"][idx],.034)*.84
            v["spot"] = v["row"][idx]
    v["rounds"] = [a for a in v["rounds"] if a[0]<.76]
    # Interference spreads from the slits when the observer blinks. Black bands remain
    # black even at full energy. Bass pushes successive maxima apart.
    q = u-bias
    if mode==1:
        q = q+.24*y*np.sin(t*.9)
    elif mode==2:
        q = q+.22*np.sign(y)*np.cos(t*.72)
    elif mode==3:
        q = q+.19*np.sin(y*4+t)
    r = q/pitch
    delta = abs(r-np.rint(r))
    fringe = bar(delta,.137+.051*low)
    fringe *= v["rim"] | v["diag"]
    depth = np.where(near,1.,.26+.18*go).astype(np.float32)
    light = (.41+.54*go)*depth
    grain = np.minimum(1.,v["screen"][v["cell"]])
    ink(rgb,i,c["fringe"],fringe*light*(1-eye))
    ink(rgb,i,c["electron"],grain*depth*(1-eye)*(.47+.33*h.level)*(delta<.29))
    # The two blocks extend along the posts, the lower rail showing the two
    # projected footprints of the same blocks.
    gap = .34+.20*low+.16*e.thump+.065*wide
    off = .26*np.sin(1.44*t) if not v["bottom"] else .4*np.sign(u)*np.cos(1.57*t)
    block = np.where(post,bar(y-off,gap),bar(abs(u)-.49,.16+.085*low))
    ink(rgb,i,c["electron"],block*depth*eye*(.65+.24*wide))
    pulse = bar(abs(y)-1.6*snap,.18)*max(0.,1-snap)
    ink(rgb,i,c["slit"],post*pulse*depth*(.48+.68*go))
    ink(rgb,i,c["slit"],v["diag"]*near*(y*invert<0)*(.34+.61*low))
    rgb *= s.light*(.17+.83*min(1.,max(0.,s.togo/8)))
    # A lead onset pinches the source to a bright point. After flight, the image
    # of the landing is reflected to the crowd, even when the rear wall is hidden.
    top = near & ~post & (y*invert>0)
    source = bar(u-v["aim"],.094+.106*h.level)*np.exp(-v["shot"]/.6)
    ink(rgb,i,c["eye"],source*top*s.hero_light)
    ink(rgb,i,c["electron"],bar(u-v["spot"],.087)*near*(y*invert<0)*s.hero_light*.96)
    if eye>.015:
        d = abs(u-v["aim"])
        lid = bar(d,.65*eye)*top
        rgb[i[top]] *= 1-.92*min(1.,eye*2)
        ink(rgb,i,c["eye"],lid*(d>.147)*eye*s.hero_light*.88)
        ink(rgb,i,c["slit"],lid*(d<.137)*(d>.053)*eye*s.hero_light)
    rgb *= min(1.,.14+3.6*f.energy)
