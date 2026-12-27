"""Summer Dreams. A lemon projector in the front rafters throws a cone through swarming
midges to the loose hems of a bedsheet. Each melody note tips the lens onto another
part of the front frame. The wind lifts the screen clean away on the drop and the film
plays across the grass. On the return the picture blows sideways, then upside down.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Summer Dreams", "artist": "Skream", "bpm": 139.99, "seconds": 478}
SWATCHES = {"ivory": "#ffe5a4", "lemon": "#ffbc18", "coral": "#ff4235",
            "sea": "#00cdb1", "grass": "#009c65"}


def setup(cube):
    a = Place(cube)
    x,y,z = (q.astype(np.float32) for q in (a.x,a.y,a.z))
    # Angles in the lens plane. The extreme rays land on the sill and on the right post.
    dx, dy, dz = x+1.13, 1.13-y, 1-z
    r = np.hypot(dx,dy)
    angle = np.arctan2(dy,dx)
    throw = np.hypot(r,dz)
    # A frayed selvedge attached at both ends. Wind deforms the centre most.
    hem = np.where(a.post, y, x)
    return dict(score=Score(), hero=Hero("lead",330,1340), a=a,
                lens=angle, oblique=.44*dz/(.4+r), depth=dz, throw=throw, hem=hem,
                bg=np.where(z>.74,1.,np.where(z<-.74,0.,.41)).astype(np.float32),
                fields=(y+.58*x, x-.68*y, -.67*x-y, .72*y-x),
                turf=(y<-.74)&(z>-.21), teeth=24*(x+.73*y+.62*z),
                blade=26*x+22*z+a.lane.astype(np.float32)*3,
                kicks=dz+.69*abs(x)+.48*(y+1),
                cloth=(z<-.74), flecks=a.grain>.944,
                wave=2.5*x+1.7*y-2*z, curl=3.4*y-1.7*x+2.3*z,
                flutter=a.grain*32, seed=a.lane.astype(np.float32),
                t=0., wind=0., tip=.84, aim=.84, kick=5., snap=5., bass=.0,
                shutter=5., gust=1, anchor=0)


def smooth(v):
    return np.clip(v,0.,1.)


def paint(rgb, colour, amount):
    for k in range(3):
        rgb[:,k] += amount*colour[k]


def render(f,rgb):
    d,c = f.state, f.colour
    if f.discontinuity:
        d.update(hero=Hero("lead",330,1340), t=0., wind=0., tip=.84, aim=.84, kick=5.,
                 snap=5., bass=0., shutter=5., gust=1, anchor=0)
    h,a = d["hero"], d["a"]
    s = d["score"].follow(f,h)
    e, step = s.ear, f.dt/s.span
    if s.drop:
        d["anchor"] = e.beats
    d["t"] += step
    d["kick"] = 0. if e.kick or s.drop else d["kick"]+step
    if e.snap:
        d["snap"] = 0.
        d["gust"] *= -1
    else:
        d["snap"] += step
    d["bass"] += (e.rumble-d["bass"])*(1-np.exp(-step/.35))
    d["shutter"] += step
    if h.note:
        d["aim"] = 1.42-1.26*h.pitch
        d["shutter"] = 0.
    d["tip"] += (d["aim"]-d["tip"])*(1-np.exp(-step/.17))
    act = (s.scene+max(0,s.drops-1))%4
    bar = (e.beats-d["anchor"])//8%4
    impact = min(1., max(0.,(13-s.since)/4))
    drive = max(impact,s.drive)
    run = min(1.,3.7*f.energy)
    lift = min(1.,max(0.,s.togo/8)) if s.since>16 else 1.
    light = run*(.26+.74*lift)*(.76+.24*impact)
    bass = d["bass"]
    d["wind"] += step*(.21+.36*drive+.32*bass+.21*impact)
    t,w = float(d["t"]),float(d["wind"])
    x,y,z = a.x,a.y,a.z
    # The sheet tugs on two knots. Wind pulls its edge away in a long ripple.
    billow = np.sin(d["wave"]+w)+.4*np.sin(d["curl"]-1.75*w)
    if s.drops:
        loose = drive*min(1.,.21+s.since*.47)
    else:
        loose = .24*drive
    ripple = (1-d["hem"]**2)*(.12+.085*billow)
    cotton = smooth((.087-abs(d["depth"]-1.78-ripple))*23)
    ink = smooth((.27+.27*billow+.14*np.sin(d["hem"]*9-w))*3)
    paint(rgb,c["ivory"],cotton*ink*d["cloth"]*(1-loose)*.4)
    # The moving picture is printed in two colours with an unexposed gap.
    # Which way is up changes as it catches on different beams.
    tilt = d["fields"][act]
    drift = .36*billow+.18*np.sin(.49*w)
    edge = tilt + drift + .48*np.sin(.73*w) + .27*(z-1)
    if bar>=2:
        edge = -edge
    film = d["bg"]*(.45+.41*drive+.14*impact)
    band = smooth((.169+.082*drive+.118*impact-abs(edge))*8)
    colour = ("coral","sea","coral","lemon")[act]
    paint(rgb,c[colour],band*film*(.69+.31*bass))
    tail = smooth((.092+.091*drive-abs(edge-.92-.2*bass))*12)
    paint(rgb,c["sea" if colour!="sea" else "coral"],tail*film*.82)
    if impact:
        # A loose strip of film, with the sprocket holes left clear.
        teeth = (np.cos(d["teeth"]-w*3)>.34)
        strip = smooth((.29-abs(edge+1.14))*14)
        paint(rgb,c["ivory"],strip*film*impact*(1-.93*teeth)*.67)
    # The grass is the new screen. A kick rolls the light over it from the near side.
    k = d["kick"]
    turf = d["turf"]
    blade = .54+.46*np.sin(d["blade"]+billow*2)
    height = -.99+.37*bass+.095*billow
    root = smooth((height-y)*14)*smooth((z+.09)*4)
    paint(rgb,c["grass"],root*blade*(.36+.57*bass)*drive)
    if k<1.6:
        wave = d["kicks"]
        if bar%2:
            wave = 1.6-wave+.8*(1-z)
        foam = smooth((.30-abs(wave-1.92*k))*12)
        paint(rgb,c["sea"],foam*(.34+.48*drive)*((y<-.42)&(z>-.35)))
    # A clap snaps a taut diagonal crease through the hanging picture.
    snap = d["snap"]
    if snap<1.6:
        fold = y+d["gust"]*.71*x+.33*(1-z)+.12*billow
        slash = smooth((.18-abs(fold-1.45+2.48*snap))*13)
        paint(rgb,c["lemon"],slash*film*(1-.36*snap))
    rgb *= s.light*light*(1-.32*h.level)
    # Projector. Keep a pool of ivory where it hits the frame, with a thin lemon penumbra.
    note = max(h.level,np.exp(-d["shutter"]/.58))
    aim = d["tip"]+.065*np.sin(.44*w)
    aperture = .054+.053*note+.03*impact
    gap = abs(d["lens"]-aim)+d["oblique"]
    beam = smooth((aperture-gap)*24+.38)
    rim = smooth((.023-abs(gap-aperture-.039))*43)
    hero = s.hero_light*light
    paint(rgb,c["ivory"],beam*hero*(.46+.68*note))
    paint(rgb,c["lemon"],rim*hero*(.39+.47*note))
    bulb = smooth((.326+.09*note-d["throw"])*17)
    paint(rgb,c["lemon"],bulb*hero*(.46+.48*note))
    dust = d["flecks"]*smooth((.42-gap)*6)*smooth(2*np.sin(d["flutter"]+t*(.34+d["seed"])))
    paint(rgb,c["ivory"],dust*hero*(.62+.33*e.air))
