"""Head Rush. A patchwork giraffe spreads its knees to drink. The low
riff twitches two little horns and dips the muzzle into a blue puddle.
One last, overlong sip, then the head whips up, a red rush runs up the
neck and it sees stars. The next rush brings its reflection up with it."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Head Rush", "artist": "Posij", "bpm": 123.0, "seconds": 282}
SWATCHES = {"hide": "#ff9a15", "spot": "#a13c06", "rush": "#ff130a",
            "eye": "#fff4c5", "pool": "#0087ff"}
KNOBS = {"wobble": Knob(1., .2, 1.65), "patches": Knob(1., .6, 1.6)}
PADS = {"stand": Pad("fire", "rush"), "twins": Pad("toggle", "hide")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    rail = cube.rails & (abs(z)>abs(x))
    # Unroll the three sides of the proscenium and curl each end under
    # the hoof. The head can follow either side all the way to the pool.
    loop = np.flatnonzero((z>0) & (rail | cube.posts | cube.corners))
    X, Y = x[loop], y[loop]
    r = np.maximum(abs(X),abs(Y))
    path = np.where(abs(X)>abs(Y), 2-Y/r, np.where(Y>0,abs(X)/r,4-abs(X)/r))
    legs = np.flatnonzero(cube.posts & (abs(x)>.91))
    roof = np.flatnonzero((cube.rails | cube.corners) & (y>0))
    water = np.flatnonzero((rail | cube.corners) & (y<0) & (z>0))
    grain = cube.rng.random(cube.n).astype(np.float32)
    stripe = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        stripe[run] = cube.rng.uniform(-.13,.13)
    return dict(hero=Hero("lead",265,490), score=Score(), loop=loop,
                path=path*np.sign(X), outside=r>.92, stripe=stripe, grain=grain,
                x=x, y=y, z=z, legs=legs, roof=roof, water=water,
                bend=1., side=1, origin=0, clock=0., rush=99., kick=9., snap=9.,
                note=9., pitch=.5, hoof=1, twins=False)


def paint(rgb,i,tone,weight):
    j = np.flatnonzero(weight>.005)
    rgb[i[j]] += tone*weight[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",265,490), origin=0, rush=99., note=9., kick=9.,
                 snap=9., twins=False, bend=1., hoof=1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    for key in ("kick","snap","note","rush"):
        v[key] += b
    if e.kick or s.drop:
        v["kick"], v["hoof"] = 0., -v["hoof"]
    if e.snap:
        v["snap"] = 0.
    if h.note or (h.on and v["note"]>.23 and abs(h.pitch-v["pitch"])>.18):
        v.update(note=0., pitch=h.pitch)
    if s.drop or f.pad["stand"].pressed:
        v.update(origin=e.beats, rush=0., twins=s.drops%2==0, bend=1.)
    n = e.beats-v["origin"]
    t = v["clock"] = v["clock"]+b
    age = v["rush"]
    blast = min(1., max(0.,(10-age)/2))
    busy = max(blast,s.drive)
    build = min(1.,max(0.,s.togo/8))
    twins = (v["twins"] and age<16) ^ f.pad["twins"].active
    bob = max(h.level*.72, np.exp(-v["note"]/.37))
    thud = np.exp(-v["kick"]/.38)
    slap = np.exp(-v["snap"]/.34)
    # Kneel, drink and look up on a sixteen beat cycle. When the track
    # winds down the animal gets thirsty and stays at the water.
    if s.togo < 10:
        target = 1.
    elif age < 9:
        target = 0.
    elif s.storm>.7:
        target = .32 if n%16 in (13,14,15) else 0.
    else:
        target = 1. if n%16 in (5,6,7,8,9,10,11,12) else .06
    if v["bend"]<.14 and target>.2:
        v["side"] = 1 if (n//16+s.drops)%2 else -1
    rate = .29 if age<1.6 else 1.4 if target>v["bend"] else 1.05
    v["bend"] += (target-v["bend"])*(1-np.exp(-b/rate))
    bend, sign = v["bend"], v["side"]
    wobble = f.knob["wobble"]
    sway = wobble*(.34+.53*busy)*np.sin(1.58*t+.42*np.sin(t*.42)+slap*.58)
    sway += .38*e.rumble*np.cos(t*.85)+.22*thud
    # The nose and the hidden shoulder are separated by a length of
    # spotted hide. With the head up the neck lies across the top rail.
    nose = bend*(3.30+.29*bob)+(1-bend)*(.32+sign*sway+.34*bob)
    shoulder = min(nose-.72, -.92 + .55*bend + .19*np.sin(.68*t))
    # Knees of the forelegs buckle in turn. They live on the outside
    # strips so the neck passes between them, even fully extended.
    i = v["legs"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    lift = (x*v["hoof"]*np.sign(z)>0)*thud
    d = y+.68-.55*lift
    cell = (d*2.1+.20*x+v["stripe"][i]) * f.knob["patches"]
    mark = abs(cell-np.rint(cell))<.29
    visible = (d>0)*np.where(z>0,1.,.29 if n//8%2 else .14)
    paint(rgb,i,c["hide"], mark*visible*(.52+.38*busy))
    paint(rgb,i,c["spot"], (~mark)*visible*.12)
    paint(rgb,i,c["rush"], (abs(d)<.14)*(.38+.58*thud)*np.where(z>0,1.,.25))
    # Deep blue pool with expanding rings where the muzzle lands.
    i = v["water"]
    x = v["x"][i]
    centre = .48*sign*(1-blast)
    d = abs(x-centre) if not twins else abs(abs(x)-.48)
    lip = .28+.41*e.rumble+.12*np.sin(1.8*t)
    paint(rgb,i,c["pool"], (d<lip)*(.45+.48*busy))
    ring = abs(d-.12-.86*min(1.,v["kick"]))<.10
    paint(rgb,i,c["eye"], ring*max(0.,1-v["kick"])*(.37+.52*bend))
    # The snare flings droplets over one shoulder. At the rush it
    # turns into a field of stationary stars rocking behind the head.
    i = v["roof"]
    x,z = v["x"][i], v["z"][i]
    cloud = abs(x-.58*sway+.25*z)
    speck = v["grain"][i]
    sky = max(blast,.51*s.storm)
    fizz = (speck>.84-.21*sky)*(.53+.44*np.sin(6*t+speck*53+4*x))
    paint(rgb,i,c["eye"], fizz*sky*(cloud<.48+.68*sky))
    wave = abs(x*v["hoof"]+z*.34+.83-2.2*v["snap"])
    paint(rgb,i,c["rush"] if sky>.4 else c["pool"],
          (wave<.38)*max(0.,1-v["snap"]*.86)*(.35+.65*busy))
    # A red front overtakes the neck, overshoots and rocks back.
    i = v["loop"]
    for side in (sign,-sign) if twins else (sign,):
        u = v["path"]*side
        d = u-nose
        under = (u>shoulder) & (d<-.25) & ((~v["outside"]) | (abs(u)<1.) | (age<3))
        at = (u-shoulder)*f.knob["patches"]*2.5+v["stripe"][i]+.16*np.sin(3*u+t)
        spots = abs(at-np.rint(at)) < .31
        paint(rgb,i,c["hide"], under*spots*(.64+.3*busy))
        paint(rgb,i,c["spot"], under*(~spots)*.18)
        if age < 9:
            hot = abs(u-(3.1-min(3.55,3.9*age)+.61*np.sin(2*age)))
            red = (hot<.67+.43*e.rumble) & (u<3.1) & (u>-1.2)
            rgb[i[red]] *= .16
            paint(rgb,i,c["rush"], red*min(1.,9-age)*1.16)
    rgb *= s.light*(.34+.66*build)*(1-.17*bob)
    # Broad cheek, dark nostril, two pale horns. Each low note flicks
    # the horns away from the eye and opens the mouth.
    for side in (sign,-sign) if twins else (sign,):
        d = v["path"]*side-nose
        face = (d>-.33)&(d<.26+.13*bob)
        horn = abs(d+.53+.17*bob) < .077
        eye = (abs(d+.10)<.10) | horn
        rgb[i[(d>-.68-.17*bob)&(d<.47+.13*bob)]] *= .025
        paint(rgb,i,c["hide"], face*(abs(d-.16)>.073)*(.8+.34*bob)*s.hero_light)
        paint(rgb,i,c["eye"], eye*(.86+.48*bob)*s.hero_light)
        paint(rgb,i,c["rush"], (abs(d-.30-.1*bob)<.074)*(.4+.65*bob)*s.hero_light)
    rgb *= min(1.,.17+3*f.energy)
