"""Jelly. One great peach bell hanging over the crowd, drawing in on the
kick and coasting open with the sub. The lilac filaments jerk a little later.
A bead of light goes down a different thread on each syllable. Claps light
the stinging tips. In the lull they curl under the rim, then the bell
everts onto the floor and the whole animal swims upside down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Jelly", "artist": "Opiuo/Texture Like Sun", "bpm": 103.0, "seconds": 246}
SWATCHES = {"bell": "#ff3859", "flesh": "#ff8653", "milk": "#ffe4c4",
            "thread": "#912cff", "sting": "#da84ff"}
KNOBS = {"tendrils": Knob(1., .36, 1.38), "squeeze": Knob(1., .2, 1.5)}
PADS = {"evert": Pad("toggle","bell"), "spawn": Pad("fire","milk")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    upright = cube.posts | (cube.corners & (np.abs(y)<.895))
    i = np.flatnonzero(upright)
    j = np.flatnonzero(~upright)
    # Neighbouring strips on a truss are independent tentacles.
    phase = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        phase[run] = cube.rng.uniform(0.,6.28)
    angle = np.arctan2(x[j],z[j])
    return dict(score=Score(), hero=Hero("voice",312,1040), i=i, j=j,
                side=np.sign(x[i]), front=z[i]>0, y=y[i], strand=phase[i],
                bank=(x[i]>0).astype(int)+2*(z[i]<0), rim=y[j]>0,
                a=angle, scallop=np.cos(6*angle), outer=np.abs(y[j])>.913,
                facing=np.clip(.57+.59*z[j],0,1), drift=0., k=9., snap=9.,
                puffs=[], low=0., age=0., start=0, spurt=9., flip=0., count=0, delay=.09*np.sin(phase[i]))


def light(rgb,i,tone,level):
    where = np.flatnonzero(level>.008)
    if len(where):
        rgb[i[where]] += level[where,None].astype(np.float32)*tone


def render(f,rgb):
    d,c = f.state,f.colour
    if f.discontinuity:
        d.update(puffs=[], k=9., snap=9., spurt=9., low=0., flip=0., start=0,
                 count=0, hero=Hero("voice",312,1040))
    h = d["hero"]
    s = d["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    if s.drop:
        d.update(start=e.beats, puffs=[])
    if e.kick or s.drop:
        d["k"]=0.
    if e.snap or s.drop:
        d["snap"]=0.
    if f.pad["spawn"].pressed or s.drop:
        d["spurt"]=0.
    n = e.beats-d["start"]
    act = (n//32+s.drops)%3
    out = (s.drops%2==1) ^ f.pad["evert"].active
    # Curl the fringe over the lip before the animal turns over.
    fold = np.clip(1-s.togo/12,0,1)
    fan = np.clip((10-s.since)/2,0,1)
    go = max(s.drive,fan)
    d["low"] += (e.rumble-d["low"])*(1-np.exp(-b/.19))
    low = float(d["low"])
    for name in ("k","snap","spurt","age"):
        d[name]+=b
    d["drift"] += b*(.29+.4*go+.42*low)*(-1 if f.reverse else 1)
    t = d["drift"]
    pulse = d["k"]
    if not s.drops and s.opened<12:
        go *= .32+.68*s.opened/12
    # A quick contraction followed by a much longer release.
    pinch = (1-np.exp(-pulse*13))*np.exp(-pulse*2.25)*1.7*f.knob["squeeze"]
    snap = d["snap"]
    d["flip"] += (float(out)-d["flip"])*(1-np.exp(-b/.62))
    wave = 4*d["flip"]*(1-d["flip"])
    i,j = d["i"],d["j"]
    a = d["a"]
    face = d["facing"]
    wobble = np.cos(a*(3 if n//16%2 else 2)+t*(1 if act!=1 else -1))
    pleat = d["scallop"]*.42+.58*wobble
    skin = (pleat>-.57+.85*pinch-.2*low) & (d["outer"] | (pleat>.34-.26*go))
    mantle = d["rim"] != out
    # The mouth glows through the flesh in the centre of the front arch.
    mouth = np.abs(a-.36*np.sin(t*.87))
    cap = mantle*face*(.40+.43*go+.23*low+.24*fan)
    light(rgb,j,c["bell"],skin*cap*(1-.68*wave))
    light(rgb,j,c["flesh"],(mouth<.135+.19*low+.08*h.shine)*cap*.51)
    curl = (np.abs(pleat+.59-.92*pinch)<.125)
    light(rgb,j,c["milk"],curl*cap*(.16+.57*pinch))
    # The tips pool below, turning back as a ripple on the clap.
    pool = np.abs(np.abs(a)-(.75-1.23*min(.6,snap)))
    light(rgb,j,c["thread"],(~mantle)*(pool<.13+.12*low)*face*go*max(0.,.82-snap))
    light(rgb,j,c["sting"],(~mantle)*(pool<.10)*face*max(0.,.66-snap*1.4))
    if wave>.01:
        light(rgb,j,c["bell"],(~mantle)*wave*face*(pleat>-.12))
    # Rim to tentacle. The bending impulse reaches each length of thread late.
    side, front, lane = d["side"], d["front"], d["strand"]
    depth = 1+d["y"] if out else 1-d["y"]
    roll = .12*np.sin(t+side*(1.45 if n//8%2 else .48))
    lip = .21+.21*low+roll+.37*pinch+.23*fan
    lip = np.maximum(.12,lip)
    across = np.where(front,1.,.38*fan+.36*go*(side==(1 if n//8%2 else -1))).astype(np.float32)
    fringe = depth-lip
    light(rgb,i,c["bell"],(fringe<0)*across*(.62+.38*go))
    light(rgb,i,c["flesh"],(np.abs(fringe)<.063+.029*go)*across)
    delay = pulse-.19*depth-d["delay"]
    recoil = np.exp(-3*np.maximum(0,delay))*(delay>0)
    phase = lane+depth*(3+act)-t*1.23+.95*recoil
    length = (.59+.46*go+.23*low+.24*np.sin(lane+t*.62))*f.knob["tendrils"]
    end = lip+length*(1-.79*fold)-.36*recoil
    thread = (depth<end)&(fringe>.10)&(np.sin(phase)>.29-.19*go)
    light(rgb,i,c["thread"],thread*across*(.60+.33*go+.22*recoil))
    sting = np.abs(depth-np.minimum(1.85,end-.08))
    light(rgb,i,c["sting"],(sting<.042+.085*e.crack)*across*(.29+.57*e.crack))
    if d["spurt"]<3:
        r = d["spurt"]*.85
        shell = np.abs(depth-r-.13*np.sin(lane+t))
        light(rgb,i,c["flesh"],(shell<.32)*across*.88)
        light(rgb,i,c["milk"],(shell<.12)*across)
    rgb *= s.light*(1-.75*fold)*(1-.18*h.shine)
    # Singing sends a pearl along a filament. High notes take the short,
    # quick path. Sustained notes feed the pearl still in the mouth.
    if h.note:
        d["count"]+=1
        d["puffs"]=d["puffs"][-2:]+[[0.,d["count"]%2,float(h.pitch)]]
    shine = max(h.level,np.exp(-h.since/s.span/.38))
    light(rgb,j,c["milk"],mantle*(mouth<.09+.16*shine)*(.22+.70*shine)*s.hero_light)
    for bead in d["puffs"]:
        bead[0]+=b
        age,which,pitch = bead
        centre = .19+age*(.78+.66*pitch)
        band = np.abs(depth-centre-.095*np.sin(lane+age*2))
        on = (d["bank"]==which) | ((fan>.5) & front)
        light(rgb,i,c["milk"],on*(band<.113+.055*pitch)*max(0.,1.08-.48*age)*s.hero_light)
    d["puffs"]=[q for q in d["puffs"] if q[0]<2.36]
    rgb *= min(1.,.19+3.4*f.energy)
