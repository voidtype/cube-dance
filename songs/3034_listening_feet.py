"""An elephant hears the storm through its feet. Violet thunder runs along the
ground, up four legs in succession and opens the saffron ears. Each little
Haywyre chirp flicks out a scalloped ear, and the snare tears the sky between.
One foot lifts in the build. At the drop all four stamp and send the thunder
back out. The second stamp sends it down from the ears as well, in pairs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Let Me Hear That - Vorso Remix", "artist": "Haywyre/Vorso", "bpm": 174.0, "seconds": 233}
SWATCHES = {"earth": "#a9390c", "hide": "#ff860a", "ivory": "#fff2a9",
            "storm": "#7722ff", "fork": "#cb9aff"}
KNOBS = {"ear span": Knob(1, .55, 1.45), "stride": Knob(1, .55, 1.8)}
PADS = {"stamp": Pad("fire", "hide"), "both ears": Pad("hold", "ivory")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Front left, front right and their two shadows. Distances in half edges.
    leg = (x > 0).astype(int) + 2*(z < 0)
    toe = np.hypot(1-abs(x), 1-abs(z))
    sole = np.hypot(toe, 1+y)
    ear = np.hypot(toe, 1-y)
    p = np.flatnonzero(cube.posts)
    floor = np.flatnonzero(cube.rails & (y<0))
    sky = np.flatnonzero(cube.rails & (y>0))
    # Arc length along the ground from the middle of the front beam.
    arc = np.where(abs(z)>abs(x), np.where(z>0,abs(x),4-abs(x)),2-z)
    return dict(hero=Hero("lead",340,1050), score=Score(), leg=leg, sole=sole, ear=ear,
                p=p, height=y[p]+1, floor=floor, sky=sky, distance=arc[floor],
                cloud=arc[sky], corner=cube.corners, vein=cube.diagonals, front=z>0, depth=z,
                rim=(abs(y)+abs(x)+abs(z)>2.83), lane=(abs(x[p])+abs(z[p])>1.96),
                time=0., foot=0, hit=9., clap=9., step=0, roll=[], call=0,
                spread=np.zeros(4), heat=np.zeros(4), low=0., stamp=99., start=0)


def put(rgb, idx, tone, a):
    j = np.flatnonzero(a>.01)
    if len(j):
        rgb[j if idx is None else idx[j]] += tone*a[j,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.pop("act",None)
        v.update(hero=Hero("lead",340,1050), time=0., foot=0, hit=9., clap=9.,
                 roll=[], call=0, low=0., stamp=99., start=0, step=0)
        v["spread"][:] = v["heat"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["time"] += b
    v["stamp"] += b
    if s.drop or f.pad["stamp"].pressed:
        v.update(stamp=0., roll=[], start=e.beats, step=0)
    if s.drop and f.track and f.track.phrase:
        v["act"] = sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                       for i,p in enumerate(f.track.phrases) if p.time <= f.track.elapsed+.1)
    second = v.get("act",s.drops)>1 and s.drops>0
    n = e.beats-v["start"]
    march = (s.scene+int(second))%3
    burst = max(0.,min(1.,(10-v["stamp"])*.5))
    go = max(s.drive,burst)
    out = (s.drops>0 and s.calm<6) or burst>0
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    bass = v["low"]
    v["hit"] += b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.kick or v["stamp"]==0:
        v["hit"] = 0.
        v["step"] += 1
        v["foot"] = (v["step"]+n//8)%2
        v["roll"] = v["roll"][-2:]+[[0.,out,1. if out else .62]]
    if h.note:
        v["call"] += 1
        j = (v["call"]+n//16)%2
        v["heat"][j] = 1.
        if second:
            v["heat"][3-j] = .76
    v["heat"] *= np.exp(-b/.81)
    if v["stamp"]==0. or f.pad["both ears"].held:
        v["heat"][:2] = 1.

    # One foot in the air. The kick drives the toes down and spreads them.
    leg, hit = v["leg"], v["hit"]
    active = leg==v["foot"]
    lift = max(e.lift**2, .52*(1-go)*(.5+.5*np.sin(v["time"]*.75)))
    radius = .23+.12*bass+.33*go*np.exp(-hit/.52)*(active | (burst>0))
    d = v["sole"]
    foot = (d<radius) & ((leg!=1) | (lift<.35))
    foot &= (~v["corner"] | (v["front"] & ~v["vein"] & v["rim"]) |
             (v["vein"] & (active | (burst>0)) & (hit<.56)))
    put(rgb,None,c["earth"],foot*(.52+.48*bass))
    put(rgb,None,c["hide"],foot*(abs(d-radius+.08)<.067)*(.47+.5*e.thump))
    put(rgb,None,c["ivory"],foot*v["vein"]*(active | (burst>0))*.7*np.exp(-hit/.45))

    i = v["floor"]
    arc = v["distance"]
    for wave in v["roll"]:
        wave[0] += b*f.knob["stride"]
        u = arc if wave[1] else 4-arc
        lag = wave[0]*1.9+.28-u
        ripple = np.clip(1-abs(lag)/(.18+.27*wave[2]),0,1)
        echo = np.clip(1-abs(lag-.76)/.18,0,1)
        put(rgb,i,c["storm"],(ripple+.46*echo)*(.38+.68*go))
        put(rgb,i,c["fork"],(abs(lag)<.09)*(.4+.44*burst))
    v["roll"] = [w for w in v["roll"] if w[0]<2.5]

    # The rumble climbs from each sole. After the turn, a counterstroke
    # descends the far leg. In the second chorus the front legs answer too.
    i, y = v["p"], v["height"]
    j = leg[i]
    delay = np.array([0.,.32,.96,.68]) if out else np.array([.68,.96,0.,.32])
    if n//8%2:
        delay = delay[[1,0,3,2]]
    if burst:
        delay *= 1-burst
    age = (v["time"]*.43-delay)%1.8
    if v["roll"]:
        age = np.full(4,4.)
        for wave in v["roll"]:
            a = wave[0]-delay
            age = np.minimum(age,np.where(a>=0,a,4.))
    down = (j>=2) if march==0 else (j%2==n//16%2) if march==1 else (j==v["foot"])
    path = np.where(down & out,2-y,y)
    thick = .14+.21*bass+.09*burst
    band = abs(path-1.45*age[j])
    put(rgb,i,c["hide"],(band<thick)*(.24+.63*go))
    put(rgb,i,c["ivory"],(band<.099)*v["lane"]*(.45+.5*go))
    put(rgb,i,c["earth"],(y<.34+.81*bass)*v["lane"]*(.2+.64*go))
    if lift>.35:
        put(rgb,i,c["hide"],(j==1)*(abs(y-.16-.74*lift)<.21)*.95)
    if (second and march!=0) or burst:
        put(rgb,i,c["storm"],(abs(path+1.45*age[j]-2)<.21)*go)

    # Snare lightning forks over the front beam and into the side rails.
    a = v["clap"]
    i = v["sky"]
    gap = abs(v["cloud"]-min(3.8,a*2.8))
    put(rgb,i,c["storm"],(gap<.40)*(.44+.56*go)*max(0.,1-a*.65))
    put(rgb,i,c["fork"],(gap<.15)*(.42+.51*go)*max(0.,1-a))
    put(rgb,i,c["storm"],(v["cloud"]>3.53)*(.10+.68*e.air))
    # A second, low peel of thunder rolls off the two front toes.
    if second and burst:
        i = v["floor"]
        put(rgb,i,c["storm"],(abs(abs(v["distance"]-1)-.8*bass)<.29)*burst)
        rgb[v["corner"] & v["vein"] & v["front"]] *= .2
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))

    # A fluted ear, ivory on the outside. A new chirp opens it immediately.
    near = np.clip(1-abs(age-1.22)/.56,0,1)
    target = np.maximum(v["heat"],near*(.16+.38*go))
    v["spread"] += (target-v["spread"])*(1-np.exp(-b/.28))
    fan = np.maximum(v["spread"],v["heat"]*.95)
    size = .18+.05*go+.18*burst+(.85+.30*h.pitch)*fan*f.knob["ear span"]
    width = size[leg]
    r = v["ear"]
    open_ = (r<width) & (v["front"] | (fan[leg]>.12) | (burst>0))
    open_ &= (~v["corner"] | (v["vein"] & (fan[leg]>.21)) |
              (v["front"] & ~v["vein"] & ((fan[leg]>.36) | v["rim"])) | (burst>.5))
    ribs = (np.cos(15*r)>-.12) | (r<.3)
    strength = (.36+.32*go+.41*fan[leg])*s.hero_light
    put(rgb,None,c["hide"],open_*ribs*strength)
    put(rgb,None,c["ivory"],open_*(r>width-.16)*strength*(.34+.75*fan[leg]))
    # Leave the distant legs in silhouette except the thread carrying
    # the signal and the two big stamps. Keep lightning in the distance.
    back = v["depth"]<-.16
    shadow = back & ((v["depth"]<-.74) | v["corner"])
    shadow[v["p"]] = (j>=2) & ~v["lane"]
    shadow[v["sky"]] = v["cloud"]>2.2
    shadow[v["floor"]] = v["distance"]>2.4
    rgb[shadow] *= .075+.73*burst
    if second and out:
        top = v["front"] & (r<.98) & (r<d)
        rgb[top] = rgb[top][:,[2,1,0]] * np.array([1.,.50,1.],np.float32) + rgb[top]*.26
    rgb *= min(1.,.13+3.2*f.energy)
