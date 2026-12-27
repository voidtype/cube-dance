"""Two pewter bars dipped in blue vitriol. Beads travel in from the back and
each syllable plates another ragged band of gold on the front. The first drop
hauls both bars up into one mirror lintel, trailing blue drops. On the return
one falls as the other rises, and the reflection races between the two."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Feels Like Gold", "artist": "Skepsis", "bpm": 172.0, "seconds": 134}
SWATCHES = {"bath": "#003aff", "bead": "#19cfff", "tin": "#869abb",
            "gold": "#ffac08", "glint": "#fff5a8", "bronze": "#dc5700"}
KNOBS = {"current": Knob(1, .25, 2), "dip": Knob(0, -.38, .38)}
PADS = {"hoist": Pad("fire", "gold"), "drain": Pad("hold", "bath")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    side = np.abs(x) > .765
    return dict(score=Score(), hero=Hero("voice", 310, 940), x=x, y=y, z=z,
                post=np.flatnonzero(cube.posts), end=np.flatnonzero(cube.corners),
                rail=np.flatnonzero(cube.rails & ~side), feed=np.flatnonzero(cube.rails & side),
                grain=cube.rng.random(cube.n).astype(np.float32), wire=cube.diagonals, outer=(np.abs(z)>.94),
                phase=0., beat=0., note=9., kick=9., snap=9., lift=99., film=0.,
                side=1, pitch=.4, low=0., run=0, start=0)


def add(rgb, i, col, a):
    j = np.flatnonzero(a > .008)
    rgb[i[j]] += a[j, None] * col


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,940), lift=99., note=9., kick=9., snap=9.,
                 run=0, start=0, film=0., low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        v.update(run=s.drops, film=0., start=e.beats)
        if f.track and f.track.phrase:
            v["run"] = sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                           for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.12*s.span)
    v["lift"] = 0. if s.drop or f.pad["hoist"].pressed else v["lift"]+dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap or s.drop else v["snap"]+dt
    v["note"] += dt
    v["film"] *= np.exp(-dt/16)
    if h.note:
        v.update(note=0., side=-v["side"], pitch=h.pitch, film=min(1.,v["film"]+.058))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.15))
    low = v["low"]
    v["beat"] += dt
    v["phase"] += dt*(.14+.36*s.drive+.24*low)*f.knob["current"]
    n = e.beats-v["start"]
    swap, echo = n//8%2, n//16%2
    t, lift = v["beat"], v["lift"]
    split = v["run"]>=2
    kick, snap = v["kick"], v["snap"]
    fresh = np.exp(-v["note"]/.47)
    haul = min(1., max(0.,(10-lift)/2))
    hot = max(haul, s.storm if v["run"] and s.calm<5 else 0.)
    go = max(s.drive,haul)
    rise = min(1.,lift/1.7)
    up = haul*(1-(1-rise)**3)
    bath = (1-max(up,float(f.pad["drain"].held)))*(.55+.45*go)
    coat = max(.93*e.lift, v["film"]*.84, hot)
    # The liquid surface jumps at the kick. Underneath it, ions land
    # on the outer wires first and progressively fill the gaps.
    i = v["post"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    front = z>0
    opposite = (x<0) & (split or bool(s.scene%2 and hot>.4))
    axis = np.where(opposite,-y,y)
    surface = -.39+.49*low+.14*np.sin(t*1.61+x+z)+f.knob["dip"]
    wave = surface+.49*e.thump-y
    add(rgb,i,c["bath"], ((wave>0)&(wave<.39)&front)*bath*(.41+.43*low))
    add(rgb,i,c["bead"], (np.abs(wave)<.059)*bath*(.37+.6*e.thump))
    # Metal rolls over the shoulder of the frame as the hoist takes up slack.
    tail = -.71+up*1.26+.16*np.sin(1.1*t+x)*(1-haul)+.18*e.thump
    metal = front & (axis>tail) & ((z>.93) | (haul>.1)) & ((axis<tail+.50+.65*coat) | (hot>.6))
    d = axis+1-1.96*coat-.16*x-.24*(v["grain"][i]-.5)
    gilded = metal & (d<0)
    add(rgb,i,c["tin"], (metal & ~gilded)*(.26+.24*h.shine))
    add(rgb,i,c["gold"], gilded*(.46+.27*hot+.1*low))
    # Heavy blue drops accelerate away from the retreating bar.
    age = (t*.64+.17*x+.21*z)%1.
    if haul or hot>.45:
        drip = tail-axis-1.34*age**2
        add(rgb,i,c["bath"], front*(drip<.17)*(drip>-.21)*(axis<tail)*hot)
        add(rgb,i,c["bead"], (np.abs(drip-.12)<.054)*(axis<tail)*hot)
    bolt = np.abs(y+.85-2.15*kick)
    add(rgb,i,c["bronze"], (bolt<.24)*go*front)
    add(rgb,i,c["glint"], (bolt<.072)*go*front)
    # The current follows the depth rails, with a different return path per phrase.
    i = v["feed"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    trail = (v["phase"]-.96*z+.31*x+.18*y)%1
    lane = ((y>0)==bool(swap)) | (haul>.5)
    add(rgb,i,c["bath"], (trail<.22)*lane*(.52+.38*low))
    add(rgb,i,c["glint"], (trail<.085)*lane*(.52+.45*e.air))
    add(rgb,i,c["gold"], (z>.74-1.36*low)*lane*(trail>.78)*go*.86)
    # The bottom of the tank, the rolled bar and the moving specular cut.
    i = v["rail"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    crown = (y>0) if not split else (x*y>0)
    seam = abs(x) if not echo else .78-abs(x)
    bar = crown & (z>0) & (seam>.73-1.02*max(.4*coat,up,.66*hot))
    add(rgb,i,c["gold"], bar*(.37+.63*hot))
    add(rgb,i,c["bath"], (y<0)*(z>0)*(np.abs(x)<.12+.39*low)*(.39+.56*e.thump))
    edge = abs(seam-.82+1.7*snap)
    add(rgb,i,c["glint"], (edge<.14)*(z>.93)*(y>0)*(.46+.54*go))
    add(rgb,i,c["bead"], (edge<.11)*(z<0)*go*.68)
    if hot>.45:
        shine = abs(x-.83*np.sin(t*2.2)*np.sign(y))
        add(rgb,i,c["glint"], (shine<.14)*bar*hot)
    i = v["end"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    cap = (y>0) if not split else (x*y>0)
    diag = v["wire"][i]
    add(rgb,i,c["gold"], cap*(z>0)*((~diag & v["outer"][i]) | (haul>.65))*(.29+.68*hot+.19*e.crack))
    add(rgb,i,c["bath"], (~cap)*diag*(z>0)*(.29+.63*low)*(.35+.65*go))
    add(rgb,i,c["bead"], (~cap)*diag*(z>0)*e.thump)
    rgb *= s.light*min(1.,.24+max(0.,s.togo)*.095)*(1-.22*fresh)
    # Each syllable strikes a new band, then the gold seam runs up to the hook.
    i = v["post"]
    band = np.abs(axis-(-.63+1.18*v["pitch"]+.63*min(v["note"],1.6)))
    chosen = front & ((v["x"][i]*v["side"]>0) | (hot>.7))
    note = max(fresh,h.level)
    add(rgb,i,c["gold"], chosen*(band<.24)*note*s.hero_light)
    add(rgb,i,c["glint"], chosen*(band<.089)*note*s.hero_light)
    i = v["end"]
    add(rgb,i,c["glint"], cap*(x*v["side"]>0)*(z>0)*diag*note*s.hero_light)
    rgb *= min(1.,.15+f.energy*3.5)
