"""Opus from the cab of a night express. Every pluck throws a distinct
sleeper under the two running rails. Their spacing drives the train, from
widely separated silver ties to a streak of light. At the drop the floor
turns white and the tracks climb vertically. Then the train banks left,
flies upside down on the third run and coasts to a stop as the notes thin."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Opus", "artist": "Eric Prydz", "bpm": 126.2, "seconds": 544}
SWATCHES = {"chrome": "#86bfdc", "arc": "#d7fcff", "night": "#1632ff",
            "speed": "#008aff"}
KNOBS = {"throttle": Knob(1., .45, 1.65), "gauge": Knob(1., .55, 1.3)}
PADS = {"bank": Pad("toggle", "speed"), "takeoff": Pad("fire", "arc")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Distance along either rail. The sleepers round the bend at the foot
    # of the front posts and disappear down the ceiling into the tunnel.
    long = cube.rails & (abs(x)>abs(z))
    bend = (z>.74) & (cube.posts | cube.corners)
    rail = np.flatnonzero(long | bend)
    d = np.where(long, np.where(y<0, (z-1)/2, 1+(1-z)/2), (y+1)/2)
    outside = (abs(cube.xyz)>1.25).sum(axis=1)
    return dict(score=Score(), synth=Hero("lead", 325, 906),
                rail=rail, d=d[rail], left=np.sign(x[rail]), outer=outside[rail]>=2,
                front=bend[rail], lattice=cube.diagonals[rail],
                sill=np.flatnonzero(cube.rails & ~long & (z>0) & (y<0)),
                bridge=np.flatnonzero(cube.rails & ~long & (z>0) & (y>0)),
                tunnel=np.flatnonzero((z<0)&(cube.posts | cube.corners)), y=y, x=x,
                t=0., distance=0., ties=[], speed=0., pitch=.45, wait=9., 
                snap=9., kick=9., age=99., run=0, start=0, low=0., tilt=0., climb=0.)


def lay(rgb, idx, colour, a):
    j = np.flatnonzero(a>.009)
    if j.size:
        rgb[idx[j]] += colour*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(speed=0., distance=0., ties=[], wait=9., snap=9., kick=9., run=0,
                 start=0, age=99., low=0., tilt=0., climb=0., synth=Hero("lead",325,906))
    h = v["synth"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    v["t"] += b
    v["age"] += b
    if s.drop or f.pad["takeoff"].pressed:
        v.update(age=0., run=v["run"]+1, start=e.beats)
        if s.drop and f.track and f.track.phrase:
            v["run"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+s.span*.45)
    age,n,t = v["age"],e.beats-v["start"],v["t"]
    rush = min(1.,max(0.,(13-age)/5))
    kind = f.track.phrase.kind if f.track and f.track.phrase else ""
    rolling = min(1.,.15+t/80) if not v["run"] else 1.
    if kind=="intro" or kind=="outro":
        rolling = .16
    elif kind=="down":
        rolling = min(.75,.21+v["speed"]*.45)
    go = max(s.drive*rolling,rush)
    open_air = max(rush,s.storm if v["run"] else 0.)
    dim = .16+.84*max(0.,min(1.,s.togo/8))
    scene = (s.scene+v["run"])%4
    inverted = v["run"]==3 and (age<16 or n//16%2==0)
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    bass = v["low"]

    # A change of pitch with no silence between attacks also counts.
    # Sum the attacks over a decaying four-beat window. The actual wheels
    # accelerate smoothly while the new sleeper lands on the very frame.
    v["wait"] += b
    strike = h.note or (h.on and v["wait"]>.215 and abs(v["pitch"]-h.pitch)>.115)
    v["speed"] *= np.exp(-b/4)
    if strike:
        v.update(wait=0., pitch=h.pitch)
        v["speed"] = min(1.12,v["speed"]+.086)
    speed = min(1.,v["speed"])*rolling
    v["distance"] += b*f.knob["throttle"]*(.12+.85*speed+.32*bass*go+.23*rush)
    mile = v["distance"]
    if (strike and (not v["ties"] or mile-v["ties"][-1][0]>.18)) or s.drop:
        v["ties"].append((mile,v["pitch"]))
    v["ties"] = [(p,q) for p,q in v["ties"][-9:] if mile-p<2.24]
    # The banking train puts one rail higher than the other, then changes
    # camber with the phrase. A bend in the rail is led by the blue tip.
    bank = v["run"]==2 or scene==3 or f.pad["bank"].active
    target = (.33 if bank else .085)*np.sin(.785*t)*(1 if n//8%2 else -1)
    v["tilt"] += (target-v["tilt"])*(1-np.exp(-b/.31))
    v["climb"] += (open_air-v["climb"])*(1-np.exp(-b/2))
    up = v["climb"]
    i,d,side = v["rail"],v["d"],v["left"]
    if inverted:
        d = 1-d
    track = d+side*v["tilt"]
    high = .07+.30*speed+.23*bass*go+.71*up
    if age<4:
        high = .18+.34*age
    if scene==2 and age>16:
        high += .28*np.sin(t*.39)
    edge = track-high
    steel = (edge<0)&(edge>-(.95+.35*go))&v["outer"]&~v["lattice"]
    lay(rgb,i,c["chrome"],steel*(.46+.25*speed+.25*up))
    lay(rgb,i,c["speed"],(abs(edge)<.069)*(.58+.35*bass))
    # Blue motor windings close around the moving rails on the bass.
    winding = abs(track*2.5-mile*.54-np.rint(track*2.5-mile*.54))
    power = (winding<.06+.14*bass)&(track<high)&~v["outer"]&v["front"]
    lay(rgb,i,c["night"],power*(.22+.7*bass)*go)
    # A wheel blow runs from the ground up both rails. The overhead
    # gantry drops towards it on the clap. Distant tunnel lamps recede.
    jolt = track-1.61*v["kick"]
    gate = 1-track-1.48*v["snap"]
    lay(rgb,i,c["speed"],(abs(jolt)<.135)*go*max(0.,1-.84*v["kick"]))
    lay(rgb,i,c["chrome"],(abs(gate)<.086)*go*max(0.,1-v["snap"]))
    i = v["tunnel"]
    p = v["y"][i]*1.45-mile*.39
    lay(rgb,i,c["night"],(abs(p-np.rint(p))<.061)*(.14+.39*open_air))
    # White speed as the ties fuse, then a widening blue ascent. On the
    # second pass the two sides take off a half beat apart.
    if rush:
        i = v["rail"]
        launch = age-(.68*(side>0) if v["run"]==2 else 0.)
        window = track-.34*launch
        lay(rgb,i,c["speed"],(window<.2)*(window>-.43)*rush)
        lay(rgb,i,c["arc"],(abs(window)<.074)*rush)
        lay(rgb,i,c["night"],v["lattice"]*rush)
    i = v["sill"] if inverted else v["bridge"]
    x = v["x"][i]
    cut = abs(x)-.86+1.64*v["snap"]
    lay(rgb,i,c["speed"],(abs(cut)<.24)*go)
    p = x*(4 if n//8%2 else 6)
    lay(rgb,i,c["chrome"],(abs(p-np.rint(p))<.09)*min(1.,2*e.air)*go)
    rgb *= s.light*dim*(1-.26*h.shine)

    # A pluck opens two approaching headlights out to the note's gauge.
    # Each leaves its own silver crossbar high on the cab window.
    i = v["bridge"] if inverted else v["sill"]
    x = abs(v["x"][i])
    g = (.16+.48*v["pitch"])*f.knob["gauge"]
    hit = max(h.level,np.exp(-v["wait"]/.39))
    lamp = abs(x-g)
    hero = s.hero_light*(.55+.45*dim)
    lay(rgb,i,c["night"],(lamp<.21)*(.52+.39*go)*hero)
    lay(rgb,i,c["arc"],(lamp<.075+.053*hit)*(.33+.53*hit)*hero)
    if rush:
        lay(rgb,i,c["arc"],(x<.85)*rush*max(.22,1-age*.3))
    i = v["rail"]
    sleepers = np.zeros_like(track)
    for then,pitch in v["ties"]:
        a = mile-then
        delta = track-a
        width = .035+.028*pitch+.011*open_air
        tie = np.clip((width-abs(delta))*43+.4,0,1)*max(0.,1-a*.64)
        np.maximum(sleepers,tie,out=sleepers)
    lay(rgb,i,c["arc"],sleepers*hero*np.where(v["front"],.74,.24)*(track<.34+.79*rolling+.29*up))
    rgb *= min(1.,.33+3.3*f.energy)
