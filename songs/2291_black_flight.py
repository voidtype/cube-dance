"""Clandestine. An unmarked aircraft banks over a field, visible only as a bite
out of two blue arcs. Each high call exposes a pair of bright wingtips. Crooked
rows of oil pots catch one by one below, flaring under the engines. Wheels down
splits the rows, blows out the flames and throws two long wakes up the frame.
The return pass comes in from the opposite end. Only blue arcs remain at dawn.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Clandestine", "artist": "Ekcle", "bpm": 126.0, "seconds": 300}
SWATCHES = {"field": "#103ddd", "sky": "#218fff", "oil": "#ff4204",
            "wick": "#ffa218", "lamp": "#fff2bd"}
KNOBS = {"bank": Knob(1, 0, 1.7), "fuel": Knob(1, .45, 1.65)}
PADS = {"flyby": Pad("fire", "sky"), "relight": Pad("hold", "wick")}


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32) / 1.30).T
    across = cube.rails & (np.abs(x) < np.abs(z))
    face = np.flatnonzero(cube.posts | across | cube.corners)
    # Each half of the skyline unrolls from roof centre to ground centre.
    path = np.where(cube.posts | cube.corners, 1-y*.5,
                    np.where(y > 0, abs(x)*.5, 2-abs(x)*.5))
    floor = np.flatnonzero((cube.rails | cube.corners) & (y < 0))
    side = np.flatnonzero(cube.rails & ~across & (y > 0))
    row = np.where(across, np.abs(x), 2-z)[floor]
    # Each wick has its own tilt and width.
    cell = np.floor(row*4).astype(int)
    jitter = cube.rng.uniform(-.17, .17, (2, 13)).astype(np.float32)
    return dict(score=Score(), hero=Hero("lead", 380, 1020), face=face,
                d=path[face], sign=np.sign(x[face]), front=z[face] > 0,
                side=side, depth=z[side], floor=floor, row=row, near=z[floor] > -.72,
                wick=row*4-cell-.5+jitter[(x[floor]>0).astype(int), cell],
                trail=np.zeros((cube.n,3),np.float32), clock=0., roll=0., pitch=.4, note=9., kick=9., snap=9., turn=1,
                pass_age=99., low=0., count=0)


def paint(rgb, i, tone, a):
    j = np.flatnonzero(a > .01)
    ix, value = i[j], a[j].astype(np.float32)
    for ch in range(3):
        rgb[ix,ch] += value*tone[ch]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v['trail'].fill(0)
        v.update(hero=Hero("lead",380,1020), clock=0., roll=0., note=9.,
                 kick=9., snap=9., pass_age=99., low=0., count=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["clock"] += b
    v["pass_age"] = 0. if s.drop or f.pad["flyby"].pressed else v["pass_age"]+b
    age = v["pass_age"]
    land = min(1.,max(0.,(10-age)/2))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["turn"] *= -1
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.26):
        v.update(note=0., pitch=h.pitch, count=v["count"]+1)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.17))
    low, t, k, snap = v["low"], v["clock"], v["kick"], v["snap"]
    go = max(s.drive, land)
    act = (s.scene+s.drops)%4
    flip = 1-2*(e.beats//8%2)
    lift = min(1.,max(0.,(20-s.togo)/19))
    power = .25+.75*min(1.,3*f.energy)
    note = max(np.exp(-v["note"]/.48),h.level)
    # Roll into the wind on the snare, then straighten out on final.
    v["roll"] += b*(.18+.21*go+.22*low)*f.knob["bank"]
    bank = (.18*np.sin(v["roll"])+.18*v["turn"]*np.exp(-snap/.53))*(1-lift)
    height = .68 + (.23+.13*go)*np.sin(v["roll"]*.51) + .17*(v["pitch"]-.5)
    height += (1.52-height)*lift
    if land:
        height = 1.67-1.31*abs(np.sin(age*np.pi/4))
        bank = .21*np.sin(age*2.36)
    i, d, sign, front = v["face"], v["d"], v["sign"], v["front"]
    both = (act in (1,3)) | (e.beats//16%2 == 1)
    depth = np.where(front,1.,(.205 if land else .20 if both and act==3 else .045))
    q = d-height-bank*sign-(~front)*.22*np.sin(.5*t)
    gap = .105+.115*low+.04*go
    arc = np.clip((.325+.085*go+.09*land-abs(q))*24,0,1)*(abs(q)>gap)
    paint(rgb,i,c["field"],arc*depth*(.42+.27*go+.3*land))
    # Engines pull blue vapour off the trailing edge in two broad ribbons.
    plume = q-.29-.16*np.sin(t*.7+sign*flip)
    paint(rgb,i,c["sky"], (abs(plume)<.045+.096*low)*(q>gap)*front*(.28+.56*low))
    cut = abs(d-(.04+1.98*min(1.,snap*1.5)))
    paint(rgb,i,c["sky"],(cut<.12)*(abs(q)>gap)*depth*go*max(0.,1-snap))
    j, z = v["side"], v["depth"]
    cloud = abs(z*flip-.68*np.sin(v["roll"]))
    paint(rgb,j,c["field"],(cloud<.12+.13*go)*(.21+.32*go))
    paint(rgb,j,c["sky"],(abs(z+1-2.8*snap)<.21)*go)
    # The kick runs out from the landing marks and lifts both front flames.
    j, r, w = v["floor"], v["row"], v["wick"]
    ahead = r if s.drops<2 else 3-r
    hit = abs(r-3*k)
    fuel = f.knob["fuel"]
    ready = (r<min(3.,.46+.075*t+.48*go)) * v["near"]
    flame = np.clip((.10+.067*go+.061*low+.06*np.sin(9*r+4*t)-abs(w))*12+.5,0,1)
    alive = np.ones_like(w)
    if age<10 and not f.pad["relight"].held:
        # A surge of downwash, then cold tyre tracks.
        wind = ahead-age*.92
        alive = np.clip((wind+.14)*5,0,1)
        paint(rgb,j,c["lamp"],(abs(wind)<.22)*v["near"]*1.1)
        paint(rgb,j,c["sky"],(wind<-.2)*(abs(w)<.22)*v["near"]*land*.78)
    flare = flame*ready*alive*fuel
    paint(rgb,j,c["oil"],flare*(.39+.46*go+.28*e.thump))
    paint(rgb,j,c["wick"],(abs(w)<.085)*flare*(.48+.38*e.air))
    paint(rgb,j,c["wick"],(hit<.25)*ready*alive*go)
    boot = abs(d-1.58+min(k,.95)*.83)
    paint(rgb,i,c["oil"],(boot<.101+.05*low)*depth*go*max(0.,1-k)*fuel)
    if land:
        wake = abs(d-1.53+.89*abs(np.sin(age*np.pi/3+sign*.43)))
        paint(rgb,i,c["sky"],(wake<.209)*depth*land)
        paint(rgb,i,c["lamp"],(wake<.067)*depth*land)
    rgb *= s.light*(1-.81*lift)*power*(1-.22*note)
    # Each pitched call picks out the two edges of the moving black silhouette.
    edge = q - gap*(1 if v["count"]%2 else -1)
    lit = (abs(edge)<.047+.054*note)*front*s.hero_light*power
    paint(rgb,i,c["lamp"],lit*(.48+.75*note))
    paint(rgb,i,c["wick"],(abs(q+gap)<.034)*front*note*s.hero_light*power)
    # Brief afterglow in the oil and vapour, with no delay on attacks.
    v['trail'] *= np.exp(-b/.135)
    np.maximum(rgb, v['trail'], out=rgb)
    v['trail'][:] = rgb
