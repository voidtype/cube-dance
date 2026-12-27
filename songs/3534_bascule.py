"""Odessa harbour. Each high cry works one half of a sodium-lit lifting bridge
against the weight hanging above it. Kicks rattle the piers, the backbeat
rings the warning bells and a jade tide works its way in under the deck.
At the drop both spans stand on end and the ferry cuts straight through
the gap. On the return crossing a second bow wave meets it head on."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Odessa", "artist": "Caribou", "bpm": 118.01, "seconds": 314}
SWATCHES = {"sodium": "#ff8b12", "brass": "#ea4504", "port": "#00ce9a",
            "sea": "#00867e", "lamp": "#fff1c1"}
KNOBS = {"Hoist": Knob(1, .45, 1.55), "Swell": Knob(1, .4, 1.65)}
PADS = {"Ferry": Pad("fire", "lamp"), "Raise": Pad("hold", "sodium")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    ax, az = abs(x), abs(z)
    across = cube.rails & (ax < az)
    bottom = (y<0) & (across | cube.corners)
    span = np.flatnonzero((cube.posts | bottom) & (z>0))
    high = np.flatnonzero((y>0) & (cube.rails | cube.corners) & (z>.18))
    sea = np.flatnonzero((y<0) & (cube.rails | cube.corners) & (z>-.52))
    # Follow the two bent roadways from the join, round the pier and up.
    u = np.where(bottom, np.minimum(ax, .94), 1.94 + y)
    return dict(score=Score(), hero=Hero("lead", 316, 992), span=span,
                u=u[span], arm=((x[span]>0).astype(int)+2*(z[span]<0)),
                high=high, bell=np.where(ax<az, 1-ax, 1-az)[high],
                face=np.where(z>.68, 1., .42).astype(np.float32), x=x, z=z,
                sea=sea, bow=(1-z+.64*ax)[sea], 
                tick=0., turn=0, ring=9., kick=9., boat=99., pitch=.5,
                height=np.zeros(2), pull=np.zeros(2), hot=np.zeros(2), tide=0.)


def lay(rgb, i, colour, power):
    j = np.flatnonzero(power>.012)
    rgb[i[j]] += colour*power[j,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(tick=0., turn=0, ring=9., kick=9., boat=99., hero=Hero("lead",316,992))
        for key in ("height","pull","hot"):
            v[key].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    v["tick"] += db
    v["boat"] += db
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+db
    v["ring"] = 0. if e.snap else v["ring"]+db
    second = s.drops>0 and s.drops%2==0
    age = s.since
    if s.drop or f.pad["Ferry"].pressed:
        v["boat"] = 0.
    if s.storm>.68 and e.beat and v["boat"]>14.5 and s.togo>10:
        v["boat"] = 0.
    boat = v["boat"]
    passing = min(1., max(0.,(9-boat)*.72))
    go = max(passing,s.drive)
    beat = e.beats if not s.drops else int(age)
    scene, swap, pair = (s.scene+s.drops)%3, beat//8%2, beat//16%2
    v["pull"] *= np.exp(-db/.94)
    v["hot"] *= np.exp(-db/.52)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.23 and max(v["hot"])<.51):
        v["turn"] ^= 1
        a = v["turn"] ^ swap
        v["pitch"] = h.pitch
        v["hot"][a] = 1.
        v["pull"][a] = .43+.52*h.pitch
        if pair:
            v["pull"][1-a] = .34+.42*h.pitch
    # The two leaves seesaw, move together, then one waits up for the other.
    phase = v["tick"]*np.pi/(4 if scene==0 else 2)
    sway = .5+.5*np.sin(phase+np.arange(2)*(np.pi if not pair else 0.))
    goal = (.015+.20*go*sway+.83*v["pull"])*f.knob["Hoist"]
    if scene==2:
        goal[swap] += .35*go
    if s.togo<8:
        goal *= max(0., s.togo/8)
    if passing or f.pad["Raise"].held:
        goal = np.maximum(goal, max(passing,float(f.pad["Raise"].held))*(.97+.06*sway))
    v["height"] += (np.minimum(1.08,goal)-v["height"])*(1-np.exp(-db/(.135 if passing else .32)))
    i, u, arm = v["span"], v["u"], v["arm"]
    front = v["face"][i]
    lift = v["height"][arm].astype(np.float32)
    start = 1.13*lift
    end = .94+1.51*lift
    road = (u>=start)&(u<end)
    marks = ((u-start)*4.3%1)<.59
    light = (.48+.24*go+.31*passing)*front
    lay(rgb,i,c["sodium"], road*(marks | (boat<1.2))*light)
    weight = abs(u-(2.69-1.48*lift))
    lay(rgb,i,c["brass"], (weight<.133)*front*(.57+.35*e.rumble))
    # Impact travels up from the hinge and comes back down on alternate phrases.
    k = v["kick"]
    d = abs(u-.94)
    if k<.9:
        r = (1.7-2*k if swap else 2*k)
        lay(rgb,i,c["port"],(abs(d-r)<.215)*(.28+.72*go)*front)
    # Warning bells throw two expanding arcs along the overhead wires.
    i, r = v["high"], v["ring"]
    bell = v["bell"]
    bright = v["face"][i]
    if r<1.22:
        wave = abs(bell-1.42*r+.12)
        lay(rgb,i,c["sodium"], (wave<.195)*bright*min(1.,1.22-r)*(.35+.66*go))
        lay(rgb,i,c["lamp"], (wave<.095)*bright*.74)
    hat = min(1.,e.air*3)*max(0.,1-5*abs(f.audio.beat-.52))
    lay(rgb,i,c["lamp"], (abs(bell-.21-.46*swap)<.10)*hat*bright)
    # The bass pushes alternating ranks of water past the piers.
    i = v["sea"]
    low = min(1.,e.rumble)
    v["tide"] += db*(.11+.61*low+.13*go)
    q = v["bow"]*(1.46 if scene==1 else 1.08) - v["tide"]
    if pair:
        q += v["x"][i]*.42
    reach = abs(q-np.rint(q))
    tide = (reach<(.082+.08*low)*f.knob["Swell"])*(.35+.65*go)
    lay(rgb,i,c["sea"], tide*(.64+.55*low))
    lay(rgb,i,c["port"], (reach<.065)*tide*(.35+.64*low))
    # A pointed prow travelling in depth, fanning out across the front apron.
    if passing:
        for outbound in range(1+int(second)):
            travel = v["bow"] if not outbound else v["bow"]+2*v["z"][i]
            d = (boat%4)*.79+.35-travel
            foam = (abs(d)<.125) | (abs(d-.56)<.085)
            lay(rgb,i,c["port"], ((d>0)&(d<.83))*passing*.88)
            lay(rgb,i,c["lamp"], foam*passing*.93)
        i = v["high"]
        mast = abs((abs(v["x"][i]) if second else v["x"][i])-(.74*abs(np.sin(boat*np.pi/2)) if second else .68*np.sin(boat*np.pi/2)))
        lay(rgb,i,c["port"], (mast<.32)*v["face"][i]*passing)
        lay(rgb,i,c["lamp"], (mast<.10)*v["face"][i]*passing)
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1-.17*h.shine)
    # Pearl road lamps leap off the ends on the call. A struck lamp holds
    # while the note bends and throws a smaller echo down the opposite pier.
    i = v["span"]
    heat = v["hot"].copy()
    heat[v["turn"] ^ swap] = max(heat[v["turn"] ^ swap],h.level)
    hot = heat[arm].astype(np.float32)
    tip = abs(u-end-.24*hot)
    lay(rgb,i,c["lamp"], (tip<.082+.135*hot)*front*(.43+.9*hot+.44*passing)*s.hero_light)
    lay(rgb,i,c["lamp"], (weight<.07)*front*(.28+.53*hot)*s.hero_light)
    rgb *= .18+.82*min(1.,3*f.energy)
