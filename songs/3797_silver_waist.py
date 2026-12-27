"""Swoon in a lava lamp. Strawberry wax rises, a glacier-blue tear falls,
the synth plucks bright pearls from their skins. The two bodies meet at a
silver waist on both posts and turn over. Later drops produce double beads,
diagonal tides and finally a cascade of little lamps."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Swoon", "artist": "The Chemical Brothers", "bpm": 123.93, "seconds": 365}
SWATCHES = {"berry": "#ff1746", "blue": "#009fff", "hot": "#ff8052", "ice": "#75faff", "pearl": "#fff6f2"}
KNOBS = {"viscosity": Knob(1., .45, 1.8), "wax": Knob(1., .6, 1.4)}
PADS = {"fuse": Pad("fire", "pearl"), "invert": Pad("toggle", "blue")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    # Unfold the glass from the centre of the floor along each post to
    # the centre of the roof. Curvature across a tube rounds the wax.
    i = np.flatnonzero(z>.73)
    u = y[i] + np.sign(y[i])*np.maximum(0., .86-abs(x[i]))
    curve = .52*(z[i]-.91) + .23*(np.maximum(abs(y[i]),abs(x[i]))-.91)
    outer = (np.abs(cube.xyz)>1.26).sum(axis=1)>=2
    feet = np.flatnonzero(cube.rails & (z<.73) & outer)
    run = np.where(abs(x[feet])>.79, z[feet], x[feet])
    return dict(hero=Hero("lead", 485, 780), score=Score(), i=i, u=u, curve=curve,
                side=np.sign(x[i]), feet=feet, run=run, high=y[feet]>0,
                post=np.flatnonzero(cube.posts & (z<0) & outer), y=y, x=x, clock=0., flow=0.,
                note=9., pitch=.5, launch=1, beads=[], start=0, turn=99., act=0,
                kick=9., snap=9., heat=0., bass=0., glass=np.empty((3,len(i)), np.float32))


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",485,780), clock=0., flow=0., note=9., beads=[],
                 start=0, turn=99., act=0, kick=9., snap=9., heat=0., bass=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["clock"] += b
    v["turn"] += b
    v["note"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if s.drop or f.pad["fuse"].pressed:
        v.update(turn=0., start=e.beats, flow=0., act=(v["act"]+1)%4)
        if s.drop and f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not n or f.track.phrases[n-1].kind!="chorus")
                           for n,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))%4
    age = v["turn"]
    n = e.beats-v["start"]
    mode = (v["act"]+s.scene)%4
    slam = min(1., max(0.,(10-age)/2))
    go = max(s.drive, slam)
    v["heat"] += (go-v["heat"])*(1-np.exp(-b/.9))
    heat = max(slam, v["heat"])
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-b/.16))
    bass = v["bass"]
    spin = -1 if f.pad["invert"].active else 1
    v["flow"] += b*(.16+.23*heat+.11*s.storm)/f.knob["viscosity"]
    t = v["flow"]
    # On contact the two liquids share a surface. Then they trade places.
    # The second pair lags behind, then catches up every other eight beats.
    i, u, side = v["i"], v["u"], v["side"]
    opposite = n//8%2
    lag = (side>0)*(.44+1.23*opposite)*min(1.,age/4)
    phase = t+lag
    split = np.sin(phase)
    if not s.drops and age>16 or s.calm>5:
        split = .66+.34*split
    if mode==3:
        split = split*side
    if mode==0 and age<32:
        split = np.sin(phase*1.65)
    mid = (.12+.23*heat)*np.sin(phase*.51+side*1.4)*min(1.,age/2)
    mid += .13*(e.thump-e.crack)*heat
    reach = (1.19+.25*(1-heat))*split
    if s.togo<8:
        reach *= .18+.82*s.togo/8
    early = not s.drops and s.opened<48
    size = f.knob["wax"]*(.20+.087*heat+.114*bass+.14*slam)*(.78 if early else 1.)
    glass = v["glass"]
    glass.fill(0.)
    power = (.47+.29*heat+.26*slam)*(.66 if early else 1.)*(.21+.79*min(1.,s.togo/8))
    # Curved skins, bright meniscus and a thin neck to the nearest bead.
    surfaces = []
    for j, (tone, edge) in enumerate((("berry","hot"),("blue","ice"))):
        sign = (1-2*j)*spin
        centre = mid-sign*reach
        delta = u-centre
        dist = abs(delta) + sign*v["curve"] + .046*np.sin(8*u+phase*2+sign*side)
        r = size*(1+.21*sign*np.sin(phase)+.13*(e.crack if j else e.thump))
        if mode in (0,2) and (s.drops or age<16):
            # Pinch each drop in two, with a narrow bridge of wax.
            gap = (.23 if mode==2 else .34)*(.55+.45*np.cos(phase*1.6))
            dist = abs(dist-gap)
            r *= .66
        body = np.clip((r-dist)*20,0,1)
        rim = np.clip(1-abs(dist-r+.058)*12,0,1)
        surfaces.append(body)
        glass += c[tone][:,None]*(body*(1-.65*rim)*power)
        glass += c[edge][:,None]*(rim*power)
    join = np.minimum(*surfaces)
    glass += c["pearl"][:,None]*(join*(.46+.52*slam)*power)
    # A smaller image on the far glass, torn apart by the bass.
    k = v["post"]
    trail = v["y"][k] - .71*np.cos(t-.9)*np.sign(v["x"][k])
    rgb[k] += c["blue"]*((abs(trail)<.24+.27*bass)*(.15+.38*heat))[:,None]
    rgb[k] += c["berry"]*((abs(trail+.65)<.23)*heat*.53)[:,None]
    # Heater under the flask, then the splash against its lid. The kick
    # drives a pair of coals together. The clap shreds the blue cap.
    k, x, roof = v["feet"], v["run"], v["high"]
    coal = abs(abs(x)-.62*min(1.,v["kick"]*1.7))
    press = .13+.22*bass+.15*e.thump
    rgb[k] += c["berry"]*((coal<press)*(~roof)*(.21+.66*heat)*(.57+.43*e.thump))[:,None]
    drip = abs(x+.62-1.32*min(1.,v["snap"]*1.8))
    rgb[k] += c["ice"]*((drip<.32)*roof*max(0.,1-v["snap"])*go)[:,None]
    if slam or n//16%2:
        rgb[k] += c["blue"]*((abs(np.sin(6*x-2*t))<.48)*roof*(.36*heat+.48*slam))[:,None]
    rgb *= s.light
    glass *= s.light
    # Front synth notes leave the skin in either direction. Each new
    # attack has its own bead, even if the preceding one is still falling.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.145 and v["note"]>.21):
        v["pitch"], v["note"] = h.pitch, 0.
        v["launch"] *= -1
        v["beads"] = v["beads"][-2:]+[[0.,v["launch"],(h.pitch-.5)*1.55,spin if h.pitch>.38 else -spin]]
    for bead in v["beads"]:
        a, hand, height, direction = bead
        bead[0] += b
        centre = height+direction*(.57*a+.29*a*a)/f.knob["viscosity"]
        d = abs(u-centre+v["curve"]*.56)
        show = (side==hand) | (slam>.2)
        pearl = np.clip((.145+.053*h.level-d)*22,0,1)*show
        glass += c["pearl"][:,None]*(pearl*np.exp(-a/.58)*s.hero_light)
    v["beads"] = [one for one in v["beads"] if one[0]<2.1]
    rgb[i] = glass.T
    rgb *= min(1.,.19+3.25*f.energy)
