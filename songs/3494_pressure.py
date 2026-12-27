"""A white foam cup tied to a submarine. The voice bobs its rolled lip, every
kick shrinks the ribbed body, and fathom marks rise as the blue sea darkens.
At the bottom six opposed pressure fronts bite down around a tiny intact cup.
On the second descent a second cup dives upside-down against the first, then
the pressure releases one axis at a time and the pair come up in bubbles."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Topic - Pressure", "artist": "Arlo", "bpm": 126.0, "seconds": 189}
SWATCHES = {"foam": "#fffdef", "gauge": "#40dcff", "sea": "#005aff", "deep": "#1025a8"}
KNOBS = {"cup": Knob(1., .55, 1.45), "depth": Knob(1., .25, 2.)}
PADS = {"vent": Pad("fire", "gauge"), "twin": Pad("hold", "foam")}


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32)/1.3).T
    axis = np.argmin(np.abs(cube.xyz), axis=1)
    u = np.choose(axis, (x, y, z))
    return dict(score=Score(), hero=Hero("voice", 320, 920), y=y, x=x, z=z,
                axis=axis, u=u, edge=cube.edges, joint=cube.corners,
                cross=cube.diagonals, post=cube.posts, front=z>.69,
                cord=(np.abs(x)>.93) & (z>.93),
                t=0., kick=8., snap=8., vent=8., start=0, mark=0.,
                pitch=.5, note=9., depth=0., target=0., bass=0., side=1, dive=0)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",320,920), kick=8., snap=8., vent=8., start=0,
                 note=9., depth=0., target=0., bass=0., mark=0., t=0., dive=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, depth=1., target=1., dive=s.drops)
        if f.track and f.track.phrase:
            v["dive"] = max(s.drops, sum(p.kind=="chorus" and
                (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.2*s.span))
    n = e.beats-v["start"]
    pair = v["dive"] >= 2 or f.pad["twin"].held
    act, answer = n//32 % 4, n//8 % 2
    burst = min(1., max(0., (10-s.since)/2))
    go = max(s.drive, burst)
    v["t"] += db
    v["note"] += db
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.28):
        v.update(note=0., pitch=h.pitch)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+db
    v["snap"] = 0. if e.snap else v["snap"]+db
    if e.snap:
        v["side"] *= -1
    v["vent"] = 0. if f.pad["vent"].pressed else v["vent"]+db
    if e.kick:
        v["target"] = min(1., v["target"]+.049*f.knob["depth"])
    if s.calm>3 or (s.since>10 and n%32>=25 and s.togo>16):
        v["target"] = max(0., v["target"]-.18*db)
    v["target"] = max(v["target"], e.lift*.94, burst)
    v["depth"] += (v["target"]-v["depth"])*(1-np.exp(-db/.19))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-db/.105))
    depth, low, t = v["depth"], v["bass"], v["t"]
    kick, snap = v["kick"], v["snap"]
    v["mark"] += db*(.12+.57*go+.38*e.thump)*f.knob["depth"]
    x,y,z,u = v["x"],v["y"],v["z"],v["u"]
    post, front = v["post"],v["front"]
    a = v["axis"]
    sea = c["sea"]*(1-.78*depth)+c["deep"]*.78*depth

    def paint(mask, tone, strength):
        i = np.flatnonzero(mask)
        rgb[i] += tone*strength

    # Tick marks: a long one every fourth fathom, the rest on the outer chord.
    scale = 4.8*y-v["mark"] + (x<0)*answer*.5
    tick = np.abs(scale-np.rint(scale))
    major = np.rint(scale).astype(int)%4==0
    paint(post & (tick<.093) & (major | (abs(x)>.92)) & (front | major), c["gauge"], .36+.43*low)
    # Ballast in the bottom truss. The sub widens the water trapped at each end.
    tank = (y<-.69) & v['edge'] & (front | ((a==2) & (x*v['side']>0))) & ~post
    edge = np.abs(u)
    fill = .71-.29*low+.10*np.sin(2*t+z*3)
    paint(tank & (edge>fill) & (edge<.83) & ~v["cross"], sea, .30+.58*go)
    paint(tank & (abs(edge-fill)<.052), c["gauge"], .32+.64*go)
    # One pair of walls per axis. At impact they all close, then on each
    # kick they spring out. In the long second chorus they unlock in turns.
    k = min(1.,kick*2.9)
    press = (.71-.57*(1-(1-k)**3)) if kick<.35 else .14+.54*min(1.,(kick-.35)*1.38)**2
    lag = ((a+act)%3)*(.115 if pair and not burst else .0)
    if burst:
        press = .12+.34*min(1.,kick)**2
    width = .061+.042*low+.047*burst
    wall = edge-press-lag
    active = v["edge"] & (front | ((a==2) & (y*x*(1-2*answer)>0)) | bool(burst))
    if n//16%2 and not burst:
        active &= front | (z*x*(1-2*answer)>0)
    paint(active & (abs(wall)<width), c["sea"], (.22+.62*go+.31*burst)*(.72+.28*e.thump))
    paint(active & (abs(wall+width)<.029), c["gauge"], (.25+.68*go)*(.48+.52*e.thump))
    # Snare cracks the seals at the top. Air runs out through the two valves.
    cap = (y>.69) & ~post & (front | (a==2))
    travel = edge if answer else u*v["side"]*.5+.5
    if snap<1:
        paint(cap & (abs(travel-min(1.,snap*1.48))<.16), c["gauge"],
              (.47+.50*go)*(1-snap))
    paint(v["joint"] & v["cross"] & (front | bool(burst)) & ((x*y>0)==bool(answer)),
          c["sea"], (.26+.64*low)*go)
    air = max(e.air*max(0.,1-abs(f.audio.beat-.52)*5), max(0.,1-v["vent"]/3))
    bubble = y*3.1-2*v["mark"]+.2*np.sin(x*8+t)
    if air>.04:
        paint(post & (abs(bubble-np.rint(bubble))<.091), c["gauge"], air*.72)
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1+.27*burst)

    # The printed ribs, thick double lip and foot stay in the same proportions.
    # Cut black water around them, so a tiny cup still reads against the slam.
    note = max(h.level, np.exp(-v["note"]/.47))
    height = min(.49,(.43-.285*depth)*(1-.19*e.thump)*f.knob["cup"])
    centre = (.22-.32*depth)+.14*np.sin(t*.73)+.33*(v["pitch"]-.5)
    centre = centre*(1-burst) + (.36*burst if pair else 0.)
    for side in ((1,-1) if pair else (1,)):
        p = post & front & (x*side>0)
        d = (y*side-centre)/height
        rgb[np.flatnonzero(p & (abs(d)<1.38))] *= .025
        paint(p & v["cord"] & (d>1), c["gauge"], .27*s.hero_light)
        body = p & (d>-.96) & (d<.61)
        rib = body & (np.cos(d*13)>.15)
        light = s.hero_light*(.49+.37*depth+.27*note)
        paint(body, c["foam"], light*.29)
        paint(rib | (p & (abs(d-.87)<.17)), c["foam"], light)
        paint(p & (abs(d+.86)<.09), c["gauge"], light)
        if v["note"]<.65:
            paint(p & (abs(d-1.12-v["note"]*1.8)<.14), c["foam"], note*s.hero_light)
    rgb *= min(1.,.12+3.4*f.energy)
