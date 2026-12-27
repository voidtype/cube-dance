"""Paddling Out. A saffron board scratches across the foot of the front frame, one stroke
per syllable. Green sets rear up over it, break into white spray and swallow it for a beat.
The biggest wave takes it straight up a post and over the lip into a long flat gold sea.
Next time it takes the other wall, and on the last ride its reflection comes up to meet it."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Paddling Out", "artist": "Miike Snow", "bpm": 127.99, "seconds": 217}
SWATCHES = {"glass": "#00bf81", "deep": "#006761", "foam": "#affff0",
            "board": "#ffad00", "wax": "#fff399"}
KNOBS = {"swell": Knob(1, .55, 1.45), "paddle": Knob(1, .35, 1.65)}
PADS = {"ride": Pad("fire","board"), "duck": Pad("hold","glass")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Signed distance from the centre of the beach, up either jamb and onto the crest.
    u = x / np.maximum(abs(x), abs(y))
    v = y / np.maximum(abs(x), abs(y))
    shore = np.where(-v >= abs(u), u, np.where(v >= abs(u), np.sign(x)*(4-abs(u)),
                                               np.sign(x)*(2+v)))
    return dict(score=Score(), hero=Hero("voice", 300, 960), x=x, y=y, z=z,
                front=np.flatnonzero(z>.75), shore=shore, grain=cube.rng.random(cube.n).astype(np.float32),
                depth=.24+.76*(z>-.1).astype(np.float32), beach=abs(shore),
                sea=0., stroke=0., push=0., note=9., kick=9., slap=9., surf=99.,
                side=1, ride=0, start=0, bass=0., hand=1)


def paint(out, c, amount, led=None):
    if led is None:
        for k in range(3):
            out[:,k] += c[k]*amount
    else:
        j = np.flatnonzero(amount>.01)
        out[led[j]] += c*amount[j,None]


def render(f, rgb):
    w, c = f.state, f.colour
    if f.discontinuity:
        w.update(sea=0., stroke=0., push=0., note=9., kick=9., slap=9., surf=99.,
                 ride=0, start=0, bass=0., hero=Hero("voice",300,960))
    h = w["hero"]
    s = w["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    x,y,z = w["x"],w["y"],w["z"]
    if s.drop or f.pad["ride"].pressed:
        w["ride"] += 1
        if s.drop and f.track and getattr(f.track,"phrases",None):
            w["ride"] = max(1, sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1))
        w.update(surf=0., start=e.beats, side=1 if w["ride"]%2 else -1, sea=0.)
    else:
        w["surf"] += dt
    r, side = w["surf"], w["side"]
    bar = (e.beats-w["start"])//8
    act = (s.scene + w["ride"])%3
    ride = min(1.,max(0.,(10-r)/2))
    go = max(s.drive,ride)
    w["kick"] = 0. if e.kick or s.drop else w["kick"]+dt
    w["slap"] = 0. if e.snap else w["slap"]+dt
    if e.snap:
        w["hand"] *= -1
    if h.note:
        w["note"] = 0.
        w["push"] += .42+.48*h.pitch
    w["note"] += dt
    take = w["push"]*(1-np.exp(-dt/.13))
    w["push"] -= take
    w["stroke"] += (take+dt*(.21+.34*go))*f.knob["paddle"]
    w["bass"] += (e.rumble-w["bass"])*(1-np.exp(-dt/.21))
    bass = w["bass"]
    w["sea"] += dt*(.18+go*(.32+.33*bass)+.16*s.storm)
    tide = w["sea"]
    front = w["depth"]
    # A wave leans forwards until the lip turns back over itself. Alternating
    # lines of swell come from the left, the right, then both sides of the bay.
    slope = x*side*(1-2*(bar%2)) if act != 2 else 1.45*abs(x)-.6
    roll = .48*np.sin(2.7*z+.85*tide)+.31*slope
    water = y + roll + (.57+.22*(bar//2%2))*z + .18*np.sin(3.3*y-1.7*tide+slope)
    gap = 2.18 if act!=1 else 1.84
    deep = (tide-water)/gap
    depth = (deep-np.floor(deep)) * gap
    thick = f.knob["swell"]*(.27+.12*go+.20*bass)
    light = (.50+.42*go+.22*ride)*front*(1-.22*h.level)
    paint(rgb,c["deep"], (depth<thick)*(1-.46*depth)*light)
    paint(rgb,c["glass"], (depth<thick*.61)*light*(.64+.36*bass))
    paint(rgb,c["foam"], (depth<.055+.04*e.air)*light*(.32+.42*go))
    # The kick pushes a pair of wakes apart across the sand and up the posts.
    a = w["kick"]
    if a < 1.1:
        d = 2.52*a+.18-w["beach"]+.24*(1-z)
        wake = np.clip(1-d/.55,0,1)*(d>0)*go*front
        paint(rgb,c["glass"], wake*1.28)
        paint(rgb,c["foam"], wake*(d<.15)*.74)
    # A snare tears spray off the lip. It shatters progressively on the way down.
    a = w["slap"]
    if a<1.35:
        dist = (1-y)+.56*(1-x*w["hand"])+.34*(1-z)
        fan = .46+2.8*a-dist
        spray = (fan>0)*(fan<.56)*(w["grain"]>.16+.46*a)
        paint(rgb,c["foam"],spray*front*go*(1-.68*a))
    # The big set climbs with the board. On the other side, a flat gold
    # horizon breaks into little reflections streaming towards the crowd.
    if ride:
        rise = min(1., r/2.5)
        level = -1.+2.*(1-(1-rise)**2)
        lip = level-y+.25*(1-z)+.15*(1-side*x)*(1-rise)
        rgb *= (1-.91*ride*rise*(abs(lip)<.28))[:,None]
        paint(rgb,c["glass"],(abs(lip)<.27)*ride*front*(1-rise))
        paint(rgb,c["foam"],(abs(lip)<.105)*ride*front*(1-rise))
        glitter = (np.sin(9*z-4*tide+2.4*x)>.08) | (z>.76)
        paint(rgb,c["board"],(abs(lip)<.18)*glitter*ride*(.4+.65*rise))
        if w["ride"]>=2:
            paint(rgb,c["board"],(abs(y+level)<.12)*(z>.75)*ride*.72)
    tension = min(1.,max(0.,s.togo/8))
    rgb *= s.light*(.2+.8*tension)
    # The yellow board has a waxed nose and a black pocket of water around it.
    i = w["front"]
    t = w["stroke"]
    pos = (.76+.68*go)*np.sin(t)
    sign = 1 if np.cos(t)>0 else -1
    if r<8:
        pos = side*(.66+2.34*(1-(1-min(1.,r/2.5))**2)+2.8*max(0.,r-2.5)/5.5)
        sign = side
    pulse = max(h.level,np.exp(-w["note"]/.37))
    duck = f.pad["duck"].held or (r>=8 and w["slap"]<.22 and go>.6)
    lag = sign*(pos-w["shore"][i])
    lag -= 8*np.rint(lag/8)
    width = .29+.24*pulse
    board = (lag>-.09)&(lag<width)
    rgb[i[abs(lag)<width+.14]] *= .03
    hot = (.82+.58*pulse)*s.hero_light
    paint(rgb,c["board"],board*hot*(.24 if duck else 1.),i)
    paint(rgb,c["wax"],board*(lag<.12)*hot*(not duck),i)
    paint(rgb,c["foam"],(lag>width+.07)*(lag<width+.25+.58*pulse)*
          (w["grain"][i]>.37)*hot*.59,i)
    if w["ride"]>=3 and ride:
        paint(rgb,c["wax"],(abs(w["shore"][i]+side*(4-abs(pos)))<.24)*ride,i)
    rgb *= min(1.,.22+3*f.energy)
