"""Sunny as a struck-out sun. A brass yellow O holds a white diagonal pin, seen where
its two ends bite the rim. The voice tips it to a new angle, the snare saws a wider notch.
Kick the pin out and the two halves peel back onto the sides, exposing midnight blue.
The next eclipse splits top from bottom. The last one opens a four-leaf shutter."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Sunny", "artist": "Marvin Gaye", "bpm": 128.0, "seconds": 383}
SWATCHES = {"sun": "#ffec03", "blue": "#172aff", "pin": "#fffed6", "brass": "#ce7600"}
KNOBS = {"tilt": Knob(0,-.95,.95), "aperture": Knob(1,.45,1.55)}
PADS = {"unpin": Pad("fire","sun"), "eclipse": Pad("hold","blue")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    m = np.maximum(abs(x),abs(y))
    u,v = x/np.maximum(.01,m), y/np.maximum(.01,m)
    clock = np.where(abs(u)>abs(v),np.where(u>0,2-v,6+v),np.where(v>0,u,4-u))
    rim = cube.posts | cube.corners | (cube.rails & (abs(x)<abs(z)))
    front, rear, links = [np.flatnonzero(a) for a in (rim & (z>0),rim & (z<0),~rim)]
    return dict(score=Score(), hero=Hero("voice",315,740), front=front, rear=rear,
                links=links, dial=clock[front], shadow=clock[rear], back=1-z[links],
                corner=np.sign((x*y)[links]), across=np.sign(x[links]), high=np.sign(y[links]),
                last=np.zeros((len(front),3),np.float32),
                outside=(z[front]> .91) | cube.diagonals[front], space=0., tooth=1.,
                target=1., twist=0., turn=0., spring=0., hand=1., note=9., kick=9.,
                slap=9., opening=99., start=0, version=0, bass=0.)


def between(q, step=4.):
    return abs(q-step*np.rint(q/step))


def put(rgb, i, tone, light):
    for k in range(3):
        rgb[i,k] += tone[k]*light


def render(f, rgb):
    w,c = f.state, f.colour
    if f.discontinuity:
        w["last"].fill(0)
        w.update(space=0., tooth=1., target=1., twist=0., turn=0., spring=0., note=9.,
                 kick=9., slap=9., opening=99., start=0, version=0, bass=0.,
                 hero=Hero("voice",315,740))
    h = w["hero"]
    s = w["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    if s.drop or f.pad["unpin"].pressed:
        v = w["version"]+1
        if s.drop and f.track and getattr(f.track,"phrases",None):
            v = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                         for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1))
        w.update(start=e.beats, opening=0., version=v, turn=0., twist=0.)
    else:
        w["opening"] += b
    n = e.beats-w["start"]
    scene = (s.scene+w["version"])%4
    half, echo = n//8%2, n//16%2
    version = w["version"]
    t = w["opening"]
    burst = max(0.,min(1.,(10-t)/2))
    go = max(s.drive, burst)
    w["note"] += b
    w["kick"] = 0. if e.kick or s.drop else w["kick"]+b
    w["slap"] = 0. if e.snap else w["slap"]+b
    if e.snap:
        w["hand"] *= -1
        w["spring"] = w["hand"]*.73
    w["spring"] *= np.exp(-b/.34)
    if h.note:
        w["note"] = 0.
        w["target"] = .25+1.52*h.pitch + (.28 if w["tooth"]<1 else -.28)
    w["tooth"] += (w["target"]-w["tooth"])*(1-np.exp(-b/.09))
    w["bass"] += (e.rumble-w["bass"])*(1-np.exp(-b/.18))
    bass = w["bass"]
    if e.beat and go>.35:
        w["twist"] += (1-2*half)*(.25 if scene%2 else .5)
    w["turn"] += (w["twist"]-w["turn"])*(1-np.exp(-b/.14))
    w["space"] += b*(.24+.38*go)
    slow = np.sin(w["space"])
    # Each new syllable is a fresh bite. The pin always returns to a diagonal at rest.
    pin = w["tooth"] + w["spring"] + .17*slow + f.knob["tilt"]
    if echo and version:
        pin = 4-pin
    energy = max(h.level,np.exp(-w["note"]/.41))
    # Hinges hold still for the first bar, then let go one at a time.
    period = 2. if version>=3 and t<32 else 4.
    anchor = (0. if version%2 else 2.) if t<8 else pin
    if t>=8 and scene==2:
        anchor = w["turn"]+.38*slow
    fan = .16+.38*s.storm+.17*slow+.22*e.crack
    if t<10:
        fan = .24+.59*min(1.,t/.9)+.15*np.sin(2.36*t)
        if t>8:
            fan *= (10-t)/2
    if f.pad["eclipse"].held:
        fan = .96
    gap = min(.92,max(.045,fan*f.knob["aperture"]))*period*.5
    q = w["dial"]
    d = between(q-anchor,period)
    saw = between(q-pin)
    # A serrated rim in the verses. The bass extends its teeth on the inner
    # strips, while each kick sends two solid shoulders from the bottom up.
    phase = (q-w["turn"])*(.5,1.,1.5,2.)[scene]
    cut = between(phase,1.)
    teeth = cut<.08+.13*bass
    if scene==3:
        teeth = teeth | (between(q+2*slow)<.38)
    intact = (d>gap) & (saw>.4+.14*e.crack)
    arc = intact & ((w["outside"] & (cut<.33)) | teeth | (burst>.35))
    edge = abs(d-gap)<.07+.10*bass
    k = w["kick"]
    bottom = between(q-4,8.)
    if half:
        bottom = 4-bottom
    bang = (abs(bottom-.24-4.4*k)<.52)*(max(0.,1-k)*go)
    inside = (d<gap-.22) & ((cut>.32) | ((burst>.05) & w["outside"]))
    light = (.40+.24*go+.14*burst)*(1-.26*energy)
    if not version and s.opened<16:
        light *= .7
    bright = arc*light + edge*(.32+.32*go) + bang*.73
    i = w["front"]
    gold = bright
    blue = inside*(.5+.25*go+.32*burst)
    rgb[i] = gold[:,None]*c["sun"] + blue[:,None]*c["blue"]
    # As a half peels away, its lost length shows up on the depth rails.
    # The clap throws the two ends of the bar down opposed channels.
    j, z = w["links"], w["back"]
    pair = w["corner"] if version!=2 else w["high"]
    live = pair==w["hand"]
    fold = (z<gap*(.36+.19*bass)) & ((w["across"]>0)==bool(half) if t>10 else True)
    snap = (abs(z-.14-2.5*w["slap"])<.35)*live*max(0.,1-w["slap"])
    knock = (abs(z-.2-2.2*k)<.34)*(~live)*max(0.,1-k)
    depth = (z>.32)&(z<.32+.36*bass)&(pair>0 if echo else pair<0)
    rgb[j] = (fold*(.55+.39*burst)+go*knock)[:,None]*c["sun"]
    put(rgb,j,c["blue"],depth*go*.74)
    put(rgb,j,c["pin"],snap*(.27+.55*go))
    # The blue opening casts a smaller, counter-rotating silhouette behind it.
    j = w["rear"]
    other = between(w["shadow"]+anchor+w["turn"],period)
    shade = (other<period*(.016+.022*bass+.065*burst))*(.04+.16*go+.40*burst)
    put(rgb,j,c["blue"],shade)
    if t<2.:
        put(rgb,j,c["sun"],(abs(other-.84*t)<.24)*(1-.5*t))
    tension = .17+.83*min(1.,max(0.,s.togo/8))
    rgb *= s.light*tension
    # A black notch either side of the pin keeps it legible over yellow.
    flight = min(1.,max(0.,(t-.12)*2.4))*min(1.,max(0.,(2.7-t)*1.5))
    if flight:
        put(rgb,w["links"],c["pin"],(abs(z-1.65*flight)<.29)*(w["corner"]==1)*flight)
    bolt = saw<(.12+.13*energy)*(1-.85*flight)
    hit = (.56+.33*energy)*s.hero_light
    rgb[i[saw<.51+.13*e.crack]] *= .055
    rgb[i[bolt]] = c["pin"]*hit
    collar = (saw>.44)&(saw<.49+.06*e.crack)
    rgb[i[collar]] = c["brass"]*(.55+.35*e.crack)*s.hero_light
    # The hinges have weight. Round off the fast changes in a corner when a
    # pin and a drum stroke cross, keeping black between the moving parts.
    previous = w["last"]
    now = np.minimum(rgb[i],.90)
    previous += (now-previous)*(1-np.exp(-b/.085) if not s.drop else 1.)
    rgb[i] = previous*(previous>.15)
    rgb *= .2+.8*min(1.,3*f.energy)
