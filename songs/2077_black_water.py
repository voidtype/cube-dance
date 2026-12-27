"""Waters of Nazareth. A silver figure bends backwards, head and ribs rolling
from a front post onto the river bed. The organ lights a rib at a time.
Two black waterlines meet over the head and hold it down for eight beats.
On the drop the figure tears free on BOTH sides, trailing silver runnels.
The river has turned to blood. Now its reflection rises to take its place."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Waters of Nazareth - Erol Alkan Remix", "artist": "Justice/Erol Alkan", "bpm": 124.0, "seconds": 372}
SWATCHES = {"bone": "#fff4ee", "silver": "#84b5dd", "deep": "#23578d",
            "blood": "#e0040b", "scarlet": "#ff3021"}
KNOBS = {"tide": Knob(0, -.32, .32), "ribs": Knob(1, .45, 1.6)}
PADS = {"rise": Pad("fire", "bone"), "drown": Pad("hold", "deep")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    axis = np.argmin(np.abs(cube.xyz), axis=1)
    # Unroll the U of the front, from the middle of the river up each bank.
    bank = cube.posts | (cube.corners & (y < 0))
    u = np.where(bank, 2 + y, np.where(y < 0, np.abs(x), 4 - np.abs(x)))
    face = (z > .74) & (axis != 2) | (cube.corners & (z > 0))
    rails = cube.rails
    along = np.where(axis == 0, x, z)
    lane = np.zeros(cube.n, np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.random()
    return dict(hero=Hero("lead", 355, 1485), score=Score(), x=x, y=y, z=z,
                u=u, face=face, lane=lane, rails=rails, along=along,
                post=cube.posts, corners=cube.corners, diag=cube.diagonals,
                outer=(np.abs(x)>.91) & (np.abs(z)>.91),
                clock=0., kick=9., slap=9., take=99., low=0., pitch=.5,
                red=False, step=0, start=0, head=2.75, strike=9.)


def paint(rgb, colour, amount):
    i = np.flatnonzero(amount > .01)
    power = amount[i].astype(np.float32)
    for j in range(3):
        rgb[i, j] += colour[j]*power


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead", 355, 1485), clock=0., kick=9., slap=9., take=99.,
                 strike=9., low=0., step=0, start=0, head=2.75)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt / s.span
    v["clock"] += b
    v["take"] += b
    if s.drop or f.pad["rise"].pressed:
        v.update(take=0., start=e.beats, head=.42)
    t, a = v["clock"], v["take"]
    n = e.beats - v["start"]
    swap, invert, scene = n//8 % 2, n//16 % 2, s.scene % 4
    v["kick"] = 0. if e.kick or s.drop else v["kick"] + b
    v["slap"] = 0. if e.snap else v["slap"] + b
    v["strike"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"]) > .19 and v["strike"] > .24):
        v.update(step=v["step"]+1, pitch=h.pitch, strike=0.)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    bass = v["low"]
    lift = min(1., max(0., (12-a)/3))
    go = max(s.drive, lift)
    under = max(float(f.pad["drown"].held), min(1., max(0., (32-s.togo)/23))) if a > 8 else 0.
    if f.discontinuity or not v["clock"] or (f.track and not v["red"]):
        v["red"] = bool(f.track and any(q.kind=="chorus" and q.time <= (f.track.elapsed or 0)
                                         for q in f.track.phrases))
    wet = v["red"] or s.drops > 0 or a < 12
    water, glint = (c["blood"], c["scarlet"]) if wet else (c["deep"], c["silver"])
    x, y, z, u, lane = v["x"], v["y"], v["z"], v["u"], v["lane"]
    near = np.where(z > .72, 1., .24).astype(np.float32)
    k, slap = v["kick"], v["slap"]
    beat = f.audio.beat if getattr(f.audio,"beat_confidence",0.) > .4 else k%1
    # A low swell in the posts. A knife of black between the crest and its reflection.
    roll = .13*np.sin(3*x + 2*z - t*(.48+.19*scene))
    line = -.56 + .39*bass + roll + .22*e.thump + f.knob["tide"] + .63*under
    if wet and scene in (1, 3):
        line += .28*x*np.sin(t*.82)
    depth = line - y
    foam = np.abs(depth + .05) < .055
    body = (depth > .09) & (depth < .28+.17*bass)
    paint(rgb, water, body*v["post"]*near*(.55+.51*go+.28*lift))
    paint(rgb, glint, foam*v["post"]*near*(.68+.29*bass))
    # Each kick throws a pair of standing waves across the floor and out the sides.
    w = v["along"]
    low = (y < 0) & v["rails"] & ((z>-.72) | (lift>.5))
    dist = np.abs(w) if not invert else .8-np.abs(w)
    wave = np.abs(dist - .92*min(1., k*1.35))
    ripple = np.cos((9+3*swap)*w - (2.2+1.6*go)*t + lane*2)
    paint(rgb, water, low*(ripple > .70-.36*bass)*(.53+.46*go+.32*lift))
    paint(rgb, glint, low*(wave < .15+.08*lift)*max(0.,1-k)*(.36+.65*go))
    pool = v["corners"] & (y<0) & (z>0)
    paint(rgb, water, pool*(v["diag"] | ((lane<.46) & (x*(1-2*swap)>0)))*(.39+.52*go+.3*e.thump))
    # The crack sends a spray up and back down under gravity. Hats break over the lintel.
    if slap < 1.3:
        jet = -.58 + 3.3*slap*(1.34-slap)*(.52+.55*lane)
        spray = v["post"] & (np.abs(y-jet)<.112+.06*go)
        paint(rgb, glint, spray*near*(.29+.65*go)*min(1.,(1.3-slap)*4))
    top = v["rails"] & (y>0) & ((z>.7) | ((x*(1-2*swap)>0) & (z>-.65)))
    scud = np.abs(w - (1-2*swap)*(1.8*slap-.75)) < .23
    hat = max(0., 1-abs(beat-.5)*4)*min(1.,4*e.air)
    paint(rgb, glint, top*scud*(.36+.56*go)*near)
    paint(rgb, c["silver"], top*(np.cos(20*w+3*invert)>.25)*hat*.8)
    if a < 12 or (wet and scene == 2):
        # Rivulets detach from the shoulders, with a slower one on each inner chord.
        trail = (y*1.72 + t*(1.1+.5*lane) + 4*lane) % 1
        paint(rgb, c["silver"], (trail<.19)*v["post"]*near*(.44+.42*lift))
        paint(rgb, water, top*(np.abs(w)<.25+.4*bass)*(.6+.38*lift))
    rgb *= .81*s.light*(1-.76*under)*(1-.18*h.shine)

    # The body bends round the foot of the truss. When submerged only a
    # reflection breathes there. The first pull clears the water in a beat.
    bend = (.5+.5*np.cos(t*np.pi/8)) if scene in (1,3) else .36*(1-e.thump)
    target = (2.89-1.28*bend-.18*(1-go))*(1-under)+(.44+.08*np.sin(t))*under
    if a < 1.3:
        v["head"] = .42+2.57*(1-(1-a/1.3)**3)
    else:
        v["head"] += (target-v["head"])*(1-np.exp(-b/.54))
    main = x*(1-2*swap)>0
    twin = max(lift, (.37*invert)*go)
    strength = np.where(main, 1., twin).astype(np.float32)
    back = 2.98-v["head"]*.58 if wet and invert else v["head"]-.35*bend
    d = np.where(main, v["head"], (1-lift)*back+lift*v["head"]) - u
    head = (np.abs(d)<.145+.04*h.level) | (v["corners"] & (y>0) & (u+d>2.73))
    torso = (d>.26) & (d<1.74+.32*go)
    pulse = np.exp(-v["strike"]/.36)
    ribs = (np.abs(d-.42-.33*np.rint((d-.42)/.33)) < .067*f.knob["ribs"])
    chosen = np.abs(d-.42-.33*((v["step"]+int(3*v["pitch"]))%5))<.148
    skeleton = (ribs | v["outer"]) & torso
    shine = strength*v["face"]*s.hero_light*(1-.72*under)
    paint(rgb, c["silver"], skeleton*shine*(.44+.21*go+.26*lift))
    paint(rgb, c["bone"], (head | (chosen & torso))*shine*(.58+.55*pulse+.25*h.level))
    if lift:
        paint(rgb, c["scarlet"], v["corners"]*(z>0)*(y>0)*v["diag"]*lift)
    rgb *= min(1.,.22+3*f.energy)
