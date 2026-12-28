"""Open Legs. Two jointed brass arms measure the front arch in strides.
Each low synth note turns the knurled screw, each kick puts a steel point
down and the clap folds the other knee. Blue graphite marks stay on the floor.
In the break both points hang beside the screw. At the drop they fling out
flat along both walls and clack back together. Next time they walk upside down,
then in long and short steps, then with a second pair at the far edge."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Open Legs", "artist": "Mobbing", "bpm": 128.0, "seconds": 473}
SWATCHES = {"brass": "#ff9b12", "bronze": "#e54802", "point": "#ffefad",
            "graphite": "#3755ed", "nickel": "#83caff"}
KNOBS = {"stride": Knob(1., .3, 1.4), "screw": Knob(1., .4, 1.7)}
PADS = {"splits": Pad("fire", "brass"), "invert": Pad("toggle", "graphite")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Unfold each face into two rulers. One unit is half an edge.
    a, b = x / np.maximum(abs(x), abs(y)), y / np.maximum(abs(x), abs(y))
    u = np.where(abs(a) >= abs(b), 2-b, np.where(b>0, abs(a), 4-abs(a)))
    face = np.flatnonzero(abs(z) > .78)
    side = np.flatnonzero(cube.rails & (abs(z) <= .78))
    return dict(score=Score(), hero=Hero("lead", 285, 625), face=face,
                u=u[face], sign=np.sign(x[face]), front=z[face]>0,
                outer=abs(z[face])>.9, drop=0,
                side=side, high=y[side]>0, right=x[side]>0, d=1-z[side],
                step=0, snap=8., kick=8., t=0., swing=0., split=20.,
                start=0, tap=0, note=9., screw=0., marks=np.zeros(4))


def paint(rgb, i, w, tone):
    j = np.flatnonzero(w > .012)
    rgb[i[j]] += w[j, None] * tone


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead", 285, 625), kick=8., snap=8., note=9.,
                 start=0, step=0, drop=0, t=0., swing=0., split=20., screw=0.)
        v["marks"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    v["t"] += dt
    if s.drop:
        v.update(start=e.beats, step=0, drop=s.drops)
        if f.track and f.track.phrase:
            v["drop"] = max(1, sum(p.kind == "chorus" and (not j or f.track.phrases[j-1].kind != "chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1))
    if s.drop or f.pad["splits"].pressed:
        v["split"] = 0.
    else:
        v["split"] += dt
    n = e.beats-v["start"]
    act = (s.scene+v["drop"]) % 4
    flip = bool(v["drop"] and v["drop"] % 2 == 0) ^ f.pad["invert"].active
    go = max(s.drive, .62*e.drive)
    wide = max(0., min(1., (10-v["split"])/2))
    go = max(go, wide)
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["kick"] += dt
    v["marks"] *= np.exp(-dt/2.7)
    if e.kick or s.drop:
        v["kick"] = 0.
        v["step"] += 1
        v["marks"][v["step"] % 4] = 1.
    v["note"] += dt
    if h.note or (h.on and abs(h.pitch-v["screw"])>.19 and v["note"]>.23):
        v.update(note=0., screw=h.pitch, tap=v["tap"]+1)
    hit = max(np.exp(-v["note"]/.39), h.level*.77)
    k, clap = v["kick"], v["snap"]
    v["swing"] += dt*(.35+.75*go+1.1*e.rumble)*f.knob["stride"]
    # One leg holds its full extension while the other swings up past it.
    i, front, sign = v["face"], v["front"], v["sign"]
    u = 4-v["u"] if flip else v["u"]
    if act == 2:
        u = np.where(front, u, 4-u)
    plant = (sign>0) == bool(v["step"]%2)
    if n//8%2:
        plant = plant ^ ~front
    arc = np.sin(np.pi*min(1., k*(1.4 if act==3 else 1.05)))
    width = min(1., (.53+.42*((n%16)/15)+.28*e.rumble)*f.knob["stride"])
    reach = 1.01+.29*np.sin(.61*v["t"]+sign)+go*(1.24+.61*width)
    reach -= go*(~plant)*((1.65 if act!=1 else 1.24)*arc+.56*e.crack)
    reach += go*plant*(.51*e.thump+.24*e.rumble)
    if act==3 and not wide:
        reach = np.where(plant, reach, 1.15+.76*np.sin(v["swing"]*1.6))
    elif act==2 and not wide:
        reach -= .68*(n%4==3)*go
    reach *= 1-.45*max(0., 1-s.togo/8)
    if wide:
        # Three beats spread, a fast close on the fourth, repeat with knees crossed.
        phase = v["split"]%4
        shut = max(0., 1-abs(phase-3.65)/.35)
        reach = reach*(1-wide)+wide*(3.64-2.77*shut-1.06*arc*(~plant))
    gap = reach-u
    weight = np.where(front, 1., (.42*wide+.23*(act==3))*v["outer"]*(plant | (u<.9)))
    # Slotted brass, a black knuckle and one polished steel point at the end.
    metal = (gap>.29) & (u>.35) & (abs(gap-.84)>.105)
    metal &= front | (v["outer"] & ((act==3) | (wide>.1) | plant))
    if not wide:
        metal &= (v["outer"] | (gap<.72)) & ((abs(u-1.)>.13) | plant)
    shine = .54+.24*e.rumble+.22*plant*e.thump
    paint(rgb,i,metal*weight*shine*(.37+.63*go),c["brass"])
    paint(rgb,i,(abs(gap-.84)<.067)*weight*(.44+.51*e.crack),c["bronze"])
    paint(rgb,i,(abs(gap-.105)<.143)*weight*(.55+.55*e.thump),c["point"])
    # Each clap drives a bright collar from the hinge down both shafts.
    if clap < .83:
        paint(rgb,i,(abs(u-.43-3.4*clap)<.21)*(gap>0)*weight*(1-clap),c["nickel"])
    # Kick dents the floor and leaves four successive graphite cuts.
    foot = 4-u
    cuts = np.clip((foot-.07)*4,0,3.99).astype(int)
    trace = (foot<1.06) & (abs(foot-.19-.25*cuts)<.083)
    paint(rgb,i,trace*v["outer"]*v["marks"][cuts]*weight*go,c["graphite"])
    paint(rgb,i,(abs(foot-.9+1.55*k)<.27)*weight*go*(.12+.88*plant),c["nickel"])
    # Bass swings the unused arm into depth. At the split it draws both walls.
    j, d = v["side"], v["d"]
    floor = v["high"]==flip
    pivot = v["right"]==bool(v["step"]%2)
    sweep = .83+.52*np.sin(v["swing"])+.37*e.rumble
    dist = np.where(pivot, d, 2-d)
    arc = (abs(dist-sweep)<.165+.24*e.rumble)*floor
    paint(rgb,j,arc*go*(.48+.48*e.rumble),c["graphite"])
    paint(rgb,j,(abs(dist-sweep)<.065)*floor*go,c["nickel"])
    paint(rgb,j,(~floor)*(abs(d-1.7*clap)<.34)*go,c["bronze"])
    if wide:
        paint(rgb,j,(abs(d-1)>.56)*(pivot ^ floor)*wide*.82,c["brass"])
    rgb *= s.light*(.26+.74*min(1.,max(0.,s.togo/8)))*(1-.18*hit)

    # The riff twists the screw in discrete steps and leaves a dark slot in its head.
    x = sign*u
    center = (-1 if v["tap"]%2 else 1)*(.13+.49*v["screw"])
    r = abs(x-center)/f.knob["screw"]
    paint(rgb,i,(r<.37)*front*s.hero_light*(.64+.36*hit),c["graphite"])
    teeth = (abs(r-.29)<.061) | ((r<.225) & ((x-center>.01)==v["outer"]))
    paint(rgb,i,teeth*front*s.hero_light*(.52+.83*hit),c["point"])
    rgb *= min(1.,.25+3*f.energy)
