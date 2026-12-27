"""My Love in string art. Each tick takes a lilac pin to its double. See
both ends and the thread winding between them on the inner rail. One ruby
notch forms at the only pin that maps to itself. The voice plucks a pair
of pins, the kick pulls the two lobes apart. At the drop the multiplication
changes and the heart splits into two, then three, then four turning cusps."""
from math import exp, sin, pi
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"My Love - Single Version","artist":"Justin Timberlake, T.I.","bpm":120.0,"seconds":281}
SWATCHES = {"pin":"#b681ff","silk":"#7820e9","heart":"#fa003c","pearl":"#ffe6fa"}
KNOBS = {"tension":Knob(1,.48,1.55), "turn":Knob(1,0,2)}
PADS = {"pluck":Pad("fire","pearl"), "split":Pad("hold","heart")}
PINS = 40


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    # Radially project the circle onto each of the square frames. Zero
    # is the dimple at the top, half a turn is the point at the bottom.
    u = (np.arctan2(x,y)*(PINS/(2*np.pi)))%PINS
    side = np.concatenate([cube.paths[k] for k in range(8,12)])
    mask = np.ones(cube.n,bool)
    mask[side] = False
    i = np.flatnonzero(mask & (z>0))
    j = np.flatnonzero(mask & (z<0))
    outside = np.maximum(abs(x[i]),abs(y[i]))>1.16
    outer = outside & (z[i]>1.15)
    return dict(score=Score(),hero=Hero("voice",305,875), front=i, rear=j, rim=u[i],
                back=u[j], outer=outer, inside=~outside, tie=cube.diagonals[i],
                side=side, depth=z[side], high=y[side]>0, hand=x[side]>0,
                scatter=cube.rng.uniform(-3.,3.,PINS).astype(np.float32),
                pluck=9., kick=9., clap=9., air=0., tick=9., count=0, cursor=0, voice=0,
                turn=0., bass=0., start=0, chorus=0, thread=[], time=0.)


def wrap(x, period=PINS):
    return x-np.rint(x/period)*period


def ink(rgb, i, tone, strength):
    j = np.flatnonzero(strength>.009)
    if j.size:
        rgb[i[j]] += tone*strength[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(pluck=9., kick=9., clap=9., tick=9., count=0, cursor=0, thread=[],
                 turn=0., bass=0., start=0, chorus=0, hero=Hero("voice",305,875))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, turn=0., thread=[], cursor=0, chorus=s.drops)
        if f.track and f.track.phrase:
            v["chorus"] = sum(p.kind=="chorus" and (k==0 or f.track.phrases[k-1].kind!="chorus")
                              for k,p in enumerate(f.track.phrases) if p.time<=f.track.phrase.time)
    n = e.beats-v["start"]
    block = n//8
    bloom = min(1., max(0.,(10-s.since)/2))
    go = max(s.drive,bloom)
    # The fixed points of j -> m*j are separated by one turn / (m-1).
    chorus = s.drops and (s.since<18 or (f.track and f.track.phrase and
                                        f.track.phrase.kind=="chorus") or s.storm>.67)
    lobes = 2+(v["chorus"]-1+block//2)%3 if chorus else 1
    if f.pad["split"].held:
        lobes = 4
    pitch = PINS/lobes
    direction = -1 if block%2 else 1
    v["time"] += dt
    v["tick"] += dt
    v["pluck"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["bass"] += (e.rumble-v["bass"])*(1-exp(-dt/.18))
    low = v["bass"]
    if lobes>1:
        v["turn"] += dt*direction*(1.03+.85*low+.55*e.thump)*f.knob["turn"]
    else:
        v["turn"] *= exp(-dt/1.8)
    turn = v["turn"]
    if lobes == 1:
        # Tilt the heart towards the singer, left then right.
        turn += (1.2+3.8*go)*sin(pi*v["time"]/8)*f.knob["turn"]
    settle = min(1.,(v["count"]+e.beats)/80) if not s.drops else 1.
    # Beatbox transients feed the thread independently of the singing.
    tick = e.snap or (e.air>v["air"]+.045 and e.air>.13)
    v["air"] = e.air
    if (tick and v["tick"]>.17) or s.drop:
        v["tick"] = 0.
        v["count"] += 1
        v["cursor"] = (v["cursor"] + direction*(1 if block%4<2 else 3))%PINS
        a = v["cursor"]
        b = ((lobes+1)*a)%PINS + (1-settle)*v["scatter"][a]
        v["thread"].append([0.,a,wrap(b-a)])
    if h.note or f.pad["pluck"].pressed or s.drop:
        v["pluck"] = 0.
        v["voice"] = (round(h.pitch*14)+2)*(1 if v["voice"]<=0 else -1)

    i = v["front"]
    u = v["rim"]-turn
    peg = abs(wrap(u,1))
    # Pair of pin rows. The inner one goes taut as the table resolves.
    pins = (peg<.155)*v["outer"] | ((peg<.085)&v["inside"]&(go>.32))
    ink(rgb,i,c["pin"],pins*(.51+.23*e.air+.19*bloom))
    # Lay each new thread from one endpoint to the next, then keep the
    # last few knots on the pegs. Alternate long and short arcs.
    for q in v["thread"][-5:]:
        age,a,run = q
        q[0] += dt
        if age>2.6:
            continue
        along = run*min(1.,age*4)
        ends = np.minimum(abs(wrap(u-a)),abs(wrap(u-a-along)))
        ink(rgb,i,c["pin"],(ends<.53)*(.85-.3*age))
        if age<.75:
            arc = abs(wrap(u-a-.5*along))<abs(along)*.5
            ink(rgb,i,c["silk"],arc*v["inside"]*(1-age/.75)*(.5+.5*go))
    v["thread"] = [q for q in v["thread"][-5:] if q[0]<2.6]

    # The projected distance between each pin and its partner gives a
    # heart-shaped envelope. Leave a black cleft down each ruby centre.
    d = abs(wrap(u,pitch))
    tight = f.knob["tension"]
    notch = .30+.46*low+.62*v["inside"]+.27*v["tie"]
    span = (1.36+2.8*low+1.95*settle+.36*bloom)*tight/lobes**.73
    lobe = (d>notch)&(d<notch+span-.65*v["outer"])
    ink(rgb,i,c["heart"],lobe*(.47+.44*go+.17*bloom))
    ink(rgb,i,c["pin"],(abs(d-notch)<.17)*(.46+.42*h.level))
    # Kick pulls a wave down each side of the heart to its point.
    age = v["kick"]
    travel = min(1.,age*1.18)
    if block%4==3:
        travel = 1-travel
    wave = abs(d-.5*pitch*travel)
    ink(rgb,i,c["heart"],(wave<(2.2+.8*low)/lobes**.5)*max(0.,1-age)*go)
    if bloom:
        ink(rgb,i,c["pearl"],(wave<.55)*bloom*max(0.,1-age))
        ink(rgb,i,c["heart"],v["tie"]*bloom*(.47+.38*low))
    # Clap pulls knots out into depth. Rear pins respond in double time
    # only where the two ends meet, so the audience sees through the loom.
    j = v["side"]
    z = v["depth"]
    pair = (v["hand"] ^ v["high"])==bool(block%2)
    pull = 1-2*min(1.,v["clap"]*1.35)
    if n//16%2:
        pull *= -1
    stroke = (abs(z-pull)<.31)*max(0.,1-v["clap"])
    ink(rgb,j,c["pin"],stroke*(.3+.69*go))
    twist = abs(wrap(z*1.8+.32*v["high"]-low,1))
    ink(rgb,j,c["silk"],(twist<.16)*(pair | (bloom>.1))*go*(.4+.58*low))
    j = v["rear"]
    r = abs(wrap(v["back"]+2*turn,pitch))
    ink(rgb,j,c["heart"],(r<(.67+.85*bloom))*go*(.26+.35*bloom))
    rgb *= s.light*(.12+.88*max(0.,min(1.,s.togo/8)))*(1-.27*h.shine)

    # The voice plucks a new pair. A held syllable bends both pegs and
    # keeps the second one lit, with a pearl core distinct from the pins.
    a = v["voice"] + .65*sin(11*v["pluck"])*h.level
    b = a*(lobes+1)
    power = max(.72*h.level,exp(-v["pluck"]/.58))
    dist = np.minimum(abs(wrap(u-a)),abs(wrap(u-b)))
    lit = (dist<.89+.52*h.level)
    rgb[i[lit]] *= 1-.86*power
    ink(rgb,i,c["pearl"],lit*power*s.hero_light)
    rgb *= min(1.,.24+f.energy*3)
