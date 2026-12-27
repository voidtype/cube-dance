"""Souls Apart. Two empty embraces in separate rooms, sea green and claret.
One hand reaches with each clear note. The drums put a spring in their heels,
a flick in their elbows and a sway in their hips. On the chorus the hands meet
and the pair turn as one. They break apart, then come back in an overhead lift,
trading places with their reflections in the far wall."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Souls Apart", "artist": "Etherwood", "bpm": 176.0, "seconds": 311}
SWATCHES = {"teal": "#00e8ba", "wine": "#ed1046", "silk": "#ffebd2", "aqua": "#7bfff3", "rose": "#ff929e"}
KNOBS = {"reach": Knob(1, .5, 1.5), "swing": Knob(1, .3, 1.7)}
PADS = {"embrace": Pad("hold", "silk"), "twirl": Pad("fire", "teal")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    depth = cube.rails & (abs(x) > abs(z))
    # A signed ruler from the centre of the lintel down either jamb to the doorstep.
    # The reflection only catches the outer rear strips. Skip the rest.
    i = np.flatnonzero(~depth & ((z>0) | ((z<-.96) & ~cube.corners)))
    a, b = x[i], y[i]
    u = np.where(abs(a) > abs(b), np.sign(a)*(2-b), np.where(b>0, a, np.sign(a)*4-a))
    j = np.flatnonzero(depth)
    return dict(hero=Hero("lead", 325, 810), score=Score(), i=i, u=u, front=z[i]>0,
                j=j, side=x[j]>0, top=y[j]>0, deep=(1-z[j])*.5,
                clock=0., start=0, note=8., pitch=.4, foot=1, hand=1, kick=9., flick=9.,
                lead=1, bass=0., turn=0., join=0., spin=9., act=0)


def bar(d, radius):
    return np.clip((radius-abs(d))*25+.5, 0, 1)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",325,810), kick=9., flick=9., note=8., spin=9.,
                 clock=0., start=0, turn=0., join=0., bass=0., act=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["clock"] += b
    v["spin"] = 0. if f.pad["twirl"].pressed else v["spin"]+b
    if s.drop:
        v.update(start=e.beats, act=s.drops, turn=0., join=1.)
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            v["act"] = sum(p.kind=="chorus" and (not k or phrases[k-1].kind!="chorus")
                           for k,p in enumerate(phrases) if p.time<=f.track.elapsed+.15*s.span) or s.drops
        if v["act"]>=2:
            v["turn"] = 4.
    n = e.beats-v["start"]
    second = v["act"] >= 2
    figure = (s.scene + 2*second)%4
    chorus = s.since < 12 or (s.drops and s.storm>.58 and s.calm<4)
    joined = bool(chorus or f.pad["embrace"].held)
    v["join"] += (joined-v["join"])*(1-np.exp(-b/.55))
    meet = v["join"]
    go = max(s.drive, float(s.since<10))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.28))
    low = min(1., v["bass"])
    if e.kick or s.drop:
        v["foot"] *= -1
        v["kick"] = 0.
    if e.snap:
        v["hand"] *= -1
        v["flick"] = 0.
    if h.note or s.drop:
        v.update(pitch=h.pitch, note=0., lead=-v["lead"])
    hit = max(h.level, np.exp(-v["note"]/.55))
    spring = np.exp(-v["kick"]/.46)
    flick = np.exp(-v["flick"]/.48)
    t = v["clock"]
    # Dance figures measured in edges. A rocking hold, travelling turn,
    # overhead lift, then a quick underarm turn with a pause on the catch.
    if joined:
        p = s.since if chorus else t
        goal = (1.02*np.sin(np.pi*p/4), p*.48, -2+1.9*np.cos(np.pi*p/4),
                4*np.floor(p/4)+4*min(1.,(p%4)*.56))[figure]
        if second and s.since<8:
            goal = 4 - 4*min(1.,s.since/3)**2 + .72*np.sin(np.pi*s.since/2)
        goal *= f.knob["swing"]
        gap = (goal-v["turn"]+4)%8-4
    else:
        gap = (-v["turn"]+4)%8-4
    v["turn"] += gap*(1-np.exp(-b/.26))
    turn = v["turn"] + 8*min(1.,v["spin"]/3)
    i, front = v["i"], v["front"]
    shift = np.float32(turn)
    if second:
        shift = np.where(front,shift,-shift)
    u = v["u"]-shift
    u -= 8*np.rint(u*.125)
    d = abs(u)
    lead = u*v["lead"]>0
    # Late in each phrase the partner leans back, sharing the weight.
    rock = np.sin(np.pi*t/4)*(.11+.22*go)*f.knob["swing"]
    sway = rock*np.sign(u) if n//8%2 else rock
    hand = (1-meet)*np.clip(.68-(.34*hit+.14*v["pitch"]+.14*e.lift)*f.knob["reach"],.12,.74)
    elbow = 1.06 + .36*sway + .26*np.sin(np.pi*t/6)*(1-meet) + .44*flick*(u*v["hand"]>0)
    waist = 2.14 + sway + (low-.4)*.48*np.sign(u)
    toe = 3.25 + .28*np.sin(np.pi*t/5)*np.sign(u)*(1-meet) + .52*spring*np.sign(u)*v["foot"] + .42*meet
    weight = np.where(front, np.float32(1.), np.float32(.095+.14*go+.06*meet))
    # Leave a sliver of black between sleeve and waist, even mid-turn.
    sleeve = np.clip((d-hand)*24,0,1)*np.clip((elbow-d)*24,0,1)
    waistline = bar(d-waist, .13+.17*low+.045*meet)
    shoe = bar(d-toe,.10+.085*go+.09*spring+.05*meet)
    dress = np.maximum(sleeve*(.5+.26*flick+.13*meet), waistline*(.32+.58*low))
    dress = np.maximum(dress, shoe*(.33+.42*go+.22*spring))
    dress *= weight*(.77+.23*go)
    sea = (u<0) ^ ((~front) & (n//16%2==1))
    ink = np.where(sea[:,None],c["teal"],c["wine"])
    # Four streaks across the floor and ceiling are the steps and thrown scarves.
    j, deep = v["j"], v["deep"]
    ray = np.where(v["top"],v["flick"],v["kick"])
    across = np.where(v["top"],v["hand"],v["foot"])
    where = np.where(v["side"]==(across>0),deep,1-deep)
    wave = bar(where-.98*np.minimum(ray,1.), .10+.06*low)
    tail = bar(where-(.18+.53*low),.056+.018*meet)
    strength = np.maximum(wave*np.clip((1.28-ray)*2,0,1), tail*.42)
    rgb[j] = np.where(v["side"][:,None],c["wine"],c["teal"])*(strength*(.17+.61*go))[:,None]
    build = .17+.83*np.clip(s.togo/8,0,1)
    rgb *= s.light*build
    # The sung hand lights its partner's wrist down to the last knuckle.
    wrist = bar(d-hand-.105,.11+.09*hit+.09*meet)
    beam = wrist*np.where(lead, .46+.56*hit, .22+.57*meet)*weight
    tint = c["silk"] if meet>.5 else np.where(sea[:,None],c["aqua"],c["rose"])
    rgb[i] = ink*(dress*s.light*build)[:,None] + tint*(beam*s.hero_light*np.sqrt(build))[:,None]
    rgb *= min(1.,.24+3*f.energy)
    for name in ("kick","flick","note"):
        v[name] += b
