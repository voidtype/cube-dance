"""Smooth Jazz. Two wrists on the front skin of a cocktail drum. One paints
a slow turquoise circle. A note flicks an ivory brush across it, the wires
springing apart as it stops. The kick dents the rim in raspberry felt.
A roll opens both fans at the drop. On the return the hands cross and rock
in opposed half circles, meeting and leaving scallops of wet paint.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Smooth Jazz (Extended)", "artist": "Jason Hersco", "bpm": 122.0, "seconds": 320}
SWATCHES = {"paint": "#00c6a1", "felt": "#d40b48", "wire": "#fff6d4", "pool": "#045e60"}
KNOBS = {"fan": Knob(1, .45, 1.55), "swing": Knob(1, .25, 1.9)}
PADS = {"rimshot": Pad("fire", "felt"), "cross hands": Pad("toggle", "wire")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    # Four lengths round the head, zero at twelve o'clock.
    face = (z>.73) & (cube.posts | cube.corners | (abs(x)<abs(z)))
    i = np.flatnonzero(face)
    a, b = x[i], y[i]
    edge = np.maximum(abs(a),abs(b))
    u = np.where(abs(a)>abs(b), np.where(a>0,2-b/edge,6+b/edge),
                 np.where(b>0,a/edge,4-a/edge))*.5
    bend = (z[i]-.91)*.85 + (edge-.91)*.48
    side = np.flatnonzero(cube.rails & (abs(x)>abs(z)))
    return dict(hero=Hero("lead", 370, 570), score=Score(), i=i, u=u, bend=bend,
                tines=np.clip((z[i]-.83)*6,0,1), grain=cube.rng.random(len(i)).astype(np.float32),
                side=side, depth=z[side]*.64+.5, corner=np.sign(x[side]*y[side]),
                ink=np.zeros(len(i),np.float32), pulse=9., snap=9., flick=9.,
                pitch=.5, call=0, wrist=0., stroke=0., bass=0., t=0., start=0,
                tap=2., crack=1., turn=1., cross=0., roll=0., reprise=False)


def wrap(x):
    return x-4*np.rint(x*.25)


def render(f, rgb):
    v, c = f.state, f.colour
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if f.discontinuity:
        v.update(pulse=9., snap=9., flick=9., start=0, stroke=0., cross=0., roll=0., reprise=False)
        v["ink"].fill(0)
    if s.drop:
        # Count entrances from the deck too, so cueing into the second
        # breakdown still gives the crossed solo when the music returns.
        number = s.drops
        if f.track and f.track.phrase:
            number = sum(p.kind == "chorus" and (not j or f.track.phrases[j-1].kind != "chorus")
                         for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.35*s.span) or number
        reprise = number%2 == 0
        v.update(start=e.beats, wrist=0., roll=1., turn=1., cross=float(reprise), reprise=reprise)
        v["ink"].fill(0)
    n = e.beats-v["start"]
    v["t"] += b
    v["roll"] *= np.exp(-b/6)
    t, roll = v["t"], v["roll"]
    go = max(s.drive, roll)
    swing = f.knob["swing"]
    crossed = (v["reprise"] and s.storm>.5) ^ f.pad["cross hands"].active
    if n//16%2 and go>.5:
        crossed = not crossed
    v["cross"] += (crossed-v["cross"])*(1-np.exp(-b/.5))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.21))
    bass = v["bass"]
    if e.kick or s.drop or f.pad["rimshot"].pressed:
        v["pulse"] = 0.
        v["tap"] = (2., 1.52, 2., 2.48)[n%4] if not (n//8%2) else (1.,3.)[n%2]
    if e.snap or f.pad["rimshot"].pressed:
        v["snap"] = 0.
        v["crack"] *= -1
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.23 and v["flick"]>.28):
        v.update(flick=0., pitch=h.pitch, call=v["call"]+1)
        v["stroke"] = (.32+.55*h.pitch)*(-1 if v["call"]%2 else 1)
    if e.beat and n%8 == 0:
        v["turn"] = (-1 if n//8%2 else 1)
    k, sn, age = v["pulse"], v["snap"], v["flick"]
    v["pulse"] += b
    v["snap"] += b
    v["flick"] += b
    strike = np.exp(-age/.52)
    accent = np.exp(-sn/.47)
    # The left hand circles, lingering at the bottom of its stroke.
    # The other comes back through the same wet paint in a swung arc.
    v["wrist"] += b*v["turn"]*(.13+.26*go+.22*bass+.53*roll)*swing
    w = v["wrist"]
    left = w+.19*np.sin(np.pi*w)
    right = left+2+.42*np.sin(1.57*t)+v["stroke"]*(1-1.72*strike)
    rocking = 1.24*np.cos(w*1.57)+.21*np.sin(.78*w)
    left += v["cross"]*wrap(rocking-left)
    right += v["cross"]*wrap(-rocking+.46*v["stroke"]*(1-strike)-right)
    i, u, bend = v["i"], v["u"], v["bend"]
    wet = v["ink"]
    wet *= np.exp(-b/(.27+.33*bass))
    base = np.zeros_like(u)
    ivory = np.zeros_like(u)
    for hand, centre, way, touch in ((0,left,v["turn"],.72+.26*go),
                                     (1,right,-v["turn"],.25+.33*go+.52*strike+.2*h.level)):
        # The rods furthest from the skin bend backwards. The gaps grow
        # wider toward the trailing edge as the wires spring apart.
        width = (.36+.23*go+.43*roll+.16*bass+.19*accent)*f.knob["fan"]
        q = wrap(centre-u)*way + bend*(.53+accent) + .21*width
        fanned = q/width
        line = (fanned-.22*fanned*fanned)*(6 if v["cross"]>.5 else 8) + .42*v["tines"] + .16*e.air
        tine = np.clip((.268-abs(line-np.rint(line)))*12,0,1)
        arc = np.clip((1-abs(fanned-.49)*2)*4,0,1)
        tip = np.clip((.13+.075*roll-abs(q))*35,0,1)
        trace = (arc*tine*(.54+.44*v["grain"])+tip)*touch
        np.maximum(wet, trace, out=wet)
        if hand or (v["cross"]>.5 and roll>.2):
            ivory += trace*(.55+.33*strike+.16*roll)
        else:
            base += trace
            ivory += tip*accent*.6
    # The bass pushes a dark green crescent out behind the moving brush.
    smear = wrap(left-u)*v["turn"]
    drag = (smear>.15) & (smear<.37+.68*bass)
    if v["reprise"] and roll>.2:
        drag = abs(wrap(u-2))<.25+.32*bass
    pool = wet*(.32+.3*go)+drag*.62
    trail = base*(.64+.34*roll)+drag*.28*bass
    # Felt head and the two ripples that bounce out from its edge.
    off = abs(wrap(u-v["tap"]+bend*.35))
    dent = np.clip((.12+.24*np.exp(-k/.32)-off)*29,0,1)*np.exp(-k/.65)
    ring = np.clip((.155-abs(off-1.35*k))*28,0,1)*max(0.,1-k)
    impact = np.maximum(dent,ring)*(.35+.65*go)
    # Snare draws the brush handle down opposite tension rods.
    d, group = v["depth"], v["corner"]*v["crack"]
    recoil = abs(d-(1-1.32*sn))
    back = (group>0)*(recoil<.21)*max(0.,1-sn)
    bow = (group<0)*(d>1-.48*bass)*(d<.97)
    stripe = abs(d-.5-.38*np.cos(3*w+group))<.09
    build = .22+.78*min(1.,max(0.,s.togo/8))
    side = v["side"]
    wire = ivory*(.66+.32*roll+.28*strike)*s.hero_light
    pressure = s.light*(.78+.22*go)
    for channel in range(3):
        rod = c["paint"][channel]*(back*.83+stripe*(.33+.38*roll))+c["felt"][channel]*bow*.64
        rgb[side,channel] += rod*go*s.light
        ink = c["pool"][channel]*pool+c["paint"][channel]*trail
        colour = ink*(1-impact)+c["felt"][channel]*impact
        rgb[i,channel] += colour*pressure+c["wire"][channel]*wire
    rgb *= build*min(1.,.23+3*f.energy)*(1+.18*roll)
