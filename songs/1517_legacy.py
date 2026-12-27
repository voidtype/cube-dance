"""Legacy. One gold name at the lintel, branching into copper generations at each elbow.
Each lead attack engraves a pale tablet on a front branch. Low hits send the family
outwards, the break cracks open the joints, and bass joins the names into solid lines.
At the drop every tip pours back into that first name. The next tree grows up from
underneath. In the last reunion the two families meet halfway up the posts."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Legacy", "artist": "Metrik, Friction", "bpm": 174.0, "seconds": 270}
SWATCHES = {"copper": "#df4109", "gold": "#ffac0a", "vellum": "#fff4cb", "seal": "#ff7b27"}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    cross = np.abs(x) < np.minimum(np.abs(y), np.abs(z))
    trees = []
    for up in (y, -y):
        # Distance along a pedigree. The horizontal branches fold in at their far ends.
        a = np.where(cross & ((up<0)|(z<0)), 2-abs(x), abs(x))
        d = (a + 1-up + 1-z)*.5
        trees.append(d.astype(np.float32))
    return dict(hero=Hero("lead",285,1110), score=Score(), trees=trees, x=x, y=y,
                front=z>.79, side=np.sign(x), depth=np.where(z>.78,1,.54).astype(np.float32),
                fork=(np.abs(x)>.76)&(np.abs(z)>.74), diag=cube.diagonals,
                outward=(z>-.32), outside=(np.maximum(np.abs(x),abs(z))>.92),
                kick=9., snap=9., root=0, swap=1, age=9., pitch=.5, time=0., low=0.)


def render(f, rgb):
    v,c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",285,1110), kick=9., snap=9., root=0, swap=1,
                 age=9., pitch=.5, time=0., low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    if s.drop:
        v["root"] = e.beats
        v["swap"] = 1
    n = e.beats-v["root"]
    v["time"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["low"] += (min(1.,max(e.rumble,f.audio.bass))-v["low"])*(1-np.exp(-b/.14))
    v["age"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["age"]>.27):
        v.update(age=0., pitch=h.pitch, swap=-v["swap"])
    wave = max(0.,min(1.,(11-s.since)/3))
    drive = max(wave,s.drive)
    low = v["low"]
    turn = (n//8)%2
    mirror = n//16%2
    act = (s.scene + s.drops)%3
    # The inverted chart becomes a second root on the last return.
    inverted = int(s.drops==2 or (s.drops>=3 and mirror))
    d = v["trees"][inverted]
    twin = s.drops>=3 and (wave or act!=1)
    if twin:
        d = np.minimum(d,v["trees"][1-inverted])
    near = v["front"]
    side = v["side"]
    lead = side == v["swap"]
    depth = v["depth"]
    # At rest only a pair of unfinished genealogies. The broken line advances
    # one generation at a time, leaving one short limb at each fork.
    reach = min(2.95,.25+v["time"]*.135)
    length = .88+.58*drive+.65*low+.45*mirror+.2*np.sin(v["time"]*.49)
    stop = np.minimum(reach,length+.36*(side==(1 if turn else -1)))
    branch = near | ((side==1-2*turn) & v["outward"] & (drive>.42))
    living = (d<stop) & branch & ((side==1-2*turn) | (d<1.22) | (mirror & (d<1.55)))
    count = (2., 2.5, 1.5)[act]
    names = d*count + .11*side*(1-2*turn)
    knot = abs(names-np.rint(names))
    ink = (knot<.06+.04*low) | (v["outside"] & (knot<.167+.065*low))
    trunk = living & ink
    # Intervals close under sustained bass, from opposite ends of the tree.
    join = abs(d-(.54+low*.87 if not mirror else 1.67-low*.76))
    bond = living & (join<(.077+.14*low)) & (side==1-2*turn)
    bronze = (trunk*(.31+.26*drive) + bond*(.28+.47*low))*depth
    gold = (trunk & (knot<.085))*(.52+.24*low)*depth
    # The kick pushes a fork from the first name. The snare strikes through
    # the corner lacing and throws the nearest pair of elbows out sideways.
    k = v["kick"]
    if k<1.45:
        path = d if act!=2 else np.where(near,d,2.65-d)
        head = .2+1.83*k-path
        rush = (head>0)*(head<.37)*np.clip(1.1-1.6*head,0,1)
        back = near | (side==2*turn-1)
        gold += back*rush*(.18+.79*drive)*depth
        bronze += back*(head>.26)*(head<.48)*drive*.66
    a = v["snap"]
    if a<1.1:
        node = np.abs(d-(.49+mirror))
        if act==1:
            node = np.minimum(node, np.abs(d-1.49))
        split = (abs(node-.75*a)<.18) & (near|((side==1-2*turn)&v["outward"]))
        gold += split*max(0.,1-a)*(.25+.72*drive)
        bronze += v["diag"]*(lead&near)*drive*e.crack
    # All descendants return together. A second, tighter ring follows the first.
    crown = (d<.125)&near
    if wave:
        p = s.since%4
        home = (2.08 if not twin else 1.6)*max(0.,1-p/3)
        delta = d-home
        gold *= 1-.68*wave
        bronze *= 1-.74*wave
        gold += ((delta>-.147)&(delta<.213))*wave*(.66+.28*depth)
        bronze += ((delta>.27)&(delta<.60)&branch)*wave*.86
        gold += wave*(knot<.09)*branch*.58
    rgb[:] += bronze[:,None]*c["copper"]
    rgb += gold[:,None]*c["gold"]
    light = .2+.8*min(1.,max(0.,s.togo/9))
    rgb *= s.light*light*(1-.23*h.shine)
    # Engraved names. An attack immediately moves the tablet across the fork,
    # with two short end strokes set off by a black channel.
    voice = max(h.level, np.exp(-v["age"]/.49))
    mark = .69+.62*(1-v["pitch"])
    r = abs(d-mark)
    tablet = near & v["fork"] & (lead | (mirror & (drive>.55)))
    edge = tablet & (r<.227)
    rgb[edge] *= .08
    tile = (r<.109) | ((r>.154)&(r<.198))
    shine = (.41+.73*voice)*tile*edge*np.where(lead,1.,.51)
    white = wave*max(0.,min(1.,(s.since%4-2.2)*1.7))
    rgb += c["seal"]*(crown*(.74+.25*e.thump)*s.hero_light)[:,None]
    rgb += c["vellum"]*((shine+white*(d<.27)*near)*s.hero_light)[:,None]
    rgb *= min(1.,.13+3*f.energy)*(.32+.68*light)
