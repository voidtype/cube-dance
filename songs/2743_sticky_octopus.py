"""A sticky octopus on the funfair glass. Eight violet arms, each with a
sour green sucker, stretch and slap against the frame. A squeal sticks one
fast. Bass pulls on the rubber, kicks shake its head, snares peel hands off.
The first drop tips the glass sideways and flings the toy by its arms.
The second rolls it upside down, swinging by two hands before it lets go."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Helter", "artist": "Culprate", "bpm": 172.0, "seconds": 256}
SWATCHES = {"jelly":"#8600ff", "bruise":"#4900c9", "lime":"#96ff00", "eye":"#ebffaf"}
KNOBS = {"stretch":Knob(1,.54,1.32), "tumble":Knob(1,.35,1.7)}
PADS = {"peel":Pad("fire","lime"), "cling":Pad("hold","jelly")}
FINGERS = (0, 5, 2, 7, 4, 1, 6, 3)


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Two suckers per face edge anchored at opposite corners. The other
    # ends are pulled over the lips of the glass onto the four side rails.
    side = cube.rails & (abs(x)>abs(z))
    edge = np.where(cube.posts,np.where(x<0,0,2),np.where(y>0,1,3))
    door = np.where(y>0,np.where(x<0,1,2),np.where(x<0,0,3))
    pos = np.where(cube.posts, .5+.5*y*np.sign(-x),.5+.5*x*np.sign(y))
    pos = np.where(cube.corners,door,edge+pos).astype(np.float32)
    front = ~side & (z>0)
    i = np.flatnonzero(front)
    arms = []
    for k in range(8):
        root = k//2
        way = 1 if k%2==0 else -1
        gap = np.where(side, .5-.5*z, ((pos-root)*way)%4)
        mask = (side & (door==root) if k%2 else front) & (gap<=1)
        j = np.flatnonzero(mask)
        arms.append((j,gap[j].astype(np.float32)))
    return dict(hero=Hero("lead",335,1130), score=Score(), arms=arms, face=i, pos=pos[i],
                corner=cube.corners[i], cross=cube.diagonals[i], back=np.flatnonzero((z<0)&~side),
                rear=pos[(z<0)&~side], axis=np.arange(8), beat=0., clock=0., index=0,
                pulse=9., pop=9., roll=0., force=0., body=.28, target=.28, start=0,
                length=np.zeros(8), anchor=np.zeros(8), grip=np.zeros(8),
                slap=np.full(8,9.), slide=0., pitch=.5, call=9., trip=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",335,1130),beat=0.,clock=0.,index=0,pulse=9.,pop=9.,
                 roll=0.,force=0.,body=.28,target=.28,start=0,slide=0.,call=9.,trip=0)
        v["length"][:],v["grip"][:],v["slap"][:] = 0.,0.,9.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, trip=s.drops, roll=0., slide=0., force=0.)
        v["grip"][:] = 1.
        v["slap"][:] = 0.
        v["anchor"][:] = .82
    count = e.beats-v["start"]
    block = count//8
    act = (s.scene+v["trip"])%4
    flip = v["trip"]>0 and v["trip"]%2==0
    wide = np.clip((11-s.since)/3,0,1)
    go = max(wide,s.drive)
    if not s.drops:
        go *= .26+.50*min(1.,s.opened/88)
    v["clock"] += b
    v["beat"] = 0. if e.beat else v["beat"]+b
    v["pulse"] = 0. if e.kick or s.drop else v["pulse"]+b
    v["pop"] = 0. if e.snap else v["pop"]+b
    v["call"] += b
    v["slap"] += b
    v["grip"] *= np.exp(-b/(1.18+.5*go))
    # A new squeak fixes a single suction cup in place. A held squeak
    # that changes pitch jumps to a new arm before the old one lets go.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["call"]>.25):
        v.update(call=0.,pitch=h.pitch,index=(v["index"]+1)%8)
        k = FINGERS[v["index"]]
        v["slap"][k] = 0.
        v["grip"][k] = 1.
        v["anchor"][k] = .35+.51*h.pitch
        v["force"] += .08+.13*h.pitch
    if e.snap or f.pad["peel"].pressed:
        mask = (v["axis"]+count//2)%3==0
        if f.pad["peel"].pressed:
            mask = v["axis"]>=0
        v["grip"][mask] = 0
        v["slap"][mask] = 9.
        v["slide"] = 1.
    v["slide"] *= np.exp(-b/.34)
    kick = np.exp(-v["pulse"]/.39)
    t = v["clock"]
    if e.kick:
        v["force"] += .24+.33*e.rumble
    way = (-1 if block%2 else 1)*(-1 if flip else 1)
    if not f.pad["cling"].held:
        jump = v["force"]*(1-np.exp(-b/.25))
        v["force"] -= jump
        v["roll"] += way*(jump+b*.06)*f.knob["tumble"]
    else:
        v["force"] = 0.
    # During the fall gravity acts along one edge, then another. When
    # hanging upside down the head swings in a shrinking arc.
    if s.since<8:
        a = s.since
        if flip:
            v["target"] = 1.5+1.34*np.sin(2.7*a)*np.exp(-a/5)
            v["grip"][[2,4]] = 1.
        else:
            v["target"] = .35+np.floor(a/2)+min(1.,(a%2)**2*1.45)
    elif go<.36:
        v["target"] = 1.5+.76*np.sin(.36*t)
    elif act==2:
        v["target"] = (block%4)+.5+.54*np.sin(v["roll"]*2.7)
    else:
        v["target"] = v["roll"]+.45*e.rumble*way
    delta = (v["target"]-v["body"]+2)%4-2
    v["body"] = (v["body"]+delta*(1-np.exp(-b/.14)))%4
    # Alternate the arms pulled taut by the low end. Their independent
    # motions lock to one stretch as the ratchet reaches the drop.
    k = v["axis"]
    phase = t*(.66+.13*k)+k*2.2
    rubber = .27+.12*np.sin(phase)+.14*go
    pull = (k+block)%2==0
    elastic = rubber + e.rumble*(.09+.25*pull)*go + .19*kick*(~pull)
    elastic *= 1-.67*v["slide"]*((k+count//2)%3==0)
    goal = np.where(v["grip"]>.31,v["anchor"],elastic)
    goal = goal*(1-e.lift)+e.lift*(.19+.06*np.cos(t*3))
    if not f.pad["cling"].held:
        v["length"] += (np.clip(goal*f.knob["stretch"],.12,.95)-v["length"])*(1-np.exp(-b/.115))
    for j,(idx,d) in enumerate(v["arms"]):
        tip = v["length"][j]
        hot = np.exp(-v["slap"][j]/.58)
        scale = 1 if j%2==0 else .32+.49*go
        if not s.drops and s.opened<56 and j not in (0,4) and hot<.13:
            continue
        if j%2 and go<.38 and hot<.2:
            continue
        # A clear neck behind the pad, beads of rubber along the arm.
        hand = abs(d-tip)<.065+.06*hot+.025*wide
        arm = (d<tip-.095)&(d>.04)&(np.cos(21*d-2.3*tip)>-.34)
        light = (.36+.36*go+.26*wide)*scale
        rgb[idx] += arm[:,None]*(c["jelly"]*light)
        rgb[idx] += hand[:,None]*(c["lime"]*(.54+.46*hot+.26*wide)*scale)
    # The sticky feet on the depth rails also tug the glass towards
        # the crowd. Peel the diagonal strands out of opposite corners.
        if j%2 and hot>.12:
            i = v["face"]
            r = abs(v["pos"]-j//2)
            spot = np.minimum(r,4-r)<.14
            rgb[i[spot]] += c["lime"]*hot*.88
    i = v["face"]
    u = v["pos"] + (count//2)%2
    peel = abs(u-2*np.rint(u*.5))
    line = (abs(peel-1.25*v["pop"])<.13)&(~v["corner"]|v["cross"])
    rgb[i[line]] += c["lime"]*max(0.,.85-v["pop"])*go
    # The snare strips a curling echo from the back of the glass.
    echo = v["rear"]*2 - 2.7*v["pop"]
    curl = (abs(echo-np.rint(echo))<.125)*max(0.,1-v["pop"])*go
    rgb[v["back"]] += curl[:,None]*c["bruise"]
    rgb *= s.light*(.19+.81*np.clip(s.togo/8,0,1))
    # Squash the head on impact, overshoot, then blink. Its two pale
    # eyes always face the crowd, even on the return trip.
    i = v["face"]
    q = v["pos"]-v["body"]
    r = abs(q-4*np.rint(q*.25))
    size = .24+.04*go+.17*kick+.07*h.level+.14*wide
    shape = r<size
    eye = abs(r-.13-.08*kick)<.049+.024*h.level
    tone = c["jelly"]*(.49+.18*go+.29*kick+.19*wide)+c["bruise"]*.28
    rgb[i[shape]] = tone*s.hero_light
    rgb[i[eye]] = c["eye"]*(.61+.45*h.level+.24*wide)*s.hero_light
    rgb *= min(1.,.15+3*f.energy)
