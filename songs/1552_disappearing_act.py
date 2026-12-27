"""Where did she go? A pink magician's cabinet has two gold slippers at one
end and an ivory glove at the other. Each call moves the glove. A bass growl
pulls the halves apart and the snare saws through the widening black gap.
Six cabinets spring open at the drop, slippers kicking out of the wrong ends.
The glove waves alone in the interval. Next time the halves tumble end over
end and the empty lids follow the feet around the sides of the stage."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Where My Ladies At - Original Mix", "artist": "René LaVice", "bpm": 174.0, "seconds": 222}
SWATCHES = {"satin": "#ff0076", "velvet": "#a00046", "blade": "#73beff",
            "glove": "#fff7df", "gold": "#ffac09"}
KNOBS = {"saw gap": Knob(1, .35, 1.55), "heels": Knob(1, .45, 1.5)}
PADS = {"saw": Pad("fire", "blade"), "six boxes": Pad("hold", "satin")}

# First four are the proscenium, measured continuously clockwise from lower left.
ORDER = (2, 10, 0, 1, 11, 3, 9, 7, 4, 8, 6, 5)


def setup(cube):
    g = Place(cube)
    pos = np.choose(np.argmin(abs(cube.xyz), axis=1), cube.xyz01.T).astype(np.float32)
    index = np.argsort(ORDER)[g.edge]
    p = np.where(np.isin(g.edge, [0, 1, 3, 7, 8, 6]), 1-pos, pos)
    # Keep the corner lacing at the ends of the cabinets.
    u = ((p-.5)*1.13+.5).clip(0, 1).astype(np.float32)
    front = np.flatnonzero(g.z > .79)
    angle = ((np.arctan2(g.y[front], g.x[front])/np.pi*2+.5) % 4).astype(np.float32)
    return dict(hero=Hero("voice", 310, 930), score=Score(), box=index, u=u,
                front=front, angle=angle, shine=(g.lane>.69), kick=9., saw=9.,
                time=0., call=9., hand=1, high=.5, start=0, turn=0, sub=0., act=0)


def render(f, rgb):
    a, c = f.state, f.colour
    if f.discontinuity:
        a.update(hero=Hero("voice", 310, 930), kick=9., saw=9., time=0., call=9.,
                 hand=1, high=.5, start=0, turn=0, sub=0., act=0)
    h = a["hero"]
    s = a["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    a["time"] += dt
    if s.drop:
        a.update(start=e.beats, turn=0, act=s.drops)
        if f.track and f.track.phrase:
            a["act"] = sum(p.kind == "chorus" and (i == 0 or f.track.phrases[i-1].kind != "chorus")
                           for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-a["start"]
    second = a["act"] >= 2
    flourish = max(0., min(1., (11-s.since)*.5))
    open_all = f.pad["six boxes"].held
    go = max(s.drive, flourish, float(open_all))
    show = (s.storm>.55 and s.drops and go>.38) or open_all
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+dt
    cut = e.snap or f.pad["saw"].pressed or s.drop
    a["saw"] = 0. if cut else a["saw"]+dt
    if cut:
        a["turn"] += 1
    a["sub"] += (e.rumble-a["sub"])*(1-np.exp(-dt/.12))
    k, saw, bass = a["kick"], a["saw"], a["sub"]
    a["call"] += dt
    if h.note or s.drop:
        a.update(call=0., high=h.pitch, hand=(a["hand"]+(1 if h.pitch<.52 else 3))%4)

    # The stagehands exchange a pair of cabinets on the snare. After
    # eight beats one rolls out into the wings, then it comes back inverted.
    active = np.zeros(12, np.float32)
    active[1] = 1.
    active[3] = .38+.62*go
    if go>.3 or s.opened>=8 and s.calm<5:
        active[2*(n//4%2)] = .94
        if show:
            active[2-2*(n//4%2)] = .94
    if show or go>.65:
        sets = ((4,5), (6,7), (8,10), (9,11))
        pair = (8,10) if flourish else sets[(a["turn"]//(1 if second else 2)+n//8)%4]
        active[list(pair)] = .83 if show else .46
    box = a["box"]
    i = np.flatnonzero(active[box]>0)
    b, u = box[i], a["u"][i]
    flip = (b + n//8 + a["turn"]*(1+b%2) + (b//2)*(n//16%2))%2
    if flourish and not second:
        # Throw each pair out of phase with its neighbours, then catch.
        u = (u + ((b%2)*2-1)*.25*min(1.,s.since)*flourish
             * (1-np.cos(np.pi*s.since+(b//2)*np.pi/2)))%1.
    elif show and (second or s.scene%3==2):
        # Half a revolution on each kick, hinges on alternate ends.
        turn = min(1.,k*1.8)
        roll = .5*(1+np.cos(np.pi*turn))
        u = (u+roll*np.where(b%2,1.,-1.))%1.
    d = np.where(flip, 1-u, u).astype(np.float32)
    joint = .5 + (.04+.08*go)*np.sin((b%3)*2.09+a["time"]*(1.55 if show else .45))
    gap = (.036 + .119*bass + .078*np.exp(-saw/.43))*f.knob["saw gap"]
    seam = abs(d-joint)
    skin = (seam>gap) & (d>.11) & (d<.93)
    weight = active[b]*(.45+.34*go+.28*flourish)
    facing = (d<joint) ^ bool((s.scene+second)%2)
    for mask, tone in ((skin & facing, "satin"), (skin & ~facing, "velvet")):
        rgb[i[mask]] += weight[mask,None]*c[tone]
    trim = skin & ((seam < gap+.035) | (a["shine"][i] & facing))
    rgb[i[trim]] += c["satin"]*.42
    # Slippers telescope out in a pair, heels first, then flick back.
    stretch = (.09+.21*max(0.,1-k/.88)**2+.06*flourish)*f.knob["heels"]
    shoe = (d<stretch) & ((d<stretch*.43) | (d>stretch*.60))
    rgb[i[shoe]] = c["gold"]*(.54+.46*go+.24*e.thump)
    if saw<1.15:
        cross = seam - (.02+.29*saw)
        steel = abs(cross)<(.069 if second else .051)
        rgb[i[steel]] = c["blade"]*(1.15-.82*saw)
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))*(1-.23*h.level)

    # Performer's white glove with a gold wrist. Each syllable picks
    # another corner, sustained vowels wag the fingers round the elbow.
    voice = max(h.level,np.exp(-a["call"]/.52))
    wave = (.12+.28*voice)*np.sin(a["time"]*3.6+a["high"]*4)
    diff = (a["angle"]-a["hand"]-wave+2)%4-2
    width = .15+.13*voice
    j = a["front"]
    wrist = (diff>-.36) & (diff<-.23)
    rgb[j[wrist]] = c["gold"]*.8*s.hero_light
    palm = (diff>-.18) & (diff<width)
    rgb[j[palm]] = c["glove"]*(.54+.74*voice)*s.hero_light
    rgb *= min(1.,.12+f.energy*3.5)
