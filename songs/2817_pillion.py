"""Hold On To Love. A mint scooter carries two people across the market,
two heads bobbing above hollow wheels, a coral scarf whipping out behind.
The passenger leans in at a red light. The snare squeezes the two together,
the voice billows the silk. The drop launches them up the side of the hill
and the scarf winds once around the whole front. They fly back upside down
on the next hill, with street lamps streaming past in deep perspective."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Hold On To Love - Cyantific Remix", "artist": "Netsky", "bpm": 174.0, "seconds": 311}
SWATCHES = {"mint": "#08ffbc", "silk": "#ff3251", "melon": "#ffad56",
            "headlamp": "#d4fff0", "stall": "#007793"}
KNOBS = {"scarf": Knob(1., .35, 1.65), "traffic": Knob(1., .2, 2.)}
PADS = {"jump": Pad("fire", "mint"), "hug": Pad("hold", "silk")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    # Unroll the front from the middle of the road. Use separate tubes
    # for wheels and riders, even when banking through a corner.
    side = abs(x) > abs(y)
    path = np.where(side, np.where(x>0, 2+y, 6-y), np.where(y>0, 4-x, x))
    outer = np.maximum(abs(x), abs(y)) > .93
    street = np.flatnonzero((z>.79) & (cube.posts | cube.corners | (cube.rails & (abs(x)<abs(z)))))
    shops = np.flatnonzero(cube.posts)
    depth = np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    roof = np.flatnonzero(cube.rails & (y>0) & (z>.8) & (abs(x)<abs(z)))
    return dict(score=Score(), hero=Hero("voice", 365, 1320), x=x, y=y, z=z,
                street=street, track=path[street], rim=outer[street], shops=shops, depth=depth,
                roof=roof, time=0., road=0., kick=8., snap=8., jump=99., call=8., hold=0.,
                start=0, sign=1, low=0., speed=0., signal=0.)


def add(rgb, i, tone, value):
    j = np.flatnonzero(value>.008)
    k, a = i[j], value[j].astype(np.float32)
    for m in range(3):
        rgb[k, m] += tone[m]*a


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice", 365, 1320), time=0., road=0., kick=8., snap=8., jump=99.,
                 call=8., hold=0., start=0, sign=1, low=0., speed=0., signal=0.)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    v["time"] += b
    v["jump"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["call"] = 0. if h.note else v["call"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    if s.drop:
        hill = s.drops
        if f.track and f.track.phrase:
            hill = sum(p.kind=="chorus" and (not a or f.track.phrases[a-1].kind!="chorus")
                       for a,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.18*s.span)
        v.update(start=e.beats, jump=0., sign=1 if hill%2 else -1)
    n = e.beats-v["start"]
    act = (s.scene+s.drops)%4
    if f.pad["jump"].pressed or (e.beat and n%32==16 and s.storm>.76 and v["jump"]>12):
        v.update(jump=0., sign=-v["sign"])
    j = v["jump"]
    flight = np.clip((10-j)*.5, 0., 1.)
    go = max(s.drive, flight)
    t, low, k = v["time"], v["low"], v["kick"]
    v["speed"] += (go-v["speed"])*(1-np.exp(-b/.6))
    v["road"] += b*(.03+v["speed"]*(.36+.36*low)+.24*e.thump)*f.knob["traffic"]
    road = v["road"]
    squeeze = max(float(f.pad["hug"].held), np.exp(-v["snap"]/.46), .84*(1-go))
    v["hold"] += (squeeze-v["hold"])*(1-np.exp(-b/.085))
    clasp = v["hold"]
    bump = np.sin(np.pi*min(1., k*1.8))*(.12+.16*go)
    voice = max(h.level, np.exp(-v["call"]/.52))
    x, y, z = v["x"], v["y"], v["z"]
    mint, silk, melon = c["mint"], c["silk"], c["melon"]

    # Close lamps fly down the posts. The far row is slower and smaller.
    i = v["shops"]
    near = z[i]>0
    lane = np.where(near, 1., .44)
    turn = np.sign(x[i])*(1 if n//8%2 else -1)
    flow = y[i] + road*lane + turn*.36
    spacing = 1.26 if act in (0, 2) else 1.65
    lamp = abs(flow/spacing-np.rint(flow/spacing))*spacing
    scales = (.31+.69*go)*lane*np.where(near, 1., .49)
    add(rgb, i, melon, (lamp < .12+.11*low)*scales*(.54+.37*low))
    add(rgb, i, silk, (abs(lamp-.21)<.045)*scales)
    # Stacked blue cages spread apart with the bass, then fold flat.
    rack = abs((flow+.55)*2.45-np.rint((flow+.55)*2.45))
    add(rgb, i, c["stall"], (rack<.075+.065*low)*(lamp>.31)*go*(.72+.44*low)*near)
    # A brake signal above their heads. The two cheeks meet when it stops.
    v["signal"] += (float(s.calm>2)-v["signal"])*(1-np.exp(-b/.65))
    i = v["roof"]
    u = abs(x[i])
    add(rgb, i, silk, (u<.29)*v["signal"])
    add(rgb, i, melon, (abs(u-.36)<.036)*v["signal"]*.75)
    # A kick tears a pair of wheel tracks away from the crowd. Snare
    # pulls two warm arms together across the opposite rail.
    i = v["depth"]
    q = z[i]
    tail = 1.-min(2.3, k*2.8)
    streak = q-tail
    add(rgb, i, mint, (y[i]<0)*(streak>-.16)*(streak<.48)*go*max(0.,1.-k*.78))
    steam = abs((q-.63*road+.18*np.sign(x[i]))*1.36)
    add(rgb, i, c["stall"], (abs(steam-np.rint(steam))<.075)*(.46+.69*low)*go*(y[i]<0))
    add(rgb, i, melon, (y[i]>0)*(abs(q-.7)<.23)*e.air*go)
    i = v["roof"]
    width = .70-.59*clasp
    add(rgb, i, silk, (abs(u-width)<.17)*go*(.32+.72*clasp))
    add(rgb, i, melon, (abs(u-width)<.09)*go*e.crack)
    rgb *= s.light*(1-.34*voice)*(.13+.87*np.clip(s.togo/8, 0, 1))

    # Launch up the wall, coast over the crown and land back on the road.
    # On the second hill they linger at the top and dive.
    i, rim = v["street"], v["rim"]
    way = v["sign"] if j<10 else (1 if n//16%2==0 else -1)
    travel = min(1., j/8)
    if way < 0:
        travel += .11*np.sin(2*np.pi*travel)
    bank = .39*np.sin(road*.81)+.12*low
    at = 8*travel+bank*(1-flight)
    a = v["track"]*way-at
    d = a-8*np.rint(a/8)
    # A scarf fixed to the passenger, with a bright moving hem on the voice.
    lag = (-a-.26)%8
    length = min(7.78, (.75+.47*go+.40*voice)*f.knob["scarf"]+flight*(2.4+min(5.5, j*1.7)))
    ripple = np.sin(5*lag-2.7*t+.8*voice)
    hem = (rim == (ripple>.05))
    cloth = (lag<length)*(lag>.04)*np.clip((length-lag)*3, 0, 1)
    light = s.hero_light*(.40+.6*np.clip(s.togo/6, 0, 1))
    add(rgb, i, silk, cloth*hem*light*(.65+.34*voice))
    # At speed the lining shows on the other side of each fold.
    add(rgb, i, silk, cloth*(~hem)*(abs(ripple)<.61)*light*flight*.65)
    seam = abs(lag-min(length-.12, .07+v["call"]*2.8))
    add(rgb, i, melon, cloth*(seam<.23)*(~hem)*light*1.24*voice)
    # Make room for two hollow tyres, a bright chassis and the pair of heads.
    body = abs(d)<.65
    rgb[i[body]] *= .05
    wheel = abs(abs(d)-.37)
    add(rgb, i, mint, rim*(wheel>.069)*(wheel<.20+.04*e.thump)*light)
    add(rgb, i, mint, (abs(d)<.17)*rim*light*(.50+.42*low))
    add(rgb, i, c["headlamp"], (d>.52)*(d<.68)*light*(.56+.56*e.thump))
    passenger = -.32+.17*clasp-bump*.57
    driver = .22-.05*clasp
    face = np.minimum(abs(d-driver), abs(d-passenger))
    add(rgb, i, melon, (~rim)*(face<.13)*light*(d<0))
    add(rgb, i, c["headlamp"], (~rim)*(face<.12)*light*np.where(d<0, .22*voice, .74+.42*voice))
    add(rgb, i, silk, rim*(d>passenger)*(d<driver)*light*clasp*.75)
    rgb *= min(1., 4*f.energy)
