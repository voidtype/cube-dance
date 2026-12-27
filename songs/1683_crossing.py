"""Five streams of lemon scooter lamps give way to a jade pedestrian. Each
syllable plants another footprint, squeezing the headlights out to either side.
On the drop the raised hand leads traffic up one post and over the roof.
Next time the walker splits into twins and the two motorcades braid together."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Where We Go - Original Mix", "artist": "Calyx & TeeBee, Doktor", "bpm": 172.0, "seconds": 264}
SWATCHES = {"lemon": "#ffda0a", "lamp": "#caf1ff", "jade": "#00ff85", "tyre": "#00955a"}
KNOBS = {"traffic": Knob(1., .35, 1.8), "stride": Knob(1., .4, 2.)}
PADS = {"step": Pad("fire", "jade"), "convoy": Pad("hold", "lemon")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Distance from the centre of the front kerb, going either way to the roof.
    front = np.flatnonzero(z > .81)
    side = np.where(x[front]<0, -1., 1.).astype(np.float32)
    path = np.where(abs(x) < abs(y), np.where(y < 0, abs(x)/2, 2-abs(x)/2), 1+y/2)
    rest = np.flatnonzero(z <= .81)
    road = np.where(z < -.81, 1.5+x/2, (1-z)/2)
    # Stagger the filaments on each truss. Two oncoming pairs and one fast middle lane.
    lane = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        lane[part] = i % 5
    return dict(hero=Hero("voice", 370, 1100), score=Score(), front=front, side=side,
                path=path[front], rest=rest, road=road[rest], y=y[rest], x=x[rest],
                lane=lane, phase=np.zeros(5, np.float32), clock=0., step=0., foot=0., kick=9.,
                snap=9., mark=9., who=1, lift=0., start=0, act=0, marks=[])


def add(rgb, i, col, a):
    j = np.flatnonzero(a > .01)
    if j.size:
        idx, val = i[j], a[j].astype(np.float32)
        for channel in range(3):
            rgb[idx, channel] += col[channel]*val


def lamps(rgb, i, c, d, width, power, twin):
    # A little dark between the two bulbs, then a long yellow streak.
    lens = np.minimum(abs(d-.032), np.where(twin, abs(d-.126), 2.))
    tail = np.clip(1-d/width, 0, 1)**.72
    add(rgb, i, c["lemon"], tail*power*.82)
    add(rgb, i, c["lamp"], np.clip((.032-lens)*80, 0, 1)*power*.85)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice", 370, 1100), clock=0., step=0., foot=0., kick=9.,
                 snap=9., mark=9., lift=0., start=0, act=0, marks=[])
        v["phase"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, who=1 if v["foot"] >= 0 else -1, act=s.drops, marks=[])
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind == "chorus" and (not i or f.track.phrases[i-1].kind != "chorus")
                           for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)) or s.drops
        v["phase"][:] = 0
    n = e.beats-v["start"]
    flip, swap, scene = n//8%2, n//16%2, s.scene%3
    twin = v["act"] >= 2
    rush = max(float(f.pad["convoy"].held), min(1., max(0., (11-s.since)/3)))
    drive = max(s.drive, rush)
    v["lift"] += (max(rush, s.storm*drive)-v["lift"])*(1-np.exp(-b/.85))
    up = max(v["lift"], rush)
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["mark"] += b
    if h.note or f.pad["step"].pressed:
        v["step"] += (.074+.095*h.pitch)*f.knob["stride"]
        v["mark"] = 0.
        v["marks"] = [(v["foot"], 0.)] + v["marks"][:3]
    v["step"] += b*(.014+.018*h.shine)
    # Slow steps across the kerb become a continuous climb. At roof level
    # the leader crosses to the other post without reversing.
    goal = .61-abs((v["step"]+.61)%2.44-1.22)
    v["foot"] += (goal-v["foot"])*(1-np.exp(-b/.12))
    foot = v["foot"]
    if s.since < 8:
        along = (.5 + s.since*(.53 if twin else .37) + .08*h.level)%4
        foot = v["who"]*(along if along < 2 else along-4)
    elif up > .45:
        along = (v["step"]*1.8 + .19*v["clock"])%4
        foot = (along if along < 2 else along-4)*(-1 if swap else 1)
    i, side, p = v["front"], v["side"], v["path"]
    dist = abs(p*side-foot)
    dist = np.minimum(dist, 4-dist)
    if twin and up > .45 or f.pad["convoy"].held:
        dist = abs(p-abs(foot))
    signal = max(h.level, np.exp(-v["mark"]/.37), rush*.64)
    gap = .18 + .12*signal
    clear = np.clip((dist-gap)*11, 0, 1)
    # The lane nearest the walker bows away, the opposing one cuts in behind.
    speed = (.076+.22*drive+.15*e.rumble+.17*e.thump)*f.knob["traffic"]
    v["phase"] += b*speed*np.array([1., .84, 1.24, .93, 1.09])
    lanes = v["lane"][i]
    direction = np.where(lanes < 2, -1., 1.).astype(np.float32) * side
    if scene == 1:
        direction *= -1
    if up > .55:
        direction = np.where((lanes == 1) & (flip == 1), -1., 1.) if twin or scene == 0 else side*v["who"]
    phase = (v["phase"] + .16*np.arange(5,dtype=np.float32))[lanes]
    d = (phase-direction*(p+.17*clear)) % (.84 if not swap else .72)
    reach = .79 + .11*drive + 1.13*up + .27*e.rumble
    power = (.52+.26*drive+.32*rush)*clear*np.clip((reach-p)*6, 0, 1)
    width = .24+.17*e.rumble+.035*up
    lamps(rgb, i, c, d, width, power, (lanes%2 == flip))
    # Kick folds the kerb upwards. The snare sends two horns out from the roof centre.
    k, a = v["kick"], v["snap"]
    if k < .95:
        skid = p-(.08+k*(1.38 if not swap else 1.85))
        add(rgb, i, c["lemon"], np.clip(1.45-abs(skid)*5,0,1)*clear*drive*(1-k))
    if a < 1.1:
        horn = abs(p-1.98+a*(1.2+.3*flip))
        add(rgb, i, c["lamp"], np.clip(1.45-6*horn,0,1)*drive*clear*(1-a*.9)*.79)
    j, road, y = v["rest"], v["road"], v["y"]
    lanes = v["lane"][j]
    stream = (v["phase"][lanes] + road*np.sign(v["x"])*(-1 if flip else 1) + lanes*.12) % .87
    weight = np.where(y < -.78, .49+.21*drive, np.where(y > .78, .59*up, .10*up))
    lamps(rgb, j, c, stream, width*.83, weight*(.26+.74*drive), lanes%2 == swap)
    # In the lull one pair of lamps hangs over the crossing. The pedestrian's
    # signal swings it back and forth above the empty street.
    if drive < .55:
        swing = abs(p*side) - (1.78+.16*np.sin(v['clock']*.52))
        add(rgb, i, c['lemon'], np.clip(1.5-abs(swing)*10,0,1)*(.55-drive)*(.6+signal))
    if a < 1.2:
        add(rgb, j, c["lemon"], (y>.78)*np.clip(1.6-abs(road-a)*5,0,1)*drive*(1-a*.8)*.7)
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    for old, age in v["marks"]:
        if age < 1.3 and up < .45:
            add(rgb, i, c["tyre"], (abs(p*side-old)<.093)*(1-age/1.3)*s.light)
    v["marks"] = [(old, age+b) for old,age in v["marks"] if age < 1.3]
    add(rgb, i, c["jade"], np.clip((gap-dist)*30,0,1)*(.62+.56*signal)*s.hero_light)
    add(rgb, i, c["lamp"], (abs(dist-gap+.045)<.025)*signal*s.hero_light*.8)
    rgb *= min(1., .16+3*f.energy)
