"""A rawhide drum stretched over the front square. Phetsa pulls a pale lip out
of one blood-red seam at a time. The pegged cords straighten bar by bar and
the fire behind shows through. On the first drop four pegs break in succession,
flinging the skin forward, the loose ends thrashing back down the side rails.
On the next drop opposite corners rip together and the two halves fight."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Crucify Me, Pt. 1", "artist": "ShockOne, Phetsa", "bpm": 175.0, "seconds": 384}
SWATCHES = {"hide": "#ffb478", "edge": "#f70a05", "rust": "#ae2106",
            "fire": "#ff4c00", "bone": "#fff1cf"}
KNOBS = {"tension": Knob(1., .35, 1.5), "recoil": Knob(1., .35, 1.8)}
PADS = {"rip": Pad("fire", "bone"), "stoke": Pad("hold", "fire")}


def setup(cube):
    x, y, z = (cube.xyz/1.30).T.astype(np.float32)
    # Four continuous half-edges in each direction out of the four pegs.
    peg = np.where(y > 0, x > 0, 2 + (x < 0)).astype(int)
    rail = cube.rails & (np.abs(z) < np.abs(x))
    front = (z > 0) & ~rail & cube.edges
    rear = (z < 0) & ~rail & cube.edges
    u = np.where(cube.posts, y, x)
    lane = np.zeros(cube.n, np.float32)
    for part in cube.runs:
        lane[part] = cube.rng.uniform(-1, 1)
    return dict(score=Score(), hero=Hero("voice", 320, 980), peg=peg, u=u, lane=lane,
                depth=(1-z)/2, front=np.flatnonzero(front), rear=np.flatnonzero(rear), rail=np.flatnonzero(rail), post=cube.posts,
                clasp=np.flatnonzero(cube.corners & (z>0)), lace=cube.diagonals, n=0, age=99.,
                pull=np.zeros(4,np.float32), beat=0., kick=9., snap=9., pitch=.5,
                low=0., turn=0, hit=0, start=0, drop=0)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(age=99., n=0, hit=0, kick=9., snap=9., low=0., beat=0., start=0,
                 drop=0, hero=Hero("voice",320,980))
        v["pull"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    v["beat"] += db
    if s.drop:
        v.update(start=e.beats, drop=s.drops)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    if s.drop or f.pad["rip"].pressed:
        v["age"] = 0.
    age = v["age"]
    v["age"] += db
    paired = v["drop"] > 0 and v["drop"]%2 == 0
    n = e.beats-v["start"]
    part = (n//32 + paired) % 4
    flip = n//8%2
    lift = min(1., max(0., (9-age)/1.5))
    drive = max(s.drive, lift)
    v["kick"] = 0 if e.kick or s.drop else v["kick"]+db
    v["snap"] = 0 if e.snap else v["snap"]+db
    if e.snap:
        v["turn"] = 1-v["turn"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-db/.14))
    bass = v["low"]
    t = v["beat"]
    v["pull"] *= np.exp(-db/.83)
    if h.note:
        v["n"] += 1
        v["pitch"] = h.pitch
        v["hit"] = ((v["n"]%2) if h.pitch>.37 else 3-v["n"]%2)
        v["pull"][v["hit"]] = 1.
    if h.on:
        v["pull"][v["hit"]] = max(v["pull"][v["hit"]], .78*h.level)
    strain = min(1., (.12 + .09*((n//4)%8) + .24*bass + .75*e.lift)*f.knob["tension"])
    lag = np.arange(4,dtype=np.float32)
    free = age-(lag%2 if paired else lag)
    snap = np.maximum(0,free)
    whip = np.clip(1-snap/3,0,1)*(free>=0)
    heat = max(lift, float(f.pad["stoke"].held), s.storm*.86, .55*drive)
    # Bass bows the membrane. The hide lifts away from one pair of edges at a time.
    i = v["front"]
    peg, u, post = v["peg"][i], v["u"][i], v["post"][i]
    pull = v["pull"][peg]
    high = (peg%2==flip) if part%2 else (post == bool(flip))
    sign = 2*high.astype(np.float32)-1
    skew = np.sin(t*(1.55 if part==2 else .76)+lag*1.57)
    reach = .23+.14*strain+.13*pull+drive*(.07+.25*(bass-.5)*sign+.15*skew[peg])
    reach += (whip*.33*np.cos(snap*4.8))[peg]*f.knob["recoil"]
    d = np.abs(u)+.095*(1-strain)*v["lane"][i]-reach
    stitch = u*(3.5+.5*post)+.15*skew[peg]+.12*pull
    hole = np.abs(stitch-np.rint(stitch)) < .12+.07*heat
    inside = (d < -.08) & ~hole & (high | (pull>.36) | (lift>.1))
    border = np.abs(d)<.076
    rgb[i[inside]] += c["hide"]*(.39-.33*heat) + c["edge"]*(.88*heat)
    rgb[i[border]] += c["edge"]*(.72+.21*drive)
    # The loose ties run away towards the rear. On kicks they yank back to the audience.
    j = v["rail"]
    length, lane, q = v["depth"][j], v["lane"][j], v["peg"][j]
    wobble = lane*(1-strain)*.11*np.sin(2*t+length*5)
    cord = length+wobble+.16*whip[q]*np.sin(11*snap[q]+lane)*f.knob["recoil"]
    knot = cord*3.1 + (1-2*(q%2))*(.33*bass+.08*t)
    ties = (abs(knot-np.rint(knot)) < .098+.034*drive) & ((q%2==flip) | (lift>.1))
    rgb[j[ties]] += c["rust"]*(.56+.62*strain)
    k = v["kick"]
    if k < 1.05:
        jerk = abs(cord-.88+1.08*k)<.13
        rgb[j[jerk]] += c["fire"]*(.20+.81*drive)
    if age<7:
        loose = abs(cord-.12-.63*snap[q])<.19
        rgb[j] += c["hide"]*(loose*whip[q]*.96)[:,None]
    j = v["rear"]
    q = v["peg"][j]
    ribs = np.abs(v["u"][j] + .19*skew[q])
    coals = (abs(ribs-.17-.42*bass)<.06+.10*bass) & ((q%2!=flip) | (lift>.1))
    rgb[j[coals]] += c["edge"]*(.06+.63*heat)
    j = v["clasp"]
    q = v["peg"][j]
    clasps = (v["lace"][j] ^ (whip[q]>.15)) & ((q%2==n//4%2) | (lift>.1) | (v["pull"][q]>.42))
    rgb[j[clasps]] += c["edge"]*(.37+.57*drive)
    # Snare splits the two ends of a seam. The other axis answers after 16 beats.
    a = v["snap"]
    if a<1:
        cut = (post==bool(v["turn"]^(n//16%2))) & (abs(abs(u)-a*1.05)<.21)
        rgb[i[cut]] += c["hide"]*(.22+.76*drive)*(1-.48*a)
    if age<9:
        torn = (free[q]>=0) & (free[q]<.86)
        rgb[j[torn]] += c["bone"]*.94
        ring = (abs(abs(d)-.23)<.085) & ~hole
        rgb[i[ring]] += c["fire"]*lift
    rgb *= s.light*(.28+.72*min(1.,s.togo/8))*(1-.20*h.shine)
    # The singing edge stays pale against the furnace, even at full pressure.
    lip = (np.abs(d+.06)<.043+.17*pull) & (pull>.08)
    rgb[i] += c["bone"]*(lip*(.15+.99*pull)*s.hero_light)[:,None]
    rgb *= min(1., .19+3*f.energy)
