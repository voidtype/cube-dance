"""Chocolate Matter. A clay pot tips on the front truss. Each sung attack drops a
pearl through the stream and the glitch cuts it into beads, suspended in midair.
The kick splashes the bottom cup sideways. Four pots tip together at the chorus
and strawberry froth boils up over the chocolate. The next pour defies gravity,
then the two front pots trade hot and cold ends before the last double overflow.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Chocolate Matter", "artist": "Sweet Trip", "bpm": 125.98, "seconds": 243}
SWATCHES = {"cacao": "#963609", "clay": "#ff691b", "foam": "#ff278b",
            "cream": "#ffe4be", "spice": "#ff1608"}
KNOBS = {"gravity": Knob(1, .45, 1.8), "froth": Knob(1, .4, 1.55)}
PADS = {"spill": Pad("fire", "foam"), "suspend": Pad("hold", "cream")}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    # Pour numbers start at the two corners nearest the audience.
    side = (x > 0).astype(int) + 2*(z < 0)
    groups = []
    for mask in (cube.posts, cube.rails, cube.corners):
        j = np.flatnonzero(mask)
        groups.append((j, side[j], y[j], (z[j] > 0)))
    r = groups[1][0]
    length = np.where(np.abs(x[r]) < np.abs(z[r]), x[r], z[r])
    p = groups[0][0]
    return dict(score=Score(), hero=Hero("voice", 325, 845), groups=groups,
                edge=1-np.abs(length), lane=(np.abs(x[p]) > 1.15),
                speck=cube.rng.random(len(r)).astype(np.float32),
                flow=np.zeros(4, np.float32), fall=0., chop=0., splash=9.,
                spill=99., tap=9., time=0., start=0, pitch=.5, pearls=[], act=0)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(pearls=[], spill=99., tap=9., splash=9., flow=np.zeros(4, np.float32),
                 time=0., fall=0., chop=0., start=0, act=0, hero=Hero("voice",325,845))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, act=s.drops, fall=0.)
        if f.track and f.track.phrase:
            v["act"] = sum(q.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                           for i,q in enumerate(f.track.phrases) if q.time <= (f.track.elapsed or 0)+.05) or s.drops
    if s.drop or f.pad["spill"].pressed:
        v["spill"] = 0.
    else:
        v["spill"] += b
    age = v["spill"]
    boil = np.clip((10-age)*.5,0,1)
    drive = max(s.drive, boil)
    n, act = e.beats-v["start"], v["act"]
    main = (n//8 + n//32 + act)%2
    v["time"] += b
    v["splash"] = 0. if e.kick or s.drop else v["splash"]+b
    v["tap"] = 0. if e.snap else v["tap"]+b
    cut = f.pad["suspend"].held or (v["tap"] < .26 and e.air > .09)
    v["chop"] += (float(cut)-v["chop"])*(1-np.exp(-b/.074))
    move = b*f.knob["gravity"]*(1-.97*v["chop"])
    v["fall"] += move*(.36+.56*drive+.19*e.rumble)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21):
        v["pitch"] = h.pitch
        v["pearls"] = (v["pearls"][-1:] + [[0., main if h.pitch<.58 else 1-main, h.pitch]])
    for pearl in v["pearls"]:
        pearl[0] += move
    v["pearls"] = [p for p in v["pearls"] if p[0]<1.35]

    # Trade pots, with a late answer from the opposite corner. During the
    # build the two distant pots drain, leaving the nearest lip suspended.
    target = np.zeros(4,np.float32)
    target[main] = 1
    target[1-main] = drive*(.27 if n//16%2 else .03)
    target[3-main] = drive*.32
    if act and s.storm>.68:
        target[1-main] = .62
        target[2+main] = .09
    target[1-main] *= min(1.,max(0.,s.togo/6))
    v["flow"] += (target-v["flow"])*(1-np.exp(-b/.38))
    flow = np.maximum(v["flow"],boil).astype(np.float32)
    invert = np.zeros(4,bool)
    if act and s.storm>.56:
        if act%4==2:
            invert[:] = True
        elif act%4==3:
            invert[(n//4)%2::2] = True
        elif n//16%2:
            invert[2:] = True
    t, bass = v["time"], min(1.,e.rumble)
    foam = f.knob["froth"]
    jump = v["splash"]
    surge = max(0.,1-jump/1.15)
    height = (.09+.14*bass+.14*surge+.42*boil*(1-np.exp(-age/.84)))*foam
    (p,k,y,front),(r,m,ry,near),(j,a,jy,facing) = v["groups"]
    down = np.where(invert[k],(1+y)*.5,(1-y)*.5)
    top = np.where(invert[a],jy<0,jy>0)
    # Terracotta cups, an open rim on the pouring end and a rising head
    # on the receiving end. The X lacing is cinnamon on each sharp hit.
    power = flow[a]*(.30+.70*facing)
    lip = np.abs(jy) < 1.08+.13*e.crack
    body = ~f.cube.diagonals[j]
    cups = (body*power*facing*(.42+.36*bass))[:,None]*c["cacao"]
    cups += (lip*power*(.68+.3*boil))[:,None]*c["clay"]
    cups += (~top*~body*power*(.57+.46*surge))[:,None]*c["foam"]
    cups += (~body*e.crack*power*facing)[:,None]*c["spice"]
    rgb[j] = cups

    # Continuous rope in the outside cords. At a cut, evenly spaced
    # droplets hang still, including their tiny reflected highlights.
    u = down*(4.1+1.45*(n//32%2))-v["fall"]*4+.14*k
    grain = np.abs(u-np.rint(u))
    gap = np.clip((.34-.17*v["chop"]-grain)*22,0,1)
    cord = np.where(v["lane"],.94,.06+.19*bass)
    rich = flow[k]*(.56+.44*front)
    rope = cord*gap*rich
    stream = rope[:,None]*c["cacao"]
    stream += ((grain<.115)*rope*(.42+.42*e.thump))[:,None]*c["clay"]
    # The last overflow comes from both mouths.
    distance = np.minimum(down,1-down) if act>=4 and boil else 1-down
    rim = height+.045*np.sin(7*t+2*k)+.036*v["lane"]
    bubbles = np.sin(41*distance+4*t+2*k)
    fizz = (distance<rim)*(.35+.64*(bubbles>-.16))*rich
    stream += fizz[:,None]*c["foam"]
    stream += ((np.abs(distance-rim)<.023)*rich)[:,None]*c["cream"]
    rgb[p] = stream

    # A kick jumps out to the middle of the floor. A snare breaks
    # the top into little hot red flecks, then pulls them into the pot.
    d = v["edge"]
    floor = (ry<0) ^ invert[m]
    weight = (.16+.84*flow[m])*(.27+.73*near)
    reach = (.14+.29*bass+.15*boil)*foam
    beads = np.sin(d*19+4*t+1.6*m) > -.31
    spatter = (floor*weight*(d<reach)*beads*.87)[:,None]*c["foam"]
    shock = (np.abs(d-1.28*jump)<.25)*surge*floor
    spatter += (shock*near*drive)[:,None]*c["foam"]
    pop = (np.abs(d-.85+v["tap"]*1.42)<.29)*(v["speck"]>.22)
    spatter += (~floor*pop*near*drive)[:,None]*c["spice"]
    spatter += (~floor*weight*(d<.08+.29*bass)*(.45+.52*e.thump))[:,None]*c["clay"]
    rgb[r] = spatter
    rgb *= s.light*(.22+.78*np.clip(s.togo/8,0,1))*(.88+.26*boil)

    for age, which, pitch in v["pearls"]:
        delta = down-(.18*age+.86*age**2)
        head = np.clip((.048+.034*pitch-np.abs(delta))*30,0,1)
        rgb[p] += (head*(k==which)*s.hero_light)[:,None]*c["cream"]
    rgb *= min(1.,.21+3.1*f.energy)
