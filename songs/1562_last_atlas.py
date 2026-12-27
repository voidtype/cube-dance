"""One last flight. A scarlet pen draws between cities on a folded atlas, slowing at
each stop. A clear note stamps a cross and its round postmark in warm ivory. Bass
moves the coastlines, kick opens the flight path and snare flicks the page over.
The first drop unfolds four blue sea lanes towards us. On the return the map tears
diagonally from the top left and the plane lands on the empty lower right corner.
Now two planes pull the torn halves of the route in opposite directions."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "One Last Quest", "artist": "S.P.Y", "bpm": 172.0, "seconds": 357}
SWATCHES = {"ink": "#ff1006", "chart": "#e68c37", "sea": "#006cca", "crest": "#39caff", "paper": "#ffedb6"}
KNOBS = {"airspeed": Knob(1, .45, 2), "coast": Knob(1, .4, 1.5)}
PADS = {"stamp": Pad("fire", "paper"), "return": Pad("toggle", "ink")}
CITIES = (1, 3, 7, 5)


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.3).T
    # Distance along the four edges of the paper. Corners are whole stamps.
    path = np.zeros(cube.n, np.float32)
    for k, a in enumerate(CITIES):
        i, u = cube.route(a, CITIES[(k+1)%4])
        path[i] = k + u
    for k, a in enumerate(CITIES):
        path[cube.corner[a]] = k
    front = (z > .72) & (cube.posts | cube.corners | (abs(x) < .77))
    ocean = ~front & ~cube.corners
    depth = (1-z)*.5
    tide = .69*depth + .22*y + .18*x
    return dict(g=g, score=Score(), hero=Hero("lead", 360, 760), path=path, front=front,
                rim=cube.corners & ~cube.diagonals & (z>.95), ocean=ocean, tide=tide,
                depth=depth, x=x, y=y, z=z, sheet=(x-y+2)*.25,
                miles=0., boost=0., turn=0, start=0, stamp=3, age=9.,
                kick=9., snap=9., sign=1, pitch=.5, drop=0, clock=0.)


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",360,760), miles=0., boost=0., turn=0, start=0,
                  age=9., kick=9., snap=9., drop=0, clock=0.)
    h, g = st["hero"], st["g"]
    s = st["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        st.update(start=e.beats, miles=0., drop=s.drops)
        if f.track and f.track.phrase:
            st["drop"] = max(s.drops, sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                          for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    second = st["drop"] >= 2
    n = e.beats-st["start"]
    act, answer = s.scene%4, (n//8)%2
    launch = min(1., max(0., (11-s.since)/3))
    go = max(launch, s.drive)
    st["clock"] += b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    if e.snap:
        st["sign"] *= -1
    # A high note reaches the far city. Repeated pitches alternate the two banks.
    st["age"] += b
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.21 and st["age"]>.32) or f.pad["stamp"].pressed or s.drop:
        st["turn"] += 1
        st["pitch"], st["age"], st["boost"] = h.pitch, 0., .24
        city = (7,3)[st["turn"]%2] if h.pitch>.43 else (1,5 if second else 7)[st["turn"]%2]
        st["stamp"] = (5 if second else 3) if s.drop else city
    step = st["boost"]*(1-np.exp(-b/.14))
    st["boost"] -= step
    st["miles"] += ((.071+.21*go+.22*e.thump*go+.11*launch)*b+step)*f.knob["airspeed"]
    miles = st["miles"]
    wait = min(.64, .16+.04*int(miles))
    u = max(0., (miles%1-wait)/(1-wait))
    head = int(miles)+u*u*(3-2*u)
    direction = -1 if f.pad["return"].active ^ bool(n//16%2) else 1
    if not second:
        head = 2-abs(2-head%4)
        direction *= 1 if miles%4<2 else -1
        if f.pad["return"].active ^ bool(n//16%2):
            head = 2-head
    else:
        head = (3+direction*head)%4
    path, front, rim = st["path"], st["front"], st["rim"]
    ocean, z = st["ocean"], st["z"]
    def paint(mask, colour, amount):
        i = np.flatnonzero(mask)
        rgb[i] += c[colour]*amount
    # Printed scale and contour lines on the folds behind the red track.
    tide = st["tide"] + .13*np.sin(3*st["x"]+st["clock"]*.31) - .32*e.rumble
    wave = np.abs(np.sin((5+act)*tide+st["clock"]*.38))
    sea = ocean & ((z>-.7) | (launch>.1) | ((st["x"]>0)==bool(answer)) & (go>.6))
    paint(sea & (wave < (.15+.21*e.rumble)*f.knob["coast"]), "sea", .32+.43*go)
    paint(sea & (wave < .06+.04*e.rumble), "crest", .16+.52*e.rumble*go)
    paint(f.cube.diagonals & (z<0) & (g.near==2*act) & (go>.5), "sea", .33+.52*e.rumble)
    chart = front & ((path<=2.05) | second)
    paint(chart & (rim | (~g.corner & (path*9%1<.21))), "chart", .42+.17*go)
    # Kick draws two contrails out from the fold. Snare peels opposite edges.
    kick, snap = st["kick"], st["snap"]
    if kick<1.05 and go>.24:
        d = abs(st["x"]) if not answer else abs(st["y"])
        paint(front & (abs(d-1.18*kick)<.18) & (~g.corner | rim), "ink", .97*go)
        paint(ocean & (abs(st["depth"]-.88*kick)<.105) & (abs(z)<.76), "crest", .78*go)
    if snap<1.1 and go>.24:
        fold = st["sheet"] if act%2 else (1+st["y"])*.5
        if st["sign"]<0:
            fold = 1-fold
        paint((abs(fold-snap)<.095) & (~g.corner | (f.cube.diagonals & (z>.95))) & (z>-.3), "chart", go*.9)
    if launch:
        if second:
            split = abs(st["sheet"]-min(1., s.since/2.2))
            paint((split<.18) & front & (~g.corner | rim), "ink", launch)
            paint((split<.06) & (z>.95), "paper", .8*launch)
            paint((g.near==5) & rim, "paper", launch)
        else:
            # Water rolls out of the depth rails and breaks down the two front posts.
            surge = (1-st["y"])*.5 - (s.since%2)*.64
            paint(front & g.post & (abs(surge)<.32), "crest", launch)
            paint((abs(z)<.76) & (abs(st["y"])>.94) & (abs(st["x"])>.76), "sea", launch)
            paint((z<0) & (st["y"]>0) & f.cube.diagonals, "crest", .79*launch)
    # The pen leaves an unbroken red stroke, with black space ahead of the nib.
    lag = (head-path)*direction
    if second:
        lag = (lag+.15)%4-.15
    long = .76+.43*go+.54*launch
    paint(chart & (lag>=0) & (lag<long) & (~g.corner | rim), "ink", 1.12)
    if second or (s.storm>.65 and act in (1,3)):
        echo = (path+head-2)%4
        paint(front & (echo<.69) & (~g.corner | rim), "ink", .83)
        paint(front & (echo<.12) & (~g.corner | (z>.95)), "paper", .74)
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*(1-.2*h.shine)
    paint(chart & (abs(lag)<.115) & (~g.corner | (z>.95)), "paper", s.hero_light)
    age = st["age"]
    if age<1.6:
        d = g.gaps[:,st["stamp"]]
        paint((abs(d-.13-age*.44)<.064) & (z>.74) & (~g.corner | rim), "paper", s.hero_light*min(1.,1.6-age))
        paint((g.near==st["stamp"]) & f.cube.diagonals & (z>.95), "paper", s.hero_light*np.exp(-age/.55))
    rgb *= (.34+.66*min(1.,f.energy*4))*(.81+.19*go)
