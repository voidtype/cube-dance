"""LK. A Bonfim ribbon with three wishes tied across the lintel. The guitar
picks out each knot, twisting the green and mango tails. In the break they
hang loose. The bass pulls a bow across the sill and each snare yanks it.
At the drop all three knots slip, streak down the posts and bounce. The
second time the strips fly up from the floor and knot together overhead."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "LK (Full Length Version)", "artist": "DJ Marky & XRS featuring Stamina MC", "bpm": 174.0, "seconds": 366}
SWATCHES = {"palm": "#00bc65", "lime": "#abf327", "mango": "#ff9006", "wish": "#fffacf", "print": "#e53a09"}
KNOBS = {"flutter": Knob(1., .2, 2.), "length": Knob(1., .55, 1.5)}
PADS = {"untie": Pad("fire", "mango"), "cross": Pad("toggle", "palm")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).astype(np.float32).T
    # Distance down either side of the doorway, starting at the centre of the lintel.
    u = np.where(cube.posts, 2-y, np.where(y>0, abs(x), 4-abs(x)))
    deep = cube.rails & (abs(x)>abs(z))
    front = (z>0) & ~deep
    lane = (abs(z)>.92).astype(np.float32)
    return dict(score=Score(), hero=Hero("lead", 285, 735), u=u, right=x>0, front=front,
                side=np.sign(x), lane=lane, deep=deep, z=z, top=y>0, rear=(z<0)&~deep,
                time=0., turn=0., tug=9., foot=9., loose=99., pick=1, last=.5,
                hit=np.zeros(3), count=0, base=0, lift=False, low=0.)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",285,735), time=0., turn=0., tug=9., foot=9.,
                 loose=99., count=0, base=0, lift=False, low=0.)
        v["hit"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["time"] += b
    v["foot"] = 0. if e.kick else v["foot"]+b
    v["tug"] = 0. if e.snap else v["tug"]+b
    v["loose"] += b
    if s.drop or f.pad["untie"].pressed:
        v.update(loose=0., base=e.beats, lift=(s.drops%2==0), foot=0.)
        if s.drop and f.track and f.track.phrases:
            phrases = f.track.phrases
            seen = sum(p.kind=="chorus" and (not i or phrases[i-1].kind!="chorus")
                       for i,p in enumerate(phrases) if p.time <= (f.track.elapsed or 0)+.3*s.span)
            v["lift"] = max(seen,s.drops)%2==0
        v["hit"][:] = 1.
    n = e.beats-v["base"]
    act = (n//32+s.drops)%4
    t, age = v["time"], v["loose"]
    burst = max(0., min(1., (12-age)/3))
    go = max(s.drive, burst)
    intro = bool(f.track and f.track.phrase and f.track.phrase.kind=="intro")
    if intro and not burst:
        go *= .42
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.21))
    bass = v["low"]
    v["hit"] *= np.exp(-b/.69)
    if h.note or (h.on and abs(v["last"]-h.pitch)>.19 and v["hit"].max()<.69):
        pick = min(2, int(h.pitch*3.8))
        if pick == v["pick"]:
            pick = (pick+1+n//8%2)%3
        v.update(pick=pick, last=h.pitch, count=v["count"]+1)
        v["hit"][pick] = 1.
    v["turn"] += b*(.35+go*.75)*f.knob["flutter"]
    right, front = v["right"], v["front"]
    flip = v["lift"] if age<12 else (act==3 and go>.5)
    u = 4-v["u"] if flip else v["u"]
    side = v["side"]
    swapped = bool(n//8%2) ^ f.pad["cross"].active
    lead = right ^ swapped
    # A heel hitting the floor throws both ends through the depth of the frame.
    foot = v["foot"]
    z = v["z"]
    kick = abs(z-(.94-2.12*foot))
    slap = abs(z-(-.88+2.55*v["tug"]))
    deep = v["deep"]
    def put(ink, weight):
        i = np.flatnonzero(weight>.015)
        if i.size:
            amount = weight[i].astype(np.float32,copy=False)
            for k in range(3):
                rgb[i,k] += amount*c[ink][k]
    put("mango", deep*~v["top"]*(kick<.37)*go*(.56+.39*e.thump))
    put("lime", deep*v["top"]*(slap<.32)*(.26+.51*go))
    # Two loops of the bow, springing apart on the snare. The tail tips
    # tremble on the hats, the bases of the loops follow the bass.
    tug = np.exp(-v["tug"]/.55)
    centre = .25+.51*bass+.56*tug
    loop = abs(4-u-centre)
    w = (.105+.129*bass+.065*e.thump)*(.76+.24*go)
    put("print", front*(loop<w)*(.27+.46*go))
    put("mango", front*(loop<.55*w)*(.55+.45*e.thump))
    put("lime", front*(abs(loop-w-.12)<.07)*min(.95,2.3*e.air))
    # One continuous strip turns edge-on, alternating the face of the silk
    # with the printed reverse. The back copy is a shorter loose end.
    flutter = np.sin(5.2*u + side*(.57 if n//16%2 else 1.4)
                     -v["turn"]*(1 if act!=2 else side) + .85*v["lane"] + .78*v["count"])
    reach = (.85+.93*go+.31*bass+.70*tug+.25*np.sin(.64*t+side))*f.knob["length"]
    reach += (.24+.35*go)*np.where(lead,1,-1)
    gather = max(0.,1-s.togo/8) if s.since>12 else 0.
    reach *= 1-.65*gather
    cut = .61+.12*(1-go)-.11*burst
    hem = (u<reach)*(u>.81)*(abs(flutter)>cut)*front
    if age<12:
        hem &= (u>.22+1.25*burst)
    if intro and not burst:
        hem &= lead
    fold = (flutter>0)^lead
    silk = (.46+.28*go+.11*tug)*(1-.23*h.shine)
    put("palm", hem*fold*silk)
    put("mango", hem*~fold*silk)
    put("lime", hem*(abs(flutter)>.92)*silk*.48)
    echo = v["rear"]*(u<reach*.81)*(flutter>.77)*(burst>0 or act==2)
    put("palm", echo*(.17+.32*go))
    # Bass draws the ribbon tight along the side rails, with little gaps
    # between the printed letters. Snare rips a bright seam down both tails.
    printline = deep*(abs(z)<.16+.34*bass)*(np.cos(12*z+side*2+v["turn"])>.05)
    put("palm", printline*go*(.34+.4*bass))
    seam = abs(u-.54-3.2*v["tug"])
    put("lime", front*(seam<.235)*(.22+.48*go)*max(0.,1.3-v["tug"]))
    rgb *= s.light*(1-.78*gather)
    # Distance along the signed ribbon. A knot has a pale binding flanked
    # by two shoulders. Released knots accelerate, then rebound off the sill.
    signed = side*u
    for j in range(3):
        a = max(0.,age-.39*j)
        direction = (1 if j==2 or (j==1 and n//8%2) else -1)
        pos = (j-1)*.61 + .08*np.sin(t*.6+j)*(.5+1-go)
        if age<12:
            arc = min(1.,a/2.25)
            flight = (.17+.34*abs(j-1))+(3.64-.34*abs(j-1))*arc**1.63
            if a>2.25:
                flight = 3.81-(2.8-.35*j)*abs(np.sin((a-2.25)*(.82+.11*j)))
            pos += burst*(direction*flight-pos)
        elif go>.5 and s.togo>8:
            if act in (1,3) and j!=1:
                pos *= 2.45+1.52*np.sin(.75*t+j*.4)
            elif act==2:
                pos += .98*np.sin(.53*t)
        hit = v["hit"][j]
        gap = abs(signed-pos)
        width = .09+.058*hit+.032*burst
        if burst:
            tail = (pos-signed)*direction*(1 if a<2.25 or np.sin(2*(a-2.25)*(.82+.11*j))<0 else -1)
            stream = (tail>width)*(tail<1.29*f.knob["length"])*(abs(flutter)>.41)
            put(("palm","print","mango")[j], stream*(front|v["rear"])*burst*(.36+.34*front))
        light = s.hero_light*(1-.52*gather)
        put("mango" if j!=1 else "palm", front*(gap<width*1.54)*(.58+.27*hit)*light)
        put("wish", front*(gap<width)*(.34+.68*hit+.28*burst)*light)
    # Keep the whites local to the knot, with headroom for the guitar attack.
    np.minimum(rgb, .84, out=rgb)
    rgb[:,1] *= .82
    rgb *= min(1.,.26+3*f.energy)
