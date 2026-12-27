"""Keep on Rising. A plait of honey rope sleeps in a brick-red basket. Each
syllable hauls up a little more, then it buckles back into the weave.
On the drop the rope stands bolt upright and three turquoise climbers
scramble out of sight. The next trick splits the rope in two, tying
and untying an arch above the crowd as the two teams race."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Ian Carey - Keep on Rising - 05 - Keep on Rising (vocal mix)",
        "artist": "", "bpm": 128.0, "seconds": 414}
SWATCHES = {"brick": "#ed3010", "honey": "#ff970a", "silk": "#ffedaa",
            "turban": "#00ffcf", "knot": "#05a4a4"}
KNOBS = {"twist": Knob(1., .4, 2.), "reach": Knob(1., .45, 1.45)}
PADS = {"climb": Pad("fire", "turban"), "levitate": Pad("hold", "silk")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    u = np.where(abs(x) < abs(z), x*np.sign(z), -z*np.sign(x))
    # Opposing strips carry opposite strands of the plait.
    return dict(score=Score(), hero=Hero("voice", 305, 1070),
                base=np.flatnonzero(cube.rails & (y < 0)),
                crown=np.flatnonzero(cube.rails & (y > 0)),
                legs=np.flatnonzero(cube.posts), ends=np.flatnonzero(cube.corners),
                x=x, y=y, z=z, u=u, cross=cube.diagonals,
                strand=((abs(x)+abs(z))>1.85).astype(np.float32),
                reed=(abs(y)>.92).astype(np.float32),
                t=0., feed=0., want=.18, top=.15, note=9., tilt=1,
                kick=9., snap=9., climb=99., trick=0, start=0, low=0., side=1)


def dye(rgb, i, tone, a):
    j = np.flatnonzero(a > .008)
    rgb[i[j]] += a[j,None]*tone


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",305,1070), t=0., want=.18, top=.15, note=9.,
                 start=0, trick=0, kick=9., snap=9., climb=99., low=0., feed=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, top=1., want=1., side=1, feed=0., trick=s.drops)
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            v["trick"] = max(s.drops, sum(p.kind=="chorus" and (not j or phrases[j-1].kind!="chorus")
                                           for j,p in enumerate(phrases) if p.time <= (f.track.elapsed or 0)+s.span*.3))
    n = e.beats-v["start"]
    act = (s.scene + max(0,v["trick"]-1))%4
    if e.beat and n%8 == 0:
        v["side"] *= -1
    launch = max(0.,min(1.,(10-s.since)/2))
    go = max(launch,s.drive)
    high = max(launch, s.storm*go if s.drops else 0., float(f.pad["levitate"].held))
    second = v["trick"] >= 2
    if s.drop or f.pad["climb"].pressed or (e.beat and n%16 == 0 and high>.56):
        v["climb"] = 0.
    else:
        v["climb"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["tilt"] *= -1
    v["t"] += b
    t = v["t"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.17))
    low = v["low"]
    v["feed"] += b*(.09+.66*low+.34*go)*f.knob["twist"]
    v["note"] += b
    if h.note:
        v["want"] = min(1.,v["want"]+.18+.18*h.pitch)
        v["note"] = 0.
    elif v["note"] > .42:
        v["want"] = max(.12,v["want"]-b*(.09 if h.on else .46))
    pull = np.exp(-v["note"]/.38)
    target = max(high, min(.94,(v["want"]+.09*np.sin(t*1.7))*f.knob["reach"]))
    v["top"] += (target-v["top"])*(1-np.exp(-b/(.14 if target>v["top"] else .42)))
    x,y,z = v["x"],v["y"],v["z"]
    # The basket unwinds from its centre on the kick. Bass pushes
    # the red weft wider between the lengths of golden cord.
    i = v["base"]
    d = v["u"][i]
    cloth = d*(3 if n//16%2 else 2)+.48*v["reed"][i]-v["feed"]
    a = np.abs(cloth-np.rint(cloth))
    front = np.where(z[i]>.74,1.,np.where(z[i]<-.72,.06,.57))
    hem = (.26+.39*go+.19*low)*front
    dye(rgb,i,c["brick"],(a<.09+.08*low)*hem)
    dye(rgb,i,c["honey"],(a>.43)*hem*(1-.55*high))
    burst = np.abs(abs(d)-1.56*v["kick"])
    dye(rgb,i,c["honey"],np.clip((.255-burst)*18,0,1)*front*(.38+.62*go))

    # The whip flicks over the lip. In the double act it joins the
    # two tips together, with the knot hanging over centre stage.
    i = v["crown"]
    d = v["u"][i]
    tip = d*v["tilt"] if n//8%2 else abs(d)*2-.78
    whip = abs(tip+.76-2.9*v["snap"])<.35
    front = np.where(z[i]>.7,1.,np.where(z[i]<-.7,.05,.31))
    dye(rgb,i,c["brick"],whip*front*(.18+.82*go))
    curl = abs(d)>.9-high*(.32+.5*low)
    braid = np.cos(13*d+v["reed"][i]*3+5*v["feed"])
    dye(rgb,i,c["honey"],curl*(braid>.38)*front*high)
    if second or act==2:
        dye(rgb,i,c["knot"],(abs(d-.4*np.sin(t*1.5))<.16+.16*pull)*front*high)
    dye(rgb,i,c["silk"],(braid<-.78)*front*e.air*(.2+.8*go))

    i = v["ends"]
    cap = (y[i]>0)
    chosen = (x[i]*v["side"]>0) | (second & (z[i]>0))
    knots = np.where(cap, high*(.45+.55*e.crack)*chosen, .35+.55*low)
    dye(rgb,i,c["brick"],knots*(v["cross"][i] != cap)*np.where(z[i]>0,1.,.08))
    dye(rgb,i,c["honey"],knots*(v["cross"][i] == cap)*(z[i]>0)*e.thump**2)
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1-.26*pull)

    # Each post has an inside and outside strand. The loose tip
    # swings between them. Its reflection answers a little lower.
    i = v["legs"]
    u = (y[i]+1)*.5
    lead = x[i]*v["side"]>0
    near = z[i]>0
    echo = .45+.24*np.sin(t*1.1)+.27*high
    length = np.where(lead,v["top"],max(.14,v["top"]*echo))
    if second or act==3:
        length = np.maximum(length,high*(.85+.15*np.cos(t*1.7+x[i]*2)))
    length *= np.where(near,1.,.3+.63*go)
    rope = u<length
    strand = v["strand"][i]
    swing = np.sin(u*9-t*2.3+x[i])*(1-high)
    turns = u*(4+act)-v["feed"]+strand*.48+.32*swing
    thread = abs(turns-np.rint(turns))
    front = np.where(near,1.,.32*go*(x[i]*v["side"]<0))
    power = (.48+.22*go+.28*high)*front
    dye(rgb,i,c["honey"],rope*(thread<.144+.066*low)*power)
    dye(rgb,i,c["brick"],rope*(thread>.425)*power*.74)
    dye(rgb,i,c["silk"],(abs(u-length+.04)<.069+.04*pull)*front*(.38+.7*pull+.3*h.level))
    # A sung syllable runs up the taut plait. During the trick,
    # three separate climbers leave the top one after the other.
    dye(rgb,i,c["silk"],(abs(u-v["note"]*1.7)<.097)*rope*front*(.4+.53*high))
    age = v["climb"]
    if age<8:
        clock = age - (.58 if second else 0.)*(~lead)
        climb = .11+(clock+.075*np.sin(6.28*clock))/4.4
        dist = np.minimum(abs(u-climb),np.minimum(abs(u-climb+.26),abs(u-climb+.52)))
        band = (lead | second) & near
        rgb[i[band & (dist<.092)]] = 0
        dye(rgb,i,c["turban"],(dist<.057)*band*1.25)
        dye(rgb,i,c["silk"],(dist<.022)*band*.54)
    rgb *= s.hero_light*min(1.,.24+3.3*f.energy)*(1+.23*launch)
