"""Stronger & Stronger. Dried peas drink from the bottom of a glass jar. Each
vocal attack pops one out of the heap and higher notes throw it higher. The
kick rattles the heap, the sub inflates it and the snare cracks the glass.
On the drop the two sides unzip and the peas tumble over the lip. Turn the
jar upside down for the second spill, then bounce them between lid and base."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Stronger & Stronger", "artist": "KG", "bpm": 175.0, "seconds": 364}
SWATCHES = {"split": "#cbed16", "pea": "#51df05", "skin": "#009341",
            "glass": "#19cdc7", "glint": "#ceffed"}
KNOBS = {"soak": Knob(1.,.56,1.36), "bounce": Knob(1.,.45,1.45)}
PADS = {"pop": Pad("fire","split"), "tip": Pad("toggle","glass")}


def setup(cube):
    x,y,z = cube.xyz.T
    # Length up each curved half of the jar, starting at the middle of
    # the base. The inside and outside surfaces see slightly different arcs.
    u = (np.arctan2(y,abs(x))/np.pi+.5)*4
    face = np.flatnonzero((abs(z)>.97) & (abs(x)+abs(y)>0.99))
    sides = np.flatnonzero((abs(z)<.999) & cube.rails)
    return dict(hero=Hero("voice",345,1285), score=Score(), face=face, sides=sides,
                u=u[face].astype(np.float32), side=np.sign(x[face]), near=z[face]>0,
                rim=cube.diagonals[face], depth=z[sides], top=y[sides]>0,
                bank=np.sign(x[sides]),
                clock=0., age=0., start=0, kick=9., crack=9., bass=0., flip=1,
                hops=[], rolled=0., turn=1, count=0, pressure=0.)


def paint(rgb, idx, tone, amount):
    j = np.flatnonzero(amount>.015)
    if j.size:
        v = amount[j].astype(np.float32)
        p = idx[j]
        for ch in range(3):
            rgb[p,ch] += v*tone[ch]


def render(f, rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(clock=0.,age=0.,start=0,kick=9.,crack=9.,hops=[],rolled=0.,turn=1,
                 pressure=0.,count=0,hero=Hero("voice",345,1285))
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        a.update(start=e.beats,count=s.drops,rolled=0.,hops=[])
        if f.track and f.track.phrase and f.track.elapsed is not None:
            a["count"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                             for k,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.1) or s.drops
    a["clock"] += b
    t,n = a["clock"],e.beats-a["start"]
    act = (s.scene+max(0,a["count"]-1))%4
    loose = np.clip((12-s.since)/4,0,1)
    go = max(s.drive,loose)
    spill = max(loose,s.storm*go) if s.drops else 0.
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    a["crack"] = 0. if e.snap else a["crack"]+b
    if e.snap:
        a["flip"] *= -1
    k,q = a["kick"],a["crack"]
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-b/.12))
    bass = a["bass"]
    if e.beat:
        a["age"] += 1
    if s.calm>8 and s.drops:
        a["age"] = min(a["age"],s.calm)
    pressure = min(1.,.18+.13*int(a["age"]//16)+.26*bass)
    a["pressure"] += (pressure-a["pressure"])*(1-np.exp(-b/2))
    swell = max(a["pressure"],loose)
    tipped = bool(a["count"] and a["count"]%2==0) ^ f.pad["tip"].active
    u = 4-a["u"] if tipped else a["u"]
    side,near,i = a["side"],a["near"],a["face"]
    # The peas lift off the bottom as one mass, then separate in flight.
    thud = max(0.,1-abs(k-.36)/.36)**.65*f.knob["bounce"]
    push = .38*thud*(.4+.6*go)
    way = 1-2*(n//8%2)
    shear = .10*np.sin(t*.62)+.35*a["flip"]*np.exp(-q/.48)
    bed = 1.04+1.69*swell+.55*bass+push+side*shear
    fill = np.clip((bed-u)*5+.6,0,1)
    # Across the lip the two streams go into counter-rotation. Change
    # the spacing every phrase, then fold the streams back on themselves.
    pace = (.41+.28*bass+.53*thud)*spill
    a["rolled"] += b*pace*(-1 if n//16%2 else 1)
    roll = a["rolled"]
    if act==0:
        drift = roll*np.where(side==way,1.,.55)
    elif act==1:
        drift = side*roll
    elif act==2:
        drift = abs((roll+2)%4-2)*np.where(side>0,1.,-1.)
    else:
        drift = roll+.34*np.sin(3*u-side*t*2)
    spacing = (.60,.79,.91,.66)[act] if spill>.44 else .48
    turn = (u-push-side*shear*.45-drift+np.where(near,0.,.25))/spacing
    pea = np.rint(turn)
    d = turn-pea
    # Each pea has a dark crease and a little yellow crescent on the
    # shoulder. Roll the crease round as the pea goes by.
    size = (.116+.062*swell+.056*bass+.015*spill+.026*loose)*f.knob["soak"]
    size = np.minimum(.44,size*(1+.14*np.cos(pea*4.3+side)))
    skin = np.clip((size-abs(d))*31+.5,0,1)
    crease = .52*size*np.sin(pea*5.7+2.9*roll+.35*t)
    body = skin*(1-.81*(abs(d-crease)<.032))
    rim = (d<-.23*size)*skin
    # Before release there is just one heap. A receding copy in the
    # far glass is visible in the heavier passages.
    weight = np.where(near,1.,.04+(.34*go+.15*loose)*((side==way) | (u<.85)))
    wet = np.maximum(fill,spill)
    damp = (.50+.32*go+.16*loose)*wet*weight
    paint(rgb,i,c["split"] if not s.drops else c["pea"],body*damp)
    paint(rgb,i,c["split"],rim*damp*.57)
    paint(rgb,i,c["skin"],(1-skin)*(abs(d)<size+.033)*wet*weight*.54)
    # Two waterlines rise at different rates. The slash in the glass
    # races away from the line on a snare and opens fully on the drop.
    line = abs(u-bed)
    paint(rgb,i,c["glass"],np.clip((.135-line)*22,0,1)*weight*(1-.85*spill))
    crack = abs(u-(.18+q*3.7))
    mark = (crack<.34)*(side==a["flip"])*near
    paint(rgb,i,c["glint"],mark*(.31+.43*go))
    if loose:
        split = abs(u-4*min(1,s.since/2.7))
        paint(rgb,i,c["glint"],(split<.29)*loose*weight)
        paint(rgb,i,c["glass"],a["rim"]*loose*near*(.57+.31*e.air))
    j,z = a["sides"],a["depth"]
    high = a["top"] ^ tipped
    # Under the floor the kick knocks a row of peas out toward the crowd.
    # Above it, chips of glass fly away from the cracked side.
    along = z-.38*np.sin(.66*t)-1.28*min(1,k)
    seed = abs(np.cos(5.7*along))<.24+.28*bass
    paint(rgb,j,c["pea"],(~high)*seed*(.45+.39*go+.25*e.thump))
    chip = abs(z-1+2.35*q)
    paint(rgb,j,c["glass"],high*(chip<.41)*(a["bank"]==a["flip"])*(.56+.42*go))
    if spill>.15:
        bead = np.sin(5.6*z+roll*5*way)
        paint(rgb,j,c["split"],high*(bead>.62-.16*loose)*spill*(.5+.45*loose))
    rgb *= s.light*(.16+.84*np.clip(s.togo/8,0,1))*(1-.22*h.level)
    # The singer dislodges a single big pea. A springy second bounce
    # follows the first, and the next syllable answers on the other side.
    if h.note or f.pad["pop"].pressed:
        a["turn"] *= -1
        a["hops"] = a["hops"][-2:]+[[0.,a["turn"],h.pitch]]
    for hop in a["hops"]:
        age,wall,pitch = hop
        hop[0] += b
        flight = age/(1.45+.75*pitch)
        if flight>1.55:
            continue
        peak = min(3.67,(2.+1.83*pitch)*f.knob["bounce"])
        if flight>1:
            flight,peak = (flight-1)/.55,peak*.3
        pos = .25+4*flight*(1-flight)*peak
        r = u-pos
        visible = near & (side==wall) & (abs(r)<.22+.07*h.level)
        gap = near & (side==wall) & (abs(r)<.37+.08*h.level)
        rgb[i[gap]] *= .17
        power = max(0.,1-.26*age)*s.hero_light
        paint(rgb,i,c["split"],visible*power*1.07)
        paint(rgb,i,c["glint"],visible*(r>.04)*(r<.14)*power)
    a["hops"] = [p for p in a["hops"] if p[0]<3.5]
    rgb *= min(1.,.19+3.6*f.energy)
