"""Under ultraviolet light two lime vocal folds squeeze a black slit into the
front posts. A sustained vowel holds them closed. The TZ sprays violet through
the ceiling. Three sacs fill between kicks, emptied by a bucking diaphragm.
On the first drop the folds evert. A second throat answers from below on the
next, and the two trade the short and long syllables in the last two beats.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Untz Untz (Extended Mix)", "artist": "Dimitri Vegas, Like Mike, Vini Vici, Liquid Soul", "bpm": 138.0, "seconds": 326}
SWATCHES = {"fold": "#55ff05", "root": "#008b39", "uv": "#7100ff",
            "saliva": "#cb94ff", "vowel": "#e5ff72"}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    j = np.flatnonzero(g.post)
    # Make each membrane convex across the four strips of a post.
    bulge = (abs(x[j])-.905)*.85 + (abs(z[j])-.905)*.45
    air = []
    for top in (False,True):
        i = np.flatnonzero(cube.rails & (cube.top==top))
        u = np.minimum(abs(x[i]),abs(z[i]))/.805
        air.append((i,u, z[i]>.80, x[i]>0, g.grain[i]))
    l = np.flatnonzero(g.corner)
    return dict(score=Score(), hero=Hero("lead",295,470),
                cords=(j,y[j],x[j]>0,z[j]>0,bulge),
                air=air, lacing=(l,cube.diagonals[l],x[l]>0,y[l]>0,z[l]>0),
                at=0, age=0., kick=9., snap=9., hiss=9., last=0.,
                side=False, note=0., pitch=.45, vowel=.0)


def cut(d,w):
    return np.clip(1+(w-abs(d))*44,0,1)


def paint(rgb,i,tone,mask):
    for channel in range(3):
        rgb[i,channel] += tone[channel]*mask


def render(f,rgb):
    v,c = f.state, f.colour
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    if f.discontinuity:
        v.update(at=0,age=0.,kick=9.,snap=9.,hiss=9.,last=0.,note=0.,vowel=0.)
    if s.drop:
        v.update(at=e.beats, age=0., kick=0., side=False)
    v["age"] += db
    n,p = e.beats-v["at"],f.audio.beat
    block, slot = n//8,n%8
    pair = s.drops>=2
    reply = (block//2+s.scene)%2
    t = v["age"]
    rush = np.clip((12-s.since)/4,0.,1.)
    go = max(s.drive,rush)
    bass = min(1.,e.rumble*1.5)
    v["kick"] = 0. if e.kick else v["kick"]+db
    v["snap"] = 0. if e.snap else v["snap"]+db
    v["hiss"] += db
    if (e.air>v["last"]+.045 or e.snap) and v["hiss"]>.22:
        v["hiss"] = 0.
    v["last"] = e.air
    if h.note:
        v.update(side=not v["side"],pitch=h.pitch,note=1.)
    v["note"] *= np.exp(-db/.42)
    v["vowel"] += (max(h.level,v["note"])-v["vowel"])*(1-np.exp(-db/.12))
    # One silent intake, five short vowels, then two drawn-out calls.
    # Longer replies in the second chorus begin a sixteenth after the kick.
    long = slot>=6
    accent = max(0.,1-abs(p-(.32 if pair or long else .63))*(2.1 if long else 3.6))
    speech = min(1.,v["vowel"]+.4*accent*e.voice) if slot or pair else v["vowel"]*.48
    k = min(1., v["kick"]*1.7)
    phase = (t*.25 if s.scene%2 else t*.125)*np.pi
    j,y,right,front,bulge = v["cords"]
    hand = right==v["side"]
    offset = (.29*np.sin(phase)*(1-go) + (v["pitch"]-.5)*.48*speech)
    shear = (.18 if block%2 else .03)*np.where(right,1.,-1.)*np.sin(phase*2)
    q = abs(y-offset-shear)
    # The two leaves close around a dark seam, then turn inside out.
    close = .48-.36*speech-.11*go*(1-k)
    if s.drops and s.storm>.58:
        close = .11+.41*speech+.105*(1-k)
    if pair and reply:
        close = np.where(hand,close,.63-close)
    gap = q - close - bulge
    size = .083+.043*go+.041*speech+.038*rush
    rear = np.where(front,1.,(.31+.21*rush)*go*(.14+.86*hand))
    membrane = cut(gap,size)*rear
    paint(rgb,j,c["root"],membrane*.84)
    paint(rgb,j,c["fold"],membrane*(.25+.52*speech+.20*go)*(.64+.36*hand))
    # A violet diaphragm bows across the lower posts and bottom edge.
    lung = -y if pair and reply else y
    breath = np.clip((lung+.88)*9,0,1)*np.clip((-.68-lung+.48*(1-k)**2)*12,0,1)
    paint(rgb,j,c["uv"],breath*(1-membrane)*go*rear)
    i,u,front,right,grain = v["air"][0]
    pulse = cut(u-.07-.84*k,.118+.059*rush)*go
    lungs = front | (right==bool(block%2))
    paint(rgb,i,c["uv"],pulse*(.49+.51*front)*lungs)
    # Three separate cells inflate on successive sixteenths. Every other
    # eight reverses their order. The last cell takes the heavy low accent.
    cell = np.minimum((u*3).astype(int),2)
    fill = 2-cell if block%2 else cell
    pressure = np.clip((p*4-.73-fill)*5,0,1)*bass
    sac = cut(3*u-cell-.5,.249)*pressure*lungs
    paint(rgb,i,c["fold"],sac*go*(.44+.44*front))
    # A clap rips the crossed ligaments away from the square rings.
    i,cross,right,high,front = v["lacing"]
    clap = np.exp(-v["snap"]*3.3)
    active = (high ^ right ^ bool(reply)) if not rush else high
    paint(rgb,i,c["uv"],active*(cross==(n%2))*go*(front | high)*(.61+.39*front))
    paint(rgb,i,c["saliva"],clap*(cross ^ high)*front*go)
    rgb *= s.light*(1-.23*speech)
    # On the narrow front lip the vowel always wins over the rhythm.
    paint(rgb,j,c["vowel"],cut(gap+size*.65,.048+.037*v["note"])*rear*
          (.32+.68*hand)*(.27+.88*speech)*s.hero_light)
    # Let the hiss escape, as specks with a hard travelling rim.
    off = max(0.,1-abs(p-.55)*5.2)*min(1.,e.air*3.8)
    for top in (True, False):
        if not top and not pair:
            continue
        i,u,front,right,grain = v["air"][int(top)]
        a = v["hiss"] if top else v["hiss"]-.18
        if not top:
            u = 1-u
        edge = u-.03-1.87*a
        mist = (edge<0)*(edge>-.47)*(grain>.22-.63*edge)
        strong = np.where(front,1.,.54*(right==v["side"]))
        strength = strong*(.53+.47*(right==v["side"]))*s.hero_light
        paint(rgb,i,c["uv"],mist*strength)
        paint(rgb,i,c["saliva"],cut(edge,.105)*strength*(.51+.43*go))
        if top:
            paint(rgb,i,c["fold"],cut(u-.72+.45*off,.145)*off*strength)
    rgb *= min(1.,3.5*f.energy)*(.30+.70*np.clip(s.togo/9,0,1))*(1+.28*rush)
