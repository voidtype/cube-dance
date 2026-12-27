"""A cathedral clock. Each cry opens two enamel doors and a pair of gilt
automata glides out, raises a trumpet and bows back in. A pendulum swings
under the doors. Kick drops the weights, bass opens rose windows in the
joints, snare fans the pipes apart. At the hour the angels fly up both
sides of the arch. The second peal is a canon, the third turns inside out."""
import numpy as np
from cube_dance.songkit import Score, Place, Hero

API = 1
SONG = {"title": "ANGEL VOICES", "artist": "Virtual Self", "bpm": 166.0, "seconds": 392}
SWATCHES = {"gold": "#ff8505", "leaf": "#ffdf65", "glass": "#4812ce",
            "rose": "#ec1565", "ice": "#7baaff", "ivory": "#fff5f0"}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.3).T
    axis = np.argmin(abs(cube.xyz), axis=1)
    # Fold the two halves of a clock together. Zero is noon, two is six.
    front = (axis != 2) & (z>0)
    face = np.flatnonzero(front)
    clock = np.where(axis==1, 1-y*.5, np.where(y>0, abs(x)*.5, 2-abs(x)*.5))
    roof = np.flatnonzero((axis!=1) & (y>0))
    foot = np.flatnonzero((axis!=1) & (y<0))
    u = np.where(axis==2, z, x)
    columns = np.flatnonzero(axis==1)
    glass = np.flatnonzero(g.arm<.46)
    return dict(score=Score(), hero=Hero("voice", 400, 1110),
                face=face, arc=clock[face], sign=np.sign(x[face]), filigree=g.lane[face].astype(np.float32),
                roof=roof, door=abs(u[roof])*.5, nearest=front[roof], slat=g.lane[roof].astype(np.float32),
                foot=foot, floor=u[foot], near=front[foot], rail=g.lane[foot]<.26, fret=np.cos(u[foot]*23.56),
                columns=columns, down=(1-y[columns])*.5, hand=np.sign(x[columns]),
                cord=g.lane[columns].astype(np.float32), fore=z[columns]>0,
                glass=glass, radius=g.arm[glass], pane=cube.diagonals[glass], side=g.near[glass],
                t=0., tick=0, k=9., sn=9., song=9., gates=0., pitch=.5, sidebeat=1, count=0)


def put(rgb, idx, col, weight):
    lit = np.flatnonzero(weight>.005)
    if not lit.size:
        return
    pixels, strength = idx[lit], weight[lit].astype(np.float32)
    for k in range(3):
        rgb[pixels, k] += col[k]*strength


def band(x, width):
    return np.clip(1.15-86*(abs(x)-width), 0, 1)


def render(f, rgb):
    a, c = f.state, f.colour
    h = a["hero"]
    s = a["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        a.update(t=0., tick=0, k=9., sn=9., song=9., gates=0., count=0)
    if s.drop:
        a["t"], a["tick"] = 0., e.beats
    a["t"] += db
    a["song"] += db
    if h.note:
        a.update(song=0., pitch=h.pitch, count=a["count"]+1)
    if e.kick or s.drop:
        a["sidebeat"] *= -1
        a["k"] = 0.
    else:
        a["k"] += db
    a["sn"] = 0. if e.snap and a["sn"]>.98 else a["sn"]+db
    t, syllable = a["t"], a["song"]
    block = (e.beats-a["tick"])//8
    act = (s.scene+s.drops)%4
    alive = min(1., 4.2*f.energy)
    toll = min(1., max(0., (12-s.since)/4))
    opening = min(1., s.opened/24) if not s.drops else 1.
    go = max(toll, s.drive)*(.44+.56*opening)
    flight = max(toll, min(1., max(0., (s.storm-.41)*2.6)))
    direction = 1 if block%4<2 else -1
    # The two leaves part and the angels come forward through the opening.
    want = max(flight, h.shine, min(1., max(0., 2.-syllable)), e.lift)
    a["gates"] += (want-a["gates"])*(1-np.exp(-db/(.13 if want>a["gates"] else .75)))
    gap = .034+.266*a["gates"]
    i, door, slat = a["roof"], a["door"], a["slat"]
    bevel = door-gap-.036*slat
    rib = np.clip((np.cos(door*80)-.04)*5, 0, 1)
    visible = a["nearest"] | (slat < .16+.52*flight)
    panel = visible * band(bevel-.050,.035) * (.34+.66*rib)
    put(rgb, i, c["glass"], panel*(.44+.42*a["nearest"]+.21*toll))
    put(rgb, i, c["ice"], visible*band(bevel,.014)*(.38+.49*a["nearest"]+.36*toll))
    # A fanned bank of organ pipes over each door. A crack moves the
    # banks out from the centre, alternating inversion by phrase.
    reed = door if block%2 else .5-door
    fan = band(reed-.55*a["sn"]+.11*slat,.066)
    put(rgb, i, c["rose"], fan*go*(a["nearest"] | (slat>.63))*(.48+.47*a["nearest"]))
    # Pendulum and escapement. The foot of the front arch marks half time.
    i, x = a["foot"], a["floor"]
    swing = .67*np.sin(np.pi*t*(.5 if go>.50 else .25))
    tooth = (a["fret"]>.18) & (abs(x)<.82)
    put(rgb, i, c["glass"], tooth*(.21+.44*go)*a["near"]*opening)
    bob = band(x-swing,.11+.08*e.rumble)
    put(rgb, i, c["gold"], bob*(.79*a["near"]+.34*a["rail"]))
    if act in (1, 3) or flight>.55:
        put(rgb, i, c["rose"], band(x+swing,.127)*a["near"]*go*.65)
    # Bass opens four coloured windows on the facade. The alternating
    # tracery has a dark hole at the centre, like a cut gem.
    i, r, corner = a["glass"], a["radius"], a["side"]
    chosen = ((corner//2 + corner//4 + block//2)%2==0)
    size = .105+.24*e.rumble+.085*toll
    pane = np.clip((size-r)*25, 0, 1)*(a["pane"] | (r>.22))
    put(rgb, i, c["rose"], pane*go*(.77*chosen+.39*toll)*(corner%2))
    put(rgb, i, c["glass"], pane*(.28+.47*go)*(~chosen & (corner%2==1))*toll)
    # Two counterweights drop and lift on actual kick hits. Strips within
    # the same post move in opposition, like the two strands of a pulley.
    i, y, cord = a["columns"], a["down"], a["cord"]
    heavy = a["hand"] == a["sidebeat"]*direction
    travel = np.where(heavy ^ (cord<.34), y, 1-y)
    weight = band(travel-.13-.95*min(1.05, a["k"])**1.6,.128)
    put(rgb, i, c["ice"], weight*go*(.43+.56*a["fore"])*(a["fore"] | (cord<.44)))
    chimes = np.cos(31.4*y-2.3*e.rumble+cord)
    put(rgb, i, c["glass"], (chimes>.65)*(.30+.45*go)*a["fore"]*(cord>.23)*opening)
    if toll:
        put(rgb, i, c["ice"], (chimes>.76)*.62*toll)
    dim = min(1., .27+.085*s.togo)
    rgb *= alive*dim*s.light*(1-.24*h.shine)*(1+.33*toll)
    # The gilded head, folded wing and bright bell of a trumpet are read
    # in silhouette against a reserved black interval on the clock face.
    i, arc, sign = a["face"], a["arc"], a["sign"]
    reach = .10+.119*a["pitch"]
    salute = np.clip(1.55-syllable, 0, 1)*np.clip(.22+syllable*3.5, 0, 1)
    bow = .064*np.sin(np.pi*min(1.,syllable))**2
    home = reach*salute + bow + .043*a["gates"]
    unison = a["filigree"]*.045
    delay = .56*(sign<0) if s.drops==2 else .0
    time = t*(.25 if act!=3 else .375) + delay
    if s.drops>=3:
        time = .5-time
    wing = .5-.5*np.cos(np.pi*(time+.68))
    path = .11 + 1.76*wing
    place = home*(1-flight) + path*flight
    dist = arc-place
    spread = .028 + .024*flight + .014*h.level
    head = band(dist,spread)
    feathers = band(dist+.087+unison,.016)*(.49+.36*h.shine)
    horn = band(dist-.092-.03*salute,.013)*max(h.shine,.72*salute)
    bright = alive*s.hero_light*(.34+.66*dim)
    shade = band(dist,.144)
    dark = np.flatnonzero(shade>0)
    rgb[i[dark]] *= (1-.98*shade[dark,None])
    put(rgb, i, c["gold"], (head+feathers)*bright)
    put(rgb, i, c["leaf"], head*(.42+.66*h.level)*bright)
    put(rgb, i, c["ivory"], horn*bright)
    if flight>.14:
        answer = band(arc-2+path,.045)
        put(rgb, i, c["gold"], answer*bright*flight)
        put(rgb, i, c["leaf"], band(arc-2+path+.105,.017)*bright*flight*.85)
