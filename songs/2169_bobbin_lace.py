"""Black pillow lace. Each short chord trades two turned ivory bobbins on
the front posts, leaving the last crossing caught in brass. Kick tugs the
hanging threads, clap drives in opposite pins, bass gathers the scallops.
Loose long threads in the break draw tight until the pins pull out and the
lace pops upright in a stiff white ruff. Next time a second hem rises to meet it.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "08 D.I.M.H.", "artist": "", "bpm": 128.0, "seconds": 345}
SWATCHES = {"ivory": "#ffe7ba", "brass": "#ff9205", "flax": "#aa6022",
            "frost": "#dfffff", "silk": "#47a7b4"}
KNOBS = {"twist": Knob(1, .35, 1.45), "scallop": Knob(1, .55, 1.4)}
PADS = {"cross": Pad("fire","ivory"), "unpin": Pad("fire","frost")}


def setup(cube):
    x,y,z = cube.xyz.T
    p = np.flatnonzero(cube.posts)
    r = np.flatnonzero(cube.rails)
    j = np.flatnonzero(cube.corners)
    return dict(hero=Hero("stab",320,1570), score=Score(), p=p, r=r, j=j,
                high=y[p], side=np.sign(x[p]), front=z[p]>0,
                spool=np.where(abs(x[p])>1.15,1.,-1.).astype('f'),
                u=np.where(abs(x[r])<1.,x[r],z[r]), top=y[r]>0,
                rail=np.where(z[r]>1,1.,np.where(z[r]<-1,.06,.45)).astype('f'),
                cord=np.where(abs(y[r])>1.15,1.,-1.).astype('f'),
                cross=cube.diagonals[j], cap=y[j]>0, near=z[j]>0,
                bias=(x[j]*y[j]>0), rim=(abs(z[j])>1.25)|(abs(x[j])>1.25),
                time=0., beat=0, pick=0, angle=0., snap=9., kick=9., pin=0,
                age=99., count=0, chord=9., force=0., fast=0., slow=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(time=0., beat=0, pick=0, angle=0., snap=9., kick=9., pin=0,
                 age=99., chord=9., force=0., fast=0., slow=0., hero=Hero("stab",320,1570))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    v["time"] += db
    t = v["time"]
    # No phrase marks. Listen for a sustained change of weight above the last two bars.
    wave = f.audio.wave
    level = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else f.energy
    v["fast"] += (level-v["fast"])*(1-np.exp(-db/.62))
    v["slow"] += (level-v["slow"])*(1-np.exp(-db/7))
    v["age"] += db
    release = t>19 and v["fast"]>max(.045,1.42*v["slow"]) and e.drive>.65
    if (v["age"]>28 and (release or s.drop or e.drop)) or f.pad["unpin"].pressed:
        v.update(age=0., count=v["count"]+1, beat=0)
    elif e.beat:
        v["beat"] += 1
    age,n = v["age"],v["beat"]
    v["kick"] = 0. if e.kick else v["kick"]+db
    v["snap"] = 0. if e.snap else v["snap"]+db
    if e.snap:
        v["pin"] ^= 1
    if h.note or f.pad["cross"].pressed:
        v["pick"] += 1
        v["chord"] = 0.
    v["chord"] += db
    v["angle"] += (v["pick"]-v["angle"])*(1-np.exp(-db/.23))
    v["force"] += (e.rumble-v["force"])*(1-np.exp(-db/.17))
    bass = v["force"]
    ruff = min(1.,max(0.,(16-age)/6))
    weight = min(1.,.13+4.7*v["fast"])
    go = max(ruff,s.drive*weight)
    live = min(1.,.08+3*f.energy)
    act = (n//32+v["count"])%3
    back = n//8%2
    double = v["count"]%2==0 and v["count"]>0
    tug = np.exp(-v["kick"]/.38)
    click = np.exp(-v["snap"]/.42)
    strike = max(.5*h.level,np.exp(-v["chord"]/.43))
    gather = min(1.,max(0.,(v["fast"]-v["slow"])*8)+.36*h.held)
    # Each chord is a half turn. The outside spindle is visible as it
    # passes over the inside one. The kick hauls both strings upwards.
    p,side,lane = v["p"],v["side"],v["spool"]
    twist = np.cos(np.pi*v["angle"] + (.6 if act==1 else 0)*side)
    span = (.46-.23*gather)*f.knob["twist"]
    swing = np.sin(.49*t+side*(1.2 if back else 0))
    middle = -.17+.23*swing+.39*tug*go+.11*np.sin(.18*t)
    high = np.clip(middle+span*lane*twist*(side if act!=2 else 1),-.84,.84)
    d = v["high"]-high
    near = np.where(v["front"],1.,.035+.065*go+.22*ruff)
    end = (abs(d)<.15+.055*strike) | (abs(d-.235)<.033)
    thread = (d>.26) & (lane==(1 if back else -1))
    posts = (thread*near*(.52+.24*go)*(1-.65*ruff))[:,None]*c["flax"]
    posts += ((abs(d+.23)<.043)*near*(.45+.42*go))[:,None]*c["brass"]
    if ruff:
        # A concertina opens downward from the top beam. A second one folds up.
        down = 1-v["high"]
        depth = min(1.,age*1.6)*(.93+.44*bass+.32*tug)
        folds = np.minimum(down,2-down) if double else down
        lace = (folds<depth)&(np.cos(folds*15+lane*1.3)>.03)
        posts += (lace*near*ruff*.77)[:,None]*c["frost"]

    rgb[p] = posts

    # Black holes punched between pairs of scallops, finer on the return row.
    r,u = v["r"],v["u"]
    row = np.where(v["top"],1.,-1.)
    loops = (2.,3.,2.5)[act] + .5*(n//16%2)
    arc = (abs(u) if back else u)*loops + v["cord"]*(.11+.13*bass)
    arc += row*(.28*np.sin(.48*t)+.25*v["angle"])+.27*click
    eye = abs(arc-np.rint(arc))
    width = (.115+.064*bass+.087*ruff)*f.knob["scallop"]
    hem = np.where(v["top"],1.,.12+.61*go)
    power = v["rail"]*hem*np.where((v['rail']>.8)|(v['cord']>0),1.,.14+.64*ruff)
    thread = (eye<width)*power
    rails = thread[:,None]*(c["silk"]*(.42+.45*go)*(1-ruff)+c["frost"]*.89*ruff)
    head = (abs(eye-.37)<.035+.061*click)*power
    rails += (head*(.65+.15*go)*(1-ruff))[:,None]*c["brass"]
    if ruff:
        rails += ((eye>.407)*power*ruff)[:,None]*c["silk"]
    rgb[r] = rails
    # Clap sets either diagonal in the pillow. Hats catch on exposed pin heads.
    j = v["j"]
    pair = v["bias"]==v["pin"]
    scale = np.where(v["near"],1.,.05+.11*go+.23*ruff)
    pins = v["cross"] & (pair | ((click>.52) & v["cap"] & v["near"]))
    corners = (pins*scale*(.41+.52*click+.14*bass)*(1-ruff))[:,None]*c["brass"]
    edge = v["rim"] & ~v["cross"] & (pair ^ v["near"]) & (v["cap"] == bool(back))
    corners += (edge*scale*(.28+.39*go+.25*e.air)*(1-ruff))[:,None]*c["silk"]
    if ruff:
        openwork = (v["cross"] | (pair & v["rim"])) & (v["cap"] | double)
        corners += (openwork*scale*ruff*.88)[:,None]*c["frost"]
    rgb[j] = corners
    rgb *= live*s.light*(.57+.43*max(go,weight))*(1-.19*strike)
    rgb[p] += (end*near*live*(.54+.72*strike)*s.hero_light)[:,None]*c["ivory"]
