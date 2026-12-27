"""Escape from the rind. A green crown fans open over an amber pineapple.
Hayla's syllables drive a silver knife around the rows of eyes. The clap
flicks up a leaf, bass rolls the scales, kick squeezes juice across the base.
The crown twists off and a spiral of peel pools on the floor, leaving a
stack of lemon slices. At the return they escape upwards through the crown."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Escape (feat. Hayla)", "artist": "Kx5, deadmau5, Kaskade, HAYLA",
        "bpm": 126.0, "seconds": 240}
SWATCHES = {"peel": "#ff7000", "eye": "#bd3202", "lemon": "#ffe011",
            "knife": "#fffddf", "leaf": "#62ed07"}
KNOBS = {"curl": Knob(1.,.48,1.64), "slice": Knob(1.,.6,1.48)}
PADS = {"uncork": Pad("fire","leaf"), "cut": Pad("fire","knife")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    top = np.flatnonzero(~cube.posts & (y>0))
    base = np.flatnonzero(~cube.posts & (y<0))
    body = np.flatnonzero(cube.posts)
    # Offset opposite strands of each truss to lean the two rows of scales.
    around = np.arctan2(x,z)/np.float32(2*np.pi)
    return dict(hero=Hero("voice",300,950),score=Score(),top=top,base=base,body=body,
                angle=around, x=x,z=z,height=(y[body]+.77)/1.54, crown=cube.diagonals,
                slant=1.25*(abs(x[body])-abs(z[body])),time=0.,n=0,
                spiral=0., notch=0., cut=9., tone=.5, strike=0, low=0.,
                twist=99., kick=9., clap=9., side=1, rise=False, roll=0., tilt=0.)


def dab(rgb,i,color,w):
    j = np.flatnonzero(w>.012)
    rgb[i[j]] += color*w[j,None]


def teeth(q):
    return np.abs(q-np.rint(q))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(n=0,spiral=0.,notch=0.,cut=9.,twist=99.,kick=9.,clap=9.,rise=False,low=0.,roll=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["cut"] += b
    v["twist"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.11))
    if e.snap:
        v["side"] *= -1
    if s.drop or f.pad["uncork"].pressed:
        v.update(twist=0.,n=0,roll=0.)
        if s.drop:
            v["rise"] = s.drops>1
            track = f.track
            if track and getattr(track,"phrases",None) and track.elapsed is not None:
                v["rise"] |= any(q.kind=="chorus" and q.time<track.elapsed-16*s.span
                                 for q in track.phrases)
    elif e.beat:
        v["n"] += 1
    n = v["n"]
    k,p,low = v["kick"],v["clap"],v["low"]
    age = v["twist"]
    launch = min(1.,max(0.,(11-age)/3))
    go = max(launch,s.drive)
    sliced = launch>.1 or (s.drops and s.storm>.61 and s.drive>.36)
    reverse = v["rise"]
    turn = 1-2*(n//8%2)
    offset = n//16%2
    scene = (s.scene+int(reverse))%3
    if h.note or f.pad["cut"].pressed or (h.on and v["cut"]>.32 and abs(h.pitch-v["tone"])>.16):
        v.update(cut=0.,tone=h.pitch,strike=v["strike"]+1)
        v["notch"] += .094+.064*h.pitch
    v["notch"] += b*(.018+.061*h.level+.028*go)*f.knob["curl"]
    v["spiral"] += (v["notch"]-v["spiral"])*(1-np.exp(-b/.13))
    v["roll"] += b*(.06+low*.28+.27*launch)*turn
    v["tilt"] += (turn-v["tilt"])*(1-np.exp(-b/.52))
    # Five tapered leaves and a new one on each clap. When the top comes
    # off the crown pirouettes to the right, and thins away to tips.
    j = v["top"]
    a,z = v["angle"][j],v["z"][j]
    front = np.where(z>.62,1.,.33*(z>0))
    spin = .67*(1-np.exp(-age/1.33)) if age<10 else .67
    spread = .043*np.sin(v["time"]*.49)+.032*e.crack
    tip = teeth(5*(a+spin+spread)+.28*v["side"])
    width = .124+.065*h.level+.06*e.crack
    leaf = (tip<width)*(1-.45*tip/width)
    bright = (.61+.36*go) if not sliced else (.38+.5*launch)
    dab(rgb,j,c["leaf"],leaf*front*bright)
    toss = abs(a-v["side"]*(.18-.42*p))
    dab(rgb,j,c["leaf"],(toss<.062)*(p<.84)*(.53+.53*go))
    hat = min(1.,3.8*e.air)*max(0.,1-abs(f.audio.beat-.5)*5)
    dab(rgb,j,c["lemon"],v["crown"][j]*(z>0)*hat)
    if launch:
        fly = teeth(3*a+spin*2)
        dab(rgb,j,c['leaf'],(fly<.16)*front*launch)
    # The kick squeezes out two lobes, then a puddle of long, curling peel.
    j = v["base"]
    a,z = v["angle"][j],v["z"][j]
    front = np.where(z>.6,1.,.35*(z>0))
    spool = teeth(a*3+v["roll"]+v["spiral"])
    squeeze = abs(abs(a)-(.155*min(1.,k*1.9) if not offset else .155*max(0.,1-1.8*k)))
    dab(rgb,j,c["lemon"],(squeeze<.041+.02*low)*(k<.83)*(.32+.65*go))
    dab(rgb,j,c["peel"],(spool<.09+.1*low+.12*launch)*front*(.31+.69*go))
    if launch:
        dab(rgb,j,c["lemon"],(teeth(a-.41*age)<.145)*launch*(z>0))
    # Draw an array of eyes with meeting diagonals on the four uprights.
    i,t = v["body"],v["height"]
    a,x,z = v["angle"][i],v["x"][i],v["z"][i]
    front = np.where(z>0,1.,.39*((abs(z)>.9) & (x*turn>0)))
    pitch = v["slant"]
    side = np.sign(x)
    score = 4*t+2*a+v["roll"]*.42
    u = teeth(score+pitch)
    w = teeth(score-pitch)
    scale = np.minimum(u,w)
    knife = v["spiral"]
    groove = teeth(2.5*t+a+knife)
    if not sliced:
        amber = (scale<.102+.046*low)*(groove>.095)
        dab(rgb,i,c["peel"],amber*front*(.5+.49*go))
        dab(rgb,i,c["eye"],(u>.38)*(w>.33)*front*(.41+.56*low))
        dab(rgb,i,c["lemon"],(abs(groove-.128)<.04)*front*(.47+.42*go))
        pulse = abs(t-(1.62*k))
        dab(rgb,i,c["lemon"],(pulse<.126)*front*go)
    else:
        # On the first landing a ribbon pulls away from the top down.
        # Slices queue behind it and fall one slot at each impact.
        drop = min(1.,age/3.8)
        track = 1-t if reverse else t
        reveal = track<.21+.91*drop
        spiral = teeth(1.72*track+a-.48*age)
        if age<4:
            dab(rgb,i,c["peel"],(spiral<.22)*(~reveal)*front)
        count = (3,3,2)[scene] if not offset else (4,5,3)[scene]
        shove = 1-np.exp(-k/.31)
        # After eight beats the two halves slide out of register, then
        # alternate slices flip and fan out as the bass bends the tower.
        slope = .23*v["tilt"]*side*offset+.13*np.sin(v["time"]*1.3+side)*low
        if scene==2:
            slope += .24*side*e.crack
        rows = count*track+shove+slope+.17*np.sin(v['time']*1.4)*side
        band = teeth(rows)
        thick = (.124+.052*low+.077*launch)*f.knob["slice"]
        core = (band<thick)*reveal
        dab(rgb,i,c["lemon"],core*front*(.75+.29*launch))
        dab(rgb,i,c["peel"],(abs(band-thick)<.045)*reveal*front*(.6+.36*low))
        dab(rgb,i,c["knife"],(band<.054)*reveal*front*e.thump)
        if age<4:
            dab(rgb,i,c["knife"],(abs(track-.21-.91*drop)<.103)*front)
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1-.26*h.shine)
    # Every syllable takes the knife to the next eye. The active blade
    # has a dark channel and one white edge, with a gold sliver trailing.
    select = side==(1-2*(v["strike"]%2))
    at = .88-.73*(knife%1) if not sliced else .13+.75*v["tone"]
    if reverse:
        at = 1-at
    edge = t-at+.053*pitch
    power = max(h.level,np.exp(-v["cut"]/.54))
    blade = (z>0)*select*(abs(edge)<.16+.065*power)
    rgb[i] *= (1-.92*blade)[:,None]
    dab(rgb,i,c["knife"],blade*(abs(edge)<.065+.065*power)*(.66+.52*power)*s.hero_light)
    dab(rgb,i,c["lemon"],blade*(edge<-.13)*s.hero_light*.78)
    rgb *= min(1.,.14+3*f.energy)
