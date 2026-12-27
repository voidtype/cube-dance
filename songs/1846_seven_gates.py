"""Nude. Inanna descends seven gates. At each threshold another piece
of gold stays behind on the lintel and the figure in lapis loses a fold.
The bass rocks her reflection, the drum lifts the train and a brush of
cymbal loosens the beads. At the first high cry she is down to one white
thread on the sill. The seven gates rise off her in a canon. At the next
cry the thread runs up the doorposts and hangs from the sky instead."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Nude", "artist": "Radiohead", "bpm": 171.0, "seconds": 255}
SWATCHES = {"lapis":"#3422c8", "silk":"#9776ff", "thread":"#fff5ea", "gold":"#ff9915"}
KNOBS = {"folds": Knob(1.,.5,1.6), "sway": Knob(1.,0.,2.)}
PADS = {"lift": Pad("fire","thread"), "crown": Pad("hold","gold")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.30).T
    post = np.flatnonzero(cube.posts)
    # Seven lintels between the corner castings. Each rod of the truss
    # takes one fold. The nearest, outside rod is the last thread.
    cord = ((abs(x)>.90).astype(int)+2*(abs(z)>.90))
    shelf = np.flatnonzero(cube.rails | cube.corners)
    return dict(score=Score(fade=False), voice=Hero("voice",285,785),
                post=post, height=(y[post]+.79)/1.58, cord=cord[post],
                front=z[post]>0, right=np.sign(x[post]), shelf=shelf,
                side=x[shelf], roof=y[shelf]>0, depth=z[shelf],
                across=np.where(abs(x[shelf])>abs(z[shelf]),z[shelf],x[shelf]),
                line=(abs(y[shelf])>.91)&(z[shelf]>.91)&~cube.corners[shelf],
                knots=cube.diagonals[shelf], corners=cube.corners[shelf],
                clock=0., kick=10., snap=10., note=8., breath=0., low=0.,
                lift=100., high=.45, beads=0., count=0, act=0)


def smooth(u):
    t = np.clip(u,0,1)
    return t*t*(3-2*t)


def paint(rgb,i,c,v):
    j = np.flatnonzero(v>.007)
    if j.size:
        rgb[i[j]] += c*v[j,None]


def descent(track,s,t):
    # Divide the actual run of verses leading to the chorus into seven
    # intervals. Short bridges can give all seven things up in a hurry.
    if track and track.phrases and track.elapsed is not None:
        start, previous = 0., False
        for p in track.phrases:
            if p.time>track.elapsed:
                if p.kind=="chorus":
                    return min(1.,(track.elapsed-start)/max(.001,p.time-start))
            else:
                if previous and p.kind!="chorus":
                    start = p.time
                previous = p.kind=="chorus"
        if start>0:
            return 1.
    return min(1.,t/420) if not s.drops else max(0.,1.-s.calm/64)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",285,785), clock=0.,kick=10.,snap=10.,note=8.,
                 breath=0.,low=0.,lift=100.,high=.45,beads=0.,count=0,act=0)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    t = v["clock"]
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["note"] += b
    if h.note:
        v.update(note=0.,high=h.pitch,count=v["count"]+1)
    if f.pad["lift"].pressed or s.drop:
        v["lift"] = 0.
    else:
        v["lift"] += b
    v["breath"] += (h.level-v["breath"])*(1-np.exp(-b/.48))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.42))
    v["beads"] += b*(.028+.068*v["low"])
    low,voice = v["low"],v["breath"]
    kick = np.exp(-v["kick"]/.84)
    brush = np.exp(-v["snap"]/.82)
    word = np.exp(-v["note"]/.73)
    opening = v["lift"]
    rise = float(smooth((20-opening)/9))
    full = max(s.drive, rise)
    if s.drop or (not v["act"] and f.track and f.track.phrase and f.track.phrase.kind=="chorus"):
        v["act"] = s.drops
        if f.track and f.track.phrases:
            phrases = f.track.phrases
            v["act"] = max(s.drops, sum(p.kind=="chorus" and (i==0 or phrases[i-1].kind!="chorus")
                for i,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0)+.3*s.span))
    returning = v["act"]>=2
    sung = (f.track and f.track.phrase and f.track.phrase.kind=="chorus") or s.since<18
    progress = 1. if sung else descent(f.track,s,t)
    if f.pad["crown"].held:
        progress = 0.
    where = progress*7
    passed = min(7,int(where))
    # She stands at a gate before moving on. Once the gates are up,
    # the voice draws her up and down a second time in long arcs.
    level = 1-(passed+float(smooth((where-passed-.45)*2)))/7
    if sung:
        level = float(smooth((opening-2)/10))*(.54+.30*np.sin(opening*.18)+.13*voice)
        if returning:
            level = 1-level
    sway = f.knob["sway"]*np.sin(t*np.pi/9)*(.025+.059*low)
    i,y,l = v["post"],v["height"],v["cord"]
    front,right = v["front"],v["right"]
    # The black bar in each gate has a thin illuminated lip above it.
    # Each gift stays where she left it until its gate is raised.
    m = y*7
    gate = np.clip(m.astype(int),0,6)
    if opening<20:
        delay = (gate if returning else 6-gate)*.95
        move = smooth((opening-delay)/4.8)
        m = m + (1 if returning else -1)*move*(1.1+1.4*voice)
    else:
        m = m+.13*np.sin(t*.33+gate*.83)*right
    edge = m-np.floor(m)-.48
    lip = (abs(edge)<.112+.044*low+.066*rise) & (front | (l>=2))
    paid = gate>=7-passed
    gleam = (.34+.34*full+.24*rise)*np.where(front,1.,.54)
    paint(rgb,i,c["lapis"],lip*gleam)
    jewels = (abs(edge-.20)<.072)*(l>=2)*paid*front
    paint(rgb,i,c["gold"],jewels*gleam*(.58+.47*brush+.25*np.sin(t*.53+gate)))
    # Lapis train and its dim mirror opposite. A low hit lifts the hem
    # off the floor, leaving a gap under it. Spare one rod for the voice.
    side = 1 if (passed+s.drops)%2 else -1
    mid = level+right*sway+.092*kick
    length = (.23+.57*(1-progress)+.13*low)*f.knob["folds"]
    wrap = (l>=min(3,passed//2)) & front
    veil = (y<mid+.09) & (y>mid-length) & wrap & (edge>-.27) & ((right==side) | (l==3))
    paint(rgb,i,c["lapis"],veil*(.35+.48*(right==side)+.16*low))
    paint(rgb,i,c["silk"],wrap*(abs(y-mid+length)<.054)*(.28+.54*kick))
    if rise or sung:
        # Seven shadows lift behind the voice, then float out of phase.
        wave = .5+.36*np.sin(.28*opening+right*1.45)+.08*low
        panel = (abs(y-wave)<.09+.16*voice) & (l<2)
        paint(rgb,i,c["silk"],panel*(.37+.29*rise+.19*voice)*np.where(front,1.,.63))

    j,u = v["shelf"],v["across"]
    z,roof = v["depth"],v["roof"]
    foot = (~roof if not returning else roof)
    # Reflected arch below. The gold necklace at the top loses links.
    water = abs(u-sway*3)
    ripple = (abs(water-(.15+.67*low))<.105+.105*kick) & (z>-.2)
    paint(rgb,j,c["lapis"],ripple*foot*(.33+.48*full)*np.clip(.74+.36*z,.25,1))
    beads = abs((u*4+v["beads"])%1-.5)<.145
    crown = beads*(~foot)*(z>.05)*(abs(u)<1.06-.88*progress)
    paint(rgb,j,c["gold"],crown*(.43+.34*brush))
    arc = (abs(abs(u)-(.8-.64*brush))<.12)*~foot*(z>0)
    paint(rgb,j,c["silk"],arc*brush*(.33+.55*full))
    paint(rgb,j,c["gold"],v["knots"]*(z>0)*(.19+.24*low+.25*rise))
    if rise:
        freed = (abs(u)<.22+.59*rise)*(z>0)*(~foot)
        paint(rgb,j,c["silk"],freed*rise*.65)
    hush = .30+.70*min(1.,max(0.,s.togo/8))
    rgb *= hush*(.83+.17*full)*(1-.20*word)

    # The voice, first a gold collar, then a pale line. Each new vowel
    # lifts the point of light and changes which shoulder catches it.
    d = abs(y-mid-.09*(v["high"]-.4))
    collar = (d<.062+.048*voice+.034*word)*front
    light = (.52+.36*voice+.25*word)*(.64+.36*(right==side))
    tone = c["gold"]*(1-progress)+c["thread"]*progress
    paint(rgb,i,tone,collar*light*(.55+.45*hush))
    line = v["line"]*foot
    paint(rgb,j,c["thread"],line*(.10+.68*progress+.15*word))
    glint = abs(v["side"]-1.48*(v["high"]-.5))<.11+.24*voice
    paint(rgb,j,c["thread"],glint*foot*(z>.76)*(.25+.55*word+.20*voice))
    np.minimum(rgb,.79,out=rgb)
    rgb *= min(1.,.32+3.1*f.energy)
