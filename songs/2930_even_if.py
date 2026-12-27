"""Even If. How much does one more page weigh? A brass pan and a lagging
needle in the evening. The voice adds a pale blue page, which rocks down
onto the stack. On the drop the scale goes off the end, then the pan flies
up, weightless. Snare stamps the letters, kick throws the counterweights
apart and bass bows the pointer. Later the stamps come in from both ends
and the two sides of the scale trade places.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Calibre - Even If", "artist": "", "bpm": 175.0, "seconds": 170}
SWATCHES = {"brass":"#edaa39", "paper":"#98dbff", "moss":"#86c153",
            "plum":"#a03986", "rose":"#ff6576", "slate":"#485878", "ink":"#fff5d7"}
KNOBS = {"weight":Knob(1,.4,1.4), "flutter":Knob(1,.25,2)}
PADS = {"page":Pad("fire","paper"), "post":Pad("fire","rose")}


def setup(cube):
    x,y,z = cube.xyz.T
    # Separate the two scales from the stamp roll and counterweight track.
    p = np.flatnonzero(cube.posts & (z>0))
    a = np.flatnonzero(cube.rails & (y>0) & (z>-.99))
    b = np.flatnonzero(cube.rails & (y<0) & (z>-.99))
    j = np.flatnonzero(cube.corners & (z>0))
    u = np.where(z> .99,x,np.sign(x)*(2-z))
    return dict(score=Score(),hero=Hero("voice",327,716),
                p=p, y=y[p], right=x[p]>0, outside=abs(x[p])>1.15,
                rod=np.sign(z[p]-1.15), a=a, b=b, j=j, u=u,
                fold=cube.diagonals[j], top=y[j]>0, east=x[j]>0,
                lip=(z[j]>1.26), face=z>.99, upper=y>1.15,
                time=0., needle=.28, rate=0., pan=.28, count=0, load=0,
                pages=[], age=9., kick=9., snap=9., seal=0, bass=0., note=0.,
                level=0., sent=99., issue=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(time=0.,needle=.28,rate=0.,pan=.28,count=0,load=0,pages=[],
                 age=9.,kick=9.,snap=9.,seal=0,bass=0.,note=0.,level=0.,
                 sent=99.,issue=0,bar=0,hero=Hero("voice",327,716))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    v["sent"] += dt
    t = v["time"]
    if s.drop or f.pad["post"].pressed:
        v.update(load=0,sent=0.,seal=0,count=0,pages=[],rate=-1.8,pan=-.67)
        v["issue"] += 1
        if s.drop and f.track and f.track.phrase:
            v["issue"] = sum(q.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                             for k,q in enumerate(f.track.phrases) if q.time<=(f.track.elapsed or 0)+.13)
    elif e.beat:
        v["count"] += 1
    n,issue,sent = v["count"],v["issue"],v["sent"]
    run = min(1.,max(0.,(15-sent)/5))
    # The opening is much quieter than the breakbeat, even when the
    # automatic gain brings the voice close. Keep a separate level for it.
    wave = f.audio.wave
    raw = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else f.energy
    v["level"] += (raw-v["level"])*(1-np.exp(-dt/1.5))
    go = max(run,s.drive*min(1.,.16+5*v["level"]),.78*float(issue>0)*s.drive)
    live = min(1.,.24+3.8*f.energy)
    alternate = (n//8)%2
    flip = issue in (3,5)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if e.snap:
        v["seal"] += 1
    thud = np.exp(-v["kick"]/.49)
    slap = np.exp(-v["snap"]/.5)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.21))
    bass = v["bass"]
    v["age"] += dt
    v["note"] = 1. if h.note else v["note"]*np.exp(-dt/.61)
    if (h.note and v["age"]>3.8-2.7*go) or f.pad["page"].pressed:
        v["pages"] = v["pages"][-2:]+[[0.,2.1+3*(1-go)+.9*h.pitch]]
        v["age"] = 0.
    for page in v["pages"]:
        page[0] += dt
        if page[0]>=page[1]:
            v["load"] = (v["load"]+1)%7
    v["pages"] = [page for page in v["pages"] if page[0]<page[1]]
    # The pointer overshoots, then rings down under spring tension.
    load = min(1.12,v["load"]*.158*f.knob["weight"])
    target = .33-load-.24*thud*go
    if sent<9:
        target = -.70+1.32*min(1.,sent/3)**.65-.19*thud
    v["pan"] += (target-v["pan"])*(1-np.exp(-dt/.33))
    pan = v["pan"]
    seek = -.84 if sent<.9 else pan-.46*bass*go+.19*go
    for _ in range(3):
        step = min(.09,dt/3)
        v["rate"] += ((seek-v["needle"])*5.6-1.98*v["rate"])*step
        v["needle"] = np.clip(v["needle"]+step*v["rate"],-.92,.92)
    p,y,rod = v["p"],v["y"],v["rod"]
    pointer = v["right"] ^ flip
    # The scale has alternate short and long graduations. The pointer
    # pivots across all four rods and lays a rose shadow on the last mark.
    mark = y*5
    marks = (abs(mark-np.rint(mark))<.125)&(v["outside"] | (np.rint(mark)%2==0))
    point = abs(y-v["needle"]-.085*rod*(1+v["rate"]*.3))
    dial = (marks*(.48+.28*go))[:,None]*c["paper"]
    dial += ((point<.115+.06*bass)*(.74+.29*slap))[:,None]*c["rose"]
    dial += (point<.041)[:,None]*c["ink"]
    # Shallow dish with two wires, a step of paper per sheet.
    rim = y-pan-.07*v["outside"]
    dish = (abs(rim)<.105+.057*thud)[:,None]*c["brass"]
    wire = (rim>.075)&v["outside"]&(rod>0)
    dish += (wire*.73)[:,None]*c["slate"]
    stack = (rim>.124)&(rim<.17+load*.35)
    dish += (stack*(.49+.31*v["note"]))[:,None]*c["paper"]
    for age,length in v["pages"]:
        q = age/length
        glide = 1.03+(pan+.12+load*.33-1.03)*q
        d = abs(y-glide-.126*rod*np.sin(4*np.pi*q)*f.knob["flutter"])
        dish += ((d<.121+.052*h.level)*(.9-.25*q))[:,None]*c["paper"]
    posts = np.where(pointer[:,None],dial,dish)
    # A new syllable lifts the lip of the envelope before the page falls.
    posts += ((~pointer)&(abs(rim-.06)<.09))[:,None]*c["ink"]*v["note"]
    rgb[p] = posts

    # The scale's runners, with heavy brass stops. Kick pulls them apart,
    # bass pulls the balance back. Reversed every other four bars.
    b = v["b"]
    u = abs(v["u"][b])
    slide = min(1.,v["kick"]*1.48)
    mid = .18+.64*(slide if n//16%2 else 1-slide)
    weight = abs(u-mid)
    rail = (weight<.16+.26*bass) & (u<1.38)
    feet = (rail*(.52+.41*go))[:,None]*c["brass"]
    feet += ((weight<.062)*go)[:,None]*c["ink"]
    feet += ((u>1)&(abs(u-1-.92*bass)<.14+.14*go))[:,None]*c["plum"]*go
    if issue:
        # The bass displaces the cast-iron weights out along the depth rails.
        off = u-1.12-1.26*bass
        feet += ((abs(off)<.33+.12*run)*go*.72)[:,None]*c["rose"]
        feet += ((abs(off)<.10)*go*.44)[:,None]*c["ink"]
    rgb[b] = feet
    # Serrated stamp book. After the first issue the book opens from
    # the middle, then from the far ends. A snap cancels the newest stamp.
    a = v["a"]
    u = v["u"][a]
    pos = u if issue%2 else -u
    rank = (pos+1)*3 if issue in (0,1,4) else abs(pos)*6
    if issue in (3,5):
        rank = 6-rank
    cell = np.floor(rank).astype(int)
    serration = rank-cell
    palette = np.array([c["moss"],c["plum"],c["rose"]])
    face = v["face"][a]
    made = min(6,1+int(sent*1.34)) if sent<7 else 2+(v["seal"]%5)
    if not issue:
        made = 0
    ready = (cell>=0)&(cell<made)&face
    perforated = (serration>.085)&(serration<.92)
    valid = ready & perforated
    roll = palette[(cell+issue+n//8)%3]*(valid*(.36+.55*go))[:,None]
    roll += (valid*(cell==made-1)*slap*.72)[:,None]*c["ink"]
    # The unposted sheets on the feed rail and their answering row behind.
    paper = (~ready)&(abs(pos-.57*np.sin(t*.38))<.39)&face
    roll += (paper*(.41+.51*v["note"]))[:,None]*c["paper"]
    side = ~face & perforated & (v["upper"][a]==bool(alternate))
    roll += (side*(.24+.64*go))[:,None]*palette[(cell+n//4)%3]
    if not issue:
        fold = (abs(u)<.93) & (abs(u)>.54)
        roll = (paper*(.51+.42*v["note"]))[:,None]*c["paper"] + (fold*.63)[:,None]*c["slate"]
    else:
        # Two bars of cancellation ink, travelling from the stamp book
        # down the side rails. A second impression follows the first.
        trail = abs(u)-1-2.65*v["snap"]
        stripe = (abs(trail)<.19)|(abs(trail+.58)<.14)
        roll += ((~face & stripe)*go*.5)[:,None]*c["paper"]
    rgb[a] = roll
    j = v["j"]
    select = v["east"]==bool(v["seal"]%2)
    seal = (v["fold"] & (select | (run>.45)))
    corner = (seal*(.38+.33*slap+.16*go))[:,None]*c["paper"]
    corner += ((v["lip"] & (v["top"]==select))*(.44+.48*go))[:,None]*(c['moss'] if issue else c['slate'])
    corner += ((~v["fold"] & ~v["top"] & ~select)*(.21+.55*thud)*go)[:,None]*c["plum"]
    rgb[j] = corner
    rgb *= live*(.72+.28*go)*s.light*(.26+.74*min(1.,max(0.,s.togo/7)))
