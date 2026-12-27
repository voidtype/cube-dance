"""A lonely hearts advert in a newspaper. Each clear note stamps a new line,
occasionally backspacing over a declaration. A scarlet proofreader's pen
hovers between two columns while the press kicks the paper through.
In the bridge the type breaks up, leaving the pen searching the margins.
At the drop it circles the whole ad in one stroke and the letters fly loose.
A second pass rings it from both ends. The type settles in two coloured words."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Pro: Lov: Ad", "artist": "Sweet Trip", "bpm": 176.96, "seconds": 346}
SWATCHES = {"stock": "#ffe9ca", "pen": "#ff0b22", "rose": "#ff4096", "mint": "#12ffbd"}
KNOBS = {"spacing": Knob(1., .65, 1.55), "nib": Knob(1., .5, 2.)}
PADS = {"circle": Pad("fire", "pen"), "backspace": Pad("hold", "mint")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    # Project the front square onto a four-edge ruler, reading clockwise.
    m = np.maximum(abs(x), abs(y)) + 1e-5
    u, v = x/m, y/m
    pos = np.where(v >= abs(u), 1+u, np.where(u >= abs(v), 3-v,
                   np.where(v <= -abs(u), 5-u, 7+v)))*.5
    i = np.flatnonzero(z > .79)
    post = np.flatnonzero(cube.posts)
    rail = np.flatnonzero(cube.rails)
    axis = np.where(abs(x)<abs(z), x, z)
    feed = np.where(cube.posts, y, axis)
    return dict(score=Score(), hero=Hero("lead", 290, 545), x=x, y=y, z=z,
                front=i, pos=pos[i], nibble=(.022*np.sin(39*pos[i])+.013*np.sin(61*pos[i])),
                post=post, rail=rail, axis=axis[rail], feed=feed,
                skew=x*.35+y*.29+z*.18, front_weight=np.where(z>0,.92,.54).astype(np.float32), lace=cube.diagonals,
                clock=0., pitch=.5, note=8., row=2, column=0, edit=0, ink=99.,
                kick=9., slap=9., platen=0., target=0., start=0, cut=1)


def put(rgb, i, colour, power):
    j = np.flatnonzero(power>.01)
    rgb[i[j]] += power[j,None]*colour


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead", 290, 545), clock=0., note=8., ink=99.,
                  kick=9., slap=9., platen=0., target=0., start=0, edit=0, row=2)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    st["clock"] += b
    t = st["clock"]
    if s.drop:
        st.update(start=e.beats, row=0, column=0, target=0., platen=0.)
    st["ink"] = 0. if s.drop or f.pad["circle"].pressed else st["ink"]+b
    age = st["ink"]
    count = e.beats-st["start"]
    swap, fold = count//8%2, count//16%2
    act = (s.scene+s.drops)%3
    fan = np.clip((12-age)/3,0,1)
    go = max(s.drive, .65*e.drive, fan)
    loose = max(fan, s.storm if s.drops and s.calm<5 else 0.)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["slap"] = 0. if e.snap else st["slap"]+b
    if e.snap:
        st["cut"] *= -1
    if e.kick:
        st["target"] += (-1 if swap else 1)*(.43 if act==2 else .72)
    st["platen"] += (st["target"]-st["platen"])*(1-np.exp(-b/.105))
    # Three groups of type, a double stop between them like the title.
    st["note"] += b
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.19 and st["note"]>.36):
        st.update(note=0., pitch=h.pitch, edit=st["edit"]+1)
        step = -1 if st["edit"]%8 in (4,5) or f.pad["backspace"].held else 1
        st["row"] = (st["row"]+step)%6
        st["column"] ^= int(st["row"]==0 or st["edit"]%3==0)
    accent = max(h.level, np.exp(-st["note"]/.54))
    scale = f.knob["spacing"]
    i = st["post"]
    y, x, z = st["y"][i], st["x"][i], st["z"][i]
    feed = st["platen"] + .18*np.sin(t*.6)
    page = (y*3.65/scale + np.where((x>0)&bool(fold), -feed, feed)
            + .34*(x>0) + .25*(z<0))
    line = page - np.floor(page)
    margins = (np.floor(page)+st["edit"])%5
    keep = (margins!=0) & (line < .35 + .12*e.rumble + .09*(margins==2))
    proof = (.25+.10*go+.05*e.thump)*(1-.7*loose)
    put(rgb,i,c["stock"],keep*proof*np.where(z>0,1.,.08+.38*go))
    # A wide ink ribbon between the rollers. Bass changes its reach, the
    # snare tears a chunk from one side and flings it through the margin.
    i = st["rail"]
    a, z, y = st["axis"], st["z"][i], st["y"][i]
    press = st["kick"]
    gap = abs(a)-.78+min(1.,press*1.55)*.77
    foot = (abs(gap)<.24)*(y<0)*max(0.,1-press)*go
    put(rgb,i,c["pen"],foot*np.where(z>0,1.,.45))
    bas = abs(abs(a)-.41)<(.115+.19*e.rumble)
    bites = (a*4.4/scale + .22*feed + .23*(y<0))%1 < (.53+.08*e.rumble)
    words = bas*bites*np.where(z>.7,1.,.16+.46*go)
    paired = s.drops and s.since>12 and (s.storm<.58 or (f.track and f.track.phrase and f.track.phrase.kind!="chorus"))
    if paired:
        put(rgb,i,c["rose"],words*(a<0)*.83)
        put(rgb,i,c["mint"],words*(a>0)*.83)
    else:
        put(rgb,i,c["stock"],words*(.29+.30*go)*(1-.75*loose))
    snap = st["slap"]
    rip = abs(a*st["cut"]+.72-1.7*min(1.,snap))<.31
    put(rgb,i,c["rose"],rip*(y>0)*(.26+.74*go)*max(0.,1-snap))
    # Crumbs separate into two sets and rebound along the depth beams.
    if loose>.04 or e.crack*go>.25:
        d = st["feed"]
        skew = st["skew"]
        offset = age if age<99 else t
        p = d*(2.6+fold) + skew + (1-2*swap)*offset*.59
        p -= np.floor(p)
        q = d*3.4 - skew - offset*(.46+.14*act)
        q -= np.floor(q)
        dust = max(loose,.57*e.crack*go)
        power = dust*st["front_weight"]
        rgb += ((p<.125+.045*fan)*power)[:,None]*c["rose"]
        rgb += ((q<.10+.055*fan)*(p>.26)*power)[:,None]*c["mint"]
    rgb *= s.light*(.20+.8*np.clip(s.togo/8,0,1))*(1-.21*accent)
    # The proofreader can stop anywhere on either column. Clear the paper
    # immediately around the ad, retaining only two brackets and the nib.
    i, pos = st["front"], st["pos"]
    row = .17 + st["row"]*.13 + .09*(st["pitch"]-.5)
    here = (1+row if st["column"] else 4-row) + .047*np.sin(.85*t)
    d = pos-here
    width = .164*f.knob["nib"]
    lit = s.hero_light
    window = abs(d)<width+.06
    rgb[i[window]] *= .13
    put(rgb,i,c["pen"],(abs(abs(d)-width)<.038)*lit)
    put(rgb,i,c["rose"],(abs(d)<width*.64)*(.63+.47*accent)*lit)
    put(rgb,i,c["stock"],(abs(d)<width*.24)*accent*lit)
    if age<10:
        cursor = (pos+st["nibble"]+.04)%4
        if s.drops%2==0:
            cursor = np.minimum(cursor,4-cursor)*2
        behind = age*1.44+.28-cursor
        loop = (behind>0)*np.clip((10-age)/3,0,1)*np.where(st["lace"][i],.45,1.)
        put(rgb,i,c["pen"],loop*(.84+.19*e.thump))
        put(rgb,i,c["stock"],loop*(behind<.22))
    elif st["edit"]%3==0 or s.calm>5:
        peek = (pos-.32-.34*np.sin(.28*t))%4
        put(rgb,i,c["pen"],(peek<.25)*lit*(.6+.4*accent))
    rgb *= min(1., .24+3.4*f.energy)
