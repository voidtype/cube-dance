"""Secret Agent. A violet lamp uncovers fluorescent handwriting on a censored
dispatch. The lead types dots and dashes in the four margins. Kicks feed paper,
snares fold corners, bass pries ink out of hiding. At the drop the black strips
tear off, first from the centre out, then diagonally and finally in alternation."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Secret Agent", "artist": "Netsky", "bpm": 176.0, "seconds": 333}
SWATCHES = {"lamp": "#7021ff", "ink": "#adff12", "paper": "#edffb9", "carbon": "#3f0cb3"}
KNOBS = {"focus": Knob(1, .5, 1.5), "memory": Knob(1, .3, 2.2)}
PADS = {"expose": Pad("hold", "ink"), "stamp": Pad("fire", "paper")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    page = np.flatnonzero((cube.posts & (z>0)) | (cube.rails & (z>.7) & (np.abs(x)<np.abs(z))))
    side = np.where(cube.posts, np.where(x>0,1,3), np.where(y>0,0,2))[page]
    line = np.where(cube.posts, -y*np.sign(x), x*np.sign(y))[page]
    # Six places per line. Each margin reads clockwise.
    position = np.clip((line+.86)/1.72,.001,.999)*6
    cell = side*6+position.astype(int)
    i = np.flatnonzero(cube.rails & (np.abs(z)<np.abs(x)))
    j = np.flatnonzero(cube.corners & (z>0))
    return dict(hero=Hero("lead",312,635), score=Score(), page=page, side=side,
                p=position, cell=cell, off=position%1-.5, line=line,
                u=x[page], v=y[page], depth=i, back=1-z[i], left=x[i]<0, top=y[i]>0,
                fold=j, diag=cube.diagonals[j], pair=x[j]*y[j]>0,
                writing=np.zeros(24,np.float32), widths=np.full(24,.22,np.float32),
                age=9., pitch=.5, head=0, step=0, turn=0., k=9., snap=9., foldway=0,
                clock=0., take=0, start=0, low=0., advance=0.)


def strip(x, width):
    return np.clip((width-np.abs(x))*26+.5,0,1)


def render(f,rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",312,635), age=9., pitch=.5, head=0, step=0,
                  turn=0., k=9., snap=9., foldway=0, clock=0., take=0, start=0,
                  low=0., advance=0.)
        st["writing"].fill(0.)
        st["widths"].fill(.22)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    st["clock"] += b
    st["age"] += b
    if s.drop:
        st.update(take=s.drops,start=e.beats, step=0)
        if f.track and f.track.phrase:
            st["take"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-st["start"]
    flip = (n//8)%2
    doubled = (n//16)%2
    act = (st["take"]+n//32)%4
    burst = max(0.,min(1.,(11-s.since)/3))
    go = max(s.drive,burst)
    st["low"] += (max(e.rumble,f.audio.bass)-st["low"])*(1-np.exp(-b/.16))
    low = min(1., st["low"])
    st["k"] = 0. if e.kick or s.drop else st["k"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    if e.snap:
        st["foldway"] ^= 1
    st["writing"] *= np.exp(-b/(4.4*f.knob["memory"]))
    # Each new note jumps to another margin. A pitch jump within a held
    # line is a fresh attack too. The latest mark remains under the nib.
    stamp = f.pad["stamp"].pressed
    if h.note or stamp or s.drop or (h.on and abs(h.pitch-st["pitch"])>.185 and st["age"]>.28):
        row = ((0,1,3,2),(1,3,0,2),(3,2,1,0),(2,0,3,1))[act][st["step"]%4]
        column = min(5,max(0,int(h.pitch*6)))
        at = row*6+(5-column if flip else column)
        st["writing"][at] = 1.
        st["widths"][at] = .19+.24*h.pitch
        st.update(head=at,pitch=h.pitch,age=0.,step=st["step"]+1)
    if h.on:
        st["writing"][st["head"]] = 1.
    # Carbon rollers on both sides below. Up top the snare rips a strip
    # towards the crowd and the air catches its little torn edges.
    i = st["depth"]
    d, top, left = st["back"], st["top"], st["left"]
    k, snap = st["k"],st["snap"]
    push = min(1.,k*1.26)
    roll = strip(d-.15-1.52*push,.34)*max(0.,min(1.,(1-k)*4))
    if doubled:
        roll = np.maximum(roll,strip(d-1.86+1.42*push,.17)*max(0.,1-k))
    rip = strip(d-1.7+1.86*snap,.33)*(left==bool(st["foldway"]))
    st["turn"] += b*(.19+.43*go+.32*low)
    phase = d*1.65 - st["turn"] + left*.5
    teeth = strip(phase-np.rint(phase),.081+.044*low)
    rgb[i] += (np.where(top,rip,roll)*(.38+.58*go))[:,None]*c["lamp"]
    rgb[i] += (teeth*(.21+.46*go+.26*burst)*np.where(top,.4+e.air,1.))[:,None]*c["carbon"]
    rgb[i] += (teeth*(top & (d<.97))*(e.air+burst*.5))[:,None]*c["ink"]
    i = st["fold"]
    corner = st["pair"]==bool(st["foldway"])
    folded = corner & (st["diag"] ^ bool(flip))
    rgb[i] += (folded*(.25+.72*np.exp(-snap/.69))*go)[:,None]*c["lamp"]
    rgb[i] += ((~corner)*st["diag"]*burst*.86)[:,None]*c["ink"]

    # A rotating slit in the lamp housing. Each sweep uncovers fragments
    # of the last line, which disappear again behind an opaque black bar.
    i, u, v = st["page"],st["u"],st["v"]
    side, line, cell = st["side"],st["line"],st["cell"]
    st["advance"] += b*(.19+.54*go+.25*low)
    t = st["advance"]
    if act == 0:
        scan = u + .68*v-1.12*np.sin(t*.78)
    elif act == 1:
        scan = line-.74*np.cos(t*1.48+side*1.57)
    elif act == 2:
        scan = u*np.cos(t)+v*np.sin(t)
    else:
        scan = np.abs(line)-.43-.36*np.cos(2*t+side*3.14)
    aperture = strip(scan, (.19+.17*low)*f.knob["focus"])
    if doubled:
        aperture = np.maximum(aperture, strip(scan-.65,.13))
    # Bass retracts the bars. Each chorus has a different tear line.
    peel = (np.abs(line), (u-v+2)*.25, .5+.5*line*np.where(side%2,1.,-1.))[(st["take"]-1)%3]
    release = burst*np.clip((s.since*1.85+.15-peel)*8,0,1)
    # On alternate passes the lamp shows a negative. Solid violet margins
    # surround a moving bite of black, with only the new ink showing through.
    negative = st["take"]%2 == 0 and st["take"] and s.storm > .56
    if negative:
        mark = strip(np.abs(st["off"])-.37,.116)
        aperture = np.maximum(aperture,strip(line-.48*np.sin(t*2+side*1.57),.26))
    reveal = np.maximum(aperture,release)
    if f.pad["expose"].held:
        reveal = np.ones_like(line)
    history = st["writing"][cell]
    width = st["widths"][cell]+.065*low
    mark = strip(st["off"],width)
    black = np.abs(line-.17*np.sign(u)*flip) < .68-.39*low
    hidden = np.maximum(reveal, (.23+.51*go)*(~black))
    lamp = np.maximum(aperture*.87,strip(np.abs(scan)-.43,.092)*go)
    # The snare turns a corner of the page all the way back along the
    # adjacent lines. The two diagonal creases meet in the middle.
    crease = np.abs(line - np.where((side%2)==st["foldway"],1.,-1.)*(.88-1.26*snap))
    lamp = np.maximum(lamp, strip(crease,.18)*go*max(0.,1-snap))
    if negative:
        lamp = np.maximum(lamp,release*(1-aperture))
        hidden *= 1-.8*aperture
    rgb[i] += (lamp*(.68+.36*go)*(1-.91*mark*hidden))[:,None]*c["lamp"]
    rgb[i] += (mark*hidden*(.45+.21*go+.26*burst))[:,None]*c["ink"]
    rgb *= s.light*(.26+.74*min(1.,s.togo/8))*(1-.19*h.shine)
    # Bright nib plus the imprint, readable even while the lamp is away.
    gap = st["p"]-(st["head"]%6+.5)
    nib = strip(gap,.94+.28*h.level)*(side==st["head"]//6)
    force = max(np.exp(-st["age"]/.51),.76*h.level)
    rgb[i] += ((strip(st["off"],width)*history*.85)[:,None]*c["ink"]+(nib*force)[:,None]*c["paper"])*s.hero_light
    if f.track and f.track.phrase and f.track.phrase.kind=="outro":
        rgb *= 1-.85*(f.track.phrase_progress or 0.)
    rgb *= min(1.,.19+3.8*f.energy)
