"""Kai writes in white across the front. The lower sheet picks up the same
marks a fraction late, with a ragged violet bloom around each stroke. Bass
bends both pages over the posts. Chords shear them apart, the kick stamps
the folded corners and the snare tears two strips out of the margin.
The second impression slips backwards. By the last chorus the carbon has
a nib of its own and answers the voice in long sweeping flourishes.
"""
import numpy as np
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title": "Never Be Like You", "artist": "Flume, kai", "bpm": 119.77, "seconds": 233}
SWATCHES = {"chalk": "#fafff7", "carbon": "#7c16ff", "indigo": "#3223f2",
            "lilac": "#cd8aff", "edge": "#5bb6ff"}


def setup(cube):
    a = Place(cube)
    x,y,z = cube.xyz.T/1.3
    top = y>0
    # Lay the two front U shapes flat, including the outside edges of each fold.
    post = a.post
    beam = ~a.corner & ~post
    depth = beam & (np.abs(z)<.77)
    face = (z>.76) & ~depth
    u = np.where(post, np.sign(x)*(1.55-np.abs(y)), x)
    u = np.where(a.corner, np.sign(x)*(.77+(.995-np.abs(y))*.54+(np.abs(x)-.77)*.32),u)
    seam = a.corner & ~cube.diagonals
    surface = face & (~a.corner | ((z>.997) & seam))
    paper = []
    for upper in (True,False):
        i = np.flatnonzero(surface & (top==upper))
        paper.append((i, u[i], a.grain[i]))
    return dict(score=Score(), voice=Hero("voice",330,980), chord=Hero("stab",480,1870),
                paper=paper, top=top, post=post, depth=depth, corner=a.corner, seam=seam,
                front=z>.76, fold=np.abs(y), side=x>0, z=z, x=x,
                lace=cube.diagonals, tooth=a.grain, strokes=[], time=0., pen=-.43,
                bass=0., press=8., tear=8., slip=0., hand=1., stamp=1, page=0,
                line=np.linspace(-2,2,401,dtype=np.float32))


def draw(rgb, col, weight, where=None):
    weight = np.asarray(weight, dtype=np.float32)
    if where is None:
        for k in range(3):
            rgb[:,k] += weight*col[k]
    else:
        for k in range(3):
            rgb[where,k] += weight*col[k]


def render(f,rgb):
    st,c = f.state,f.colour
    h = st["voice"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    chord = st["chord"].hear(f.audio,e,f.dt,s.span)
    if f.discontinuity:
        st.update(strokes=[], time=0., pen=-.43, press=9., tear=9., slip=0., page=0, bass=0.)
    if s.drop:
        st["page"] = s.drops
        if f.track and f.track.phrase:
            count, prev = 0, False
            for q in f.track.phrases:
                if q.time>f.track.phrase.time:
                    break
                count += int(q.kind=="chorus" and not prev)
                prev = q.kind=="chorus"
            st["page"] = max(count,s.drops)
    page = st["page"]
    last = page>=3
    st["time"] += dt
    t = st["time"]
    go = max(s.drive,.73*e.drive)
    peak = min(1.,max(0.,(12-s.since)*.32))
    live = min(1.,.14+f.energy*3.7)
    density = max(go*.85,s.storm,peak)
    part = e.beats//8
    st["bass"] += (min(1., e.rumble)-st["bass"])*(1-np.exp(-dt*7))
    bass = st["bass"]
    st["press"] = 0. if e.kick else st["press"]+dt
    st["tear"] = 0. if e.snap else st["tear"]+dt
    st["slip"] *= float(np.exp(-dt*2.5))
    if chord.note or s.drop:
        st["hand"] *= -1
        st["slip"] = st["hand"]*(.15+.34*density)
    if e.kick:
        st["stamp"] *= -1
    # The nib draws a fast stroke on a syllable, pausing between words.
    # Store its start and end so the second sheet can play the actual gesture.
    if h.note or s.drop:
        start = st["pen"]
        end = np.clip(2.05*(h.pitch-.41),-.79,.79)
        if abs(end-start)<.36:
            end = start + (.58 if start<0 else -.58)
        st["strokes"].append((t,start,end))
        st["pen"] = end
    st["strokes"] = [p for p in st["strokes"][-9:] if t-p[0]<4.5]
    top,front,side = st["top"],st["front"],st["side"]
    corners,posts = st["corner"],st["post"]
    hand = side == (st["stamp"]>0)
    diagonal = hand ^ top
    # The binding opens over the bass. The dark slit in each fold travels
    # a different distance on the two leaves when the chords pull them apart.
    bend = .36+.42*bass+.13*np.sin(t*np.pi/2)
    gap = np.abs(st["fold"]-bend-st["slip"]*np.where(top ^ side, .65, -.49).astype(np.float32))
    rim = posts & (gap<.075+.09*density+.11*peak) & (front | (diagonal & (peak>.2)))
    draw(rgb,c["indigo"],rim*(.33+.47*bass+.18*peak))
    draw(rgb,c["lilac"],rim*(gap<.048)*(.39+.36*bass))
    # Pressure leaves two registration marks while almost nothing is heard.
    marks = st["seam"] & front & (top^side^bool(part%2)) & (st["z"]>.99)
    draw(rgb,c["carbon"],marks*(.38+.4*bass))
    k = st["press"]
    if k<1.3:
        pressure = (1-k/1.3)**1.5*(.34+.66*go)
        stamp = st["seam"] & diagonal & (front | (peak>.2))
        draw(rgb,c["carbon"],stamp*pressure*.95)
        ribbon = st["depth"] & (np.abs(st["z"]-.83+1.8*k)<.38)
        draw(rgb,c["edge"],ribbon*pressure*.74)
    # Torn margin, a pair of sharp cuts converging on the centre seam.
    r = st["tear"]
    if r<.93:
        cut = np.abs(st["fold"]-.79+1.1*r)
        ripped = posts & (cut<.17) & (front | hand)
        draw(rgb,c["edge"],ripped*(1-r)*(.45+.45*go))
        draw(rgb,c["lilac"],st["seam"]*(st["z"]>.99)*(~diagonal)*(1-r)**2*.66)
    if density>.3 and (s.storm>.51 or part%2):
        # Layered paper edges. One sheet lifts clean off on each downbeat.
        split = st["z"] + np.where(top,1.,-1.)*(.44*np.sin(t*np.pi*.5)+st["slip"])
        hem = st["depth"] & (np.abs(split)<.185+.17*bass) & (hand | (part%2==0))
        draw(rgb,c["carbon"],hem*density*.68)
        # An inky shadow on the back of the page, visible only under pressure.
        cornerset = st["lace"] & (st["z"]<-.998) & diagonal & (s.storm>.55)
        draw(rgb,c["indigo"],cornerset*(.40*density+.37*peak))
    if peak:
        folds = st["seam"] & (front | (hand ^ bool(page%2)))
        draw(rgb,c["carbon"],folds*peak*.71)
        draw(rgb,c["edge"],folds*peak*(st["z"]>.99)*.45)
        # Paper rips away from the diagonal the second time. On the last
        # impression the carbon starts at the crease and floods upwards.
        opening = (1.-abs(1.-s.since*.52%2))
        sign = (1. if page==2 else -1.)
        roll = st["fold"] if page==1 else (st["fold"] + sign*st["x"]*.32 if page==2 else st["fold"]*np.where(top,1.,-1.))
        curl = posts & front & (np.abs(roll-(-.71+opening*1.42 if page==3 else .72-opening*.62))<.24)
        draw(rgb,c["lilac"],curl*peak*.86)
    dim = .28+.72*min(1.,max(0.,s.togo/8))
    rgb *= live*s.light*dim*(1-.26*h.shine)
    # Read both pages through a small one-dimensional ink buffer. The grain
    # frays the carbon edge without softening the hard leading edge of the pen.
    line = st["line"]
    for copy,(i,u,grain) in enumerate(st["paper"]):
        lag = (.48 if part%2 else .32) if copy else 0.
        shift = st["slip"]*(-1 if copy else .48)
        if copy:
            shift += .09*np.sin(t*1.27)
        pos = np.clip(((u-shift)*100+200).astype(int),0,400)
        ink = np.zeros_like(line)
        tip = -.60*np.cos(t*.85-lag)
        for when,a,b in st["strokes"]:
            age = t-when-lag
            if age<0:
                continue
            if copy and page==2:
                a,b = -a,-b
            if copy and last:
                a,b = np.sin(when*2.6),1.12*np.sin(when*2.6+2.3)
            q = min(1.,age/(.34 if copy else .23))
            tip = a+(b-a)*(1-(1-q)**3)
            if age>3:
                continue
            radius = .06+.068*density+.075*copy
            dist = np.abs(line-(a+tip)*.5)-abs(a-tip)*.5
            mark = np.clip((radius-dist)*(6 if copy else 35),0,1)
            np.maximum(ink,mark*np.exp(-age/(.92 if copy else .60)),out=ink)
        ink = ink[pos]
        width = .13+.125*h.level+.08*density
        gap = np.abs(u-tip-shift)
        light = live*s.hero_light*(.38+.62*dim)
        if copy:
            wash = np.clip(1.4-gap/(width*1.6),0,1)
            draw(rgb,c["carbon"],light*np.maximum(ink,wash)*(.57+.63*grain),i)
            draw(rgb,c["lilac"],light*(gap<width*.66)*(.54+.60*last),i)
        else:
            draw(rgb,c["chalk"],light*np.maximum(ink*.64,(gap<width)*(.60+.57*h.level)),i)
