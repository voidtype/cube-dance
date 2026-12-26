"""A truss full of two-sided counters, bone against bottle ink with brass rims.
Bass plants a corner piece. Kick and snare take perpendicular lines, turning
every trapped counter edge-on in succession. A single move takes three edges
at the drop, then the next three. The return starts a second front opposite it."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Power Scheme", "artist": "Urbandawn", "bpm": 174.0, "seconds": 244}
SWATCHES = {"bone": "#ffebbc", "ink": "#008257", "brass": "#fc9324",
            "felt": "#00503c", "edge": "#fffded"}


def setup(cube):
    # A track runs from a corner to its neighbour. Counters at the junctions
    # belong to all three tracks. Store them once so they can change hands.
    paths = {}
    dots = np.zeros(cube.n, int)
    dist = np.zeros(cube.n, np.float32)
    for j in range(8):
        dots[cube.corner[j]] = j
        dist[cube.corner[j]] = np.linalg.norm(cube.xyz[cube.corner[j]]-cube.corner_xyz[j],axis=1)/.32
    rows = []
    for xor in (4,2,1):
        for j in range(8):
            if j & xor:
                continue
            ids,t = cube.route(j,j^xor)
            mask = ~cube.corners[ids]
            ids,t = ids[mask], t[mask]
            # Four large separate pieces with circular faces across the strips.
            u = np.clip((t-.1)*5,0,3.999)
            n = u.astype(int)
            first = 8 + 4*len(rows)
            dots[ids] = first+n
            r = cube.xyz[ids] - cube.corner_xyz[j]
            r[:,(4,2,1).index(xor)] = 0
            dist[ids] = np.abs(u-n-.5)*2 + .15*np.linalg.norm(r,axis=1)
            line = np.array([j,*range(first,first+4),j^xor])
            rows.append(line)
            paths[j,xor] = line
            paths[j^xor,xor] = line[::-1]
    return dict(score=Score(), hero=Hero("bass",65,245), paths=paths, rows=np.array(rows),
                dot=dots, dist=dist, owner=np.arange(56)%2, next=np.arange(56)%2,
                turn=np.full(56,99.), hot=np.zeros(56), seen=np.zeros(56),
                anchor=1, ply=0, root=1, origin=0, corner=1, echo=False, click=0.,
                strike=1, beat=0., low=0., quiet=0.)


def capture(st, start, axis, side, speed, delay=0.):
    row = st["paths"][start,axis]
    st["owner"][row] = st["next"][row]
    st["owner"][row[1:-1]] = 1-side
    st["next"][row] = side
    st["turn"][row] = -np.arange(6)*speed-delay
    # Brackets hit together. The row collapses and reopens between them.
    st["turn"][row[[0,-1]]] = -delay
    st["hot"][row[[0,-1]]] = 1.


def render(f,rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        st["turn"].fill(99)
        st["hot"].fill(0)
        st["seen"].fill(0)
        st.update(origin=0, ply=0, echo=False, click=0., beat=0.)
    if s.drop:
        st.update(origin=e.beats, root=(3,5,7,1)[(s.drops-1)%4], echo=True)
    b = e.beats-st["origin"]
    switch, forks, chapter = b//8%2, b//16%2, b//32%4
    st["beat"] += db
    st["turn"] += db
    st["hot"] *= np.exp(-db/.62)
    st["click"] *= np.exp(-db/.32)
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-db/.16))
    force = min(1., st["low"]*1.3)
    opening = max(0.,min(1.,(12-s.since)/3))
    go = max(s.drive,.6*e.drive,opening)
    alive = min(1.,f.energy*3.4)
    build = min(1.,max(0.,s.togo/8)) if s.since>14 else 1.
    # Moves are heard, never advanced by the time on the deck.
    if h.note:
        st["ply"] += 1
        st["corner"] = (1,7,3,5)[(st["ply"]+switch*2+int(h.pitch>.48))%4]
        st["click"] = 1.
        st["hot"][st["corner"]] = 1.
    if s.drop:
        for axis in (1,2,4):
            capture(st,st["root"],axis,1,.16)
        st["corner"] = st["root"]
        st["click"] = 1.
    if st["echo"] and s.since>=.95:
        for axis,out in ((2,4),(4,1),(1,2)):
            capture(st,st["root"]^axis,out,0,.135)
        st["echo"] = False
    if s.since>1.95:
        if e.kick:
            st["strike"] ^= 4
            j = st["strike"] ^ (2*switch)
            capture(st,j,2 if not forks else 4,0,.087)
            if (chapter%2 and go>.78) or opening:
                capture(st,j^6,2 if not forks else 4,0,.102,.15)
        if e.snap:
            st["anchor"] ^= 2
            j = st["anchor"] ^ (4*switch)
            capture(st,j,4 if not forks else 2,1,.078)
            if (chapter in (1,2) and go>.56) or opening:
                capture(st,j,1,1,.15)
        if h.note and (go>.48 or st["ply"]%3==0) and s.opened>=8:
            capture(st,st["corner"],1,st["ply"]%2,.127)
            if s.drops>=2 and forks:
                capture(st,st["corner"]^6,1,st["ply"]%2,.127)
    # The board develops from two adjacent rows. Only freshly played side
    # rows remain on view. A quiet spell leaves a pair of rival groups.
    rows, age = st["rows"], st["turn"]
    target = np.zeros(56)
    front = (1,3,5,7)
    # One L stays occupied. The other two lines have to be won anew.
    target[rows[1+2*switch]] = .86
    target[rows[5+2*forks]] = .86
    if opening:
        target[rows[list(front)]] = .91
    if go<.45 or (s.opened<12 and not s.drops):
        target[rows[list(front)[switch::2]]] = 0.
    active = np.clip(1.6-np.maximum(age,0)*1.03,0,1)
    if not s.drops and s.opened<16:
        active[rows[8:]] = 0
        active[rows[1+2*(1-switch)]] = 0
    target = np.maximum(target,active*(.24+.54*go))
    if go>.48 and (s.opened>=16 or s.drops):
        j = (chapter*2+switch)%4
        target[rows[8+j]] = .62
        if chapter==3 or opening:
            target[rows[2*((j+1)%4)]] = .45
        if forks or opening:
            target[rows[8+(j+2)%4]] = .52
    if opening:
        target[rows[8:]] = .76
    target[list(front)] = np.maximum(target[list(front)],.58)
    st["seen"] += (target-st["seen"])*(1-np.exp(-db/np.where(target>st["seen"],.075,.23)))
    # A turning piece narrows to a gold line, changes colour and broadens.
    flip = np.clip(age/.53,0,1)
    face = np.abs(np.cos(np.pi*flip))
    colour = np.where((flip<.5)[:,None],st["owner"][:,None],st["next"][:,None])
    base = c["ink"] + colour*(c["bone"]-c["ink"])
    punch = np.clip(1-np.abs(age-.48)*1.65,0,1)
    light = (.49+.24*go+.22*punch+.17*opening)*st["seen"]
    radius = (.32+.095*go+.12*force+.145*opening)*(.13+.87*face)
    radius[:8] = (.32+.20*force+.35*st["hot"][:8]+.14*opening)*(.58+.42*face[:8])
    # The hats pick out a pair of bevels, never the entire board.
    off = e.air*max(0.,1-abs(f.audio.beat-.5)*5)
    glint = np.zeros(56)
    glint[rows[1+2*(b%4)]] = off
    dot, r = st["dot"], st["dist"]
    delta = radius[dot]-r
    lit = np.flatnonzero((delta>-.055) & (light[dot]>.024))
    n = dot[lit]
    rim = np.clip(1-np.abs(delta[lit])*11,0,1)
    body = np.clip(15*delta[lit],0,1)
    rgb[lit] += (body*light[n])[:,None]*base[n]
    shine = .29+.56*st["hot"]+.76*(1-face)+glint
    rgb[lit] += (rim*shine[n]*st["seen"][n])[:,None]*c["brass"]
    rgb *= s.light*(.21+.79*build)*alive

    # A live bass note crowns the new piece and two neighbours on the crowd side.
    crown = np.zeros(56)
    j = st["corner"]
    crown[j] = .39+.55*h.level+.44*st["click"]
    for axis in (2,4):
        crown[st["paths"][j,axis][1:3]] = (.83*st["click"],.47*st["click"])
    if s.drops>=2 and opening:
        crown[j^6] = .91
    if opening and s.since<1.:
        crown[st["root"]] = 1.35
    k = np.flatnonzero((crown[dot]>.01) & (r<.53+.28*h.level))
    rgb[k] += (alive*s.hero_light*(.38+.62*build)*crown[dot[k]])[:,None]*c["brass"]
    rgb[k] += ((r[k]<.39)*st["click"]*alive*s.hero_light*build)[:,None]*c["edge"]
