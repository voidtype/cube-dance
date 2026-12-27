"""A cliff of blue ice split into three upright plates. The pitched part exposes a bright
seam inside it, and each snare drives a black fault down from the top. Green pack ice buckles
under the kick. At the drop the plates tip out, fall in succession and rise as separate bergs.
Later the middle goes first and the last impact breaks each plate into smaller floes."""
import numpy as np
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Break It All Apart - Break Remix", "artist": "Blu Mar Ten, Break", "bpm": 174.0, "seconds": 400}
SWATCHES = {"ice": "#355eff", "sun": "#d9f8ff", "depth": "#2319bb", "brine": "#357768",
            "fresh": "#48dcff"}


def setup(cube):
    x, y, z = cube.xyz.T / 1.3
    # The visible side posts each carry three longitudinal strips. Each can shear separately.
    wall = np.flatnonzero((z>.74) & (y>-.76) & ~cube.corners)
    a, b, d = x[wall], y[wall], z[wall]
    roof = cube.rails[wall] & (abs(a)<.78)
    # On each post there is one rear strip, an inner front and an outer front.
    strip = np.where(d<.88, 0, np.where(abs(a)<.88, 1, 2))
    plate = np.where(roof, 1+np.sign(a)*(abs(a)>.27), strip).astype(int)
    fault = np.where(roof, 1.9-abs(a), b+.8).astype(np.float32)
    bevel = .055*np.sign(a)*plate + .09*np.sin(a*23+d*17) + .035*np.sin(b*11)
    snow = np.where(roof, np.cos(19*a-4*b),np.cos(b*16+d*44))
    sea = np.flatnonzero((y<-.71) & ~cube.corners)
    bank = np.flatnonzero(cube.corners & (z>.70))
    ribs = np.flatnonzero((z<.74) & ((y>.76) | cube.posts) & ~cube.corners)
    return dict(score=Score(), song=Hero("lead", 333, 890), wall=wall, x=a, roof=roof,
                plate=plate, fault=fault, bevel=bevel.astype(np.float32), snow=snow, sea=sea,
                span=x[sea], aft=1-z[sea], bank=bank, right=x[bank]>0, high=y[bank]>0,
                cross=cube.diagonals[bank], outer=z[bank]>.91,
                ribs=ribs, deep=np.where(cube.posts[ribs], 2.7-y[ribs],1-z[ribs]),
                wing=x[ribs]>0, clock=0., first=0, split=9., pound=9., lean=1,
                level=0., key=1, sung=9., tongue=0., fissures=[], break_no=0)


def add(rgb, idx, colour, v):
    v = np.asarray(v, np.float32)
    for k in range(3):
        rgb[idx,k] += v*colour[k]


def cut(d, width):
    return np.clip(.5+(width-abs(d))*37, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["song"]
    s = st["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(clock=0., first=0, split=9., pound=9., sung=9., level=0., fissures=[], break_no=0)
    if s.drop:
        st.update(first=e.beats, fissures=[], break_no=s.drops)
        if f.track and f.track.elapsed is not None:
            st["break_no"] = 1+sum(p.kind=="chorus" and q.kind!="chorus" and q.time<f.track.elapsed
                                    for p,q in zip(f.track.phrases,f.track.phrases[1:]))
    order = st["break_no"]
    n = e.beats-st["first"]
    tilt, halves, scene = (1 if n//8%2 else -1), n//16%2, (n//32+order)%4
    st["clock"] += db
    t = st["clock"]
    st["level"] += (e.rumble-st["level"])*(1-np.exp(-db*8))
    bass = st["level"]
    st["pound"] = 0. if e.kick or s.drop else st["pound"]+db
    if e.snap:
        st["split"], st["lean"] = 0., -st["lean"]
        st["fissures"] = [(t, st["lean"])] + st["fissures"][:2]
    else:
        st["split"] += db
    st["sung"] += db
    if h.note:
        st.update(sung=0., key=min(2,int(3*h.pitch)), tongue=1.8*h.pitch)
    kick, snap = st["pound"], st["split"]
    crash = np.clip((13-s.since)/5,0,1)
    go = max(s.drive, crash)
    sea, x, aft = st["sea"], st["span"], st["aft"]
    # Uneven floor of pack ice. A hammer blow forces the two halves apart.
    heave = abs(x+.17*np.sin(t*.9+4*aft)) + .48*aft
    under = cut(heave-.62*bass-.2, .24+.21*bass)
    add(rgb,sea,c["brine"],under*(.54+.55*bass)*(aft<1.12))
    if kick<1.15:
        wave = heave if not halves else abs(x)+.25*(2-aft)
        add(rgb,sea,c["fresh"],cut(wave-kick*1.95,.34)*(aft<1.31)*go*(1.16-.5*kick))
    # Roof and front staves of the cliff. Make actual black gaps in lit material.
    wall, p, x = st["wall"], st["plate"], st["x"]
    fault, bevel = st["fault"], st["bevel"]
    elapsed = s.since
    free = order>0 and (s.storm>.69 or elapsed<14)
    if free:
        rank = ((0,1,2),(1,0,2),(2,1,0),(0,2,1),(1,2,0))[(order-1)%5]
        age = np.maximum(0., elapsed-.53*np.array(rank))
        fall = np.minimum(1., age**2*.77)
        rebound = np.maximum(0.,age-1.18)
        shift = fall*(.66 + .68*np.cos(rebound*2.9)*np.exp(-rebound*.53))
        shift += (.11+.17*bass)*np.sin(.97*t+np.arange(3)*2.09)*np.minimum(1.,age)
        roll = .23*x*tilt*np.sin(t*1.46)
        y = fault + shift.astype(np.float32)[p] + roll + bevel
        size = .73 if order<4 else .49
        berg = (y/size + .31*p + .14*tilt*x) % 1
        face = (berg<.69) & (y<2.55)
        ridge = (berg<.14) & face
    else:
        y = fault + bevel + .1*x*tilt
        face = (y>.57-.55*bass) & (y<2.1+.23*np.sin(t*.53))
        ridge = (st["snow"]>.68) & face
    # One dark fissure per snare, branching where it meets a strip joint.
    fracture = np.zeros_like(fault)
    for born, direction in st["fissures"]:
        age = t-born
        if age < 3:
            q = fault + bevel + .22*direction*x - (2.48-1.7*min(age,1.1))
            fracture = np.maximum(fracture,cut(q,.13+.06*go)*min(1.,3-age))
    if order==0 and s.opened<24 or s.calm>6:
        # Leave a single exposed stratum in the quiet. The seam can still cross the gaps.
        width = 0 if s.calm>6 or s.opened<8 else 1
        face = face & (((p-st["key"])%3)<=width)
    body = face*(1-fracture)
    add(rgb,wall,c["ice"],body*(.29+.21*go+.58*crash)*(.84+.16*st["snow"]))
    add(rgb,wall,c["sun"],ridge*body*(.17+.45*crash))
    if snap<1.22:
        bright = cut(fault+bevel+.22*st["lean"]*x-2.22+1.7*snap,.105)
        add(rgb,wall,c["fresh"],bright*(.55+.64*go))
    # Bass compresses the bases. Kick launches the floating blocks up against the shelf.
    add(rgb,wall,c["depth"],cut(y-.46,.16+.32*bass)*(.34+.5*go)*(1-fracture))
    if kick<.83:
        add(rgb,wall,c["fresh"],cut(fault+bevel-kick*2.1,.24)*go)
    # The lit facets on each corner switch from outline to interior as pieces peel off.
    high, right, cross = st["high"], st["right"], st["cross"]
    side = right==(st["lean"]>0)
    cap = (side != cross) & high if free else (high & ~cross & side)
    add(rgb,st["bank"],c["ice"],cap*(.35+.31*go+.45*crash)*st["outer"])
    foot = ~high & (right==(tilt>0)) & (cross if halves else ~cross)
    add(rgb,st["bank"],c["brine"],foot*(.61+.51*bass)*st["outer"])
    if kick<.52:
        add(rgb,st["bank"],c["fresh"],(~high & cross & st["outer"])*go*(1-kick*1.8))
    if snap<.55 and (halves or free or scene==2):
        add(rgb,st["bank"],c["sun"],(high & cross & ~side & st["outer"])*go*(1-snap*1.7))
    if crash>0:
        # The crown shears from the base, with the two halves striking in succession.
        shards = (high & cross) | (~high & ~cross & (right==(order%2==0)))
        add(rgb,st["bank"],c["fresh"],shards*crash*(.79+.18*e.thump))
        plunge = cut(fault+bevel+shift.astype(np.float32)[p]-1.53,.38)
        if order>=5:
            # Two curling edges slam inwards across the lintel, then race back out.
            lip = .77*abs(np.cos(elapsed*1.8))
            plunge = np.where(st["roof"], cut(abs(x)-lip,.19), plunge)
            rgb[wall[st["roof"]]] *= .42
        add(rgb,wall,c["sun"],plunge*crash*.94)
    ribs = st["deep"]
    if go>.24 and (s.opened>=16 or order):
        split = cut(ribs-2.8*snap,.43)*(st["wing"]==(st["lean"]>0))
        shelf = cut(ribs-(.27+1.42*bass),.35+.14*(scene==2))
        add(rgb,st["ribs"],c["depth"],shelf*go*.84*(st["wing"]!=(tilt>0)))
        add(rgb,st["ribs"],c["ice"],split*go*.85)
    live = min(1.,f.energy*3.6)
    dim = .12+.88*np.clip((s.togo-.5)/10,0,1)**1.4
    rgb *= s.light*live*dim*(1-.27*h.shine)
    # A note lights one entire plane from the inside. A narrow white seam advances ahead of it.
    hot = (p==st["key"])
    seam = cut(abs(x)*.61+fault+bevel-.43-st["tongue"]-.32*min(1.,st["sung"]),.14)
    flare = (hot*body*(.15+.95*h.level)+seam*(.23+.84*h.level))*(1-.6*fracture)
    add(rgb,wall,c["sun"],flare*s.hero_light*live)
