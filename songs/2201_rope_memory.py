"""Four bits across, four words deep. The front of the frame is a ferrite
memory sewn by hand. The lead writes short violet or sage chords of light.
A copper needle reads them back. On the kick the rings pinch the wire, on
a snap a word gets copied down the side of the rack. The drop rethreads it
in mid-read, exchanging rows for columns and leaving a ghost of the old
programme inside the machine."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "4 bit 9d api+e+6", "artist": "Aphex Twin", "bpm": 126.26, "seconds": 268}
SWATCHES = {"sage": "#2aff80", "violet": "#7211ff", "wire": "#ee602a",
            "read": "#daffce", "ink": "#4b10ad"}
KNOBS = {"aperture": Knob(1.,.45,1.48), "clock": Knob(1.,.4,2.)}
PADS = {"transpose": Pad("toggle","sage"), "invert": Pad("fire","violet")}
SEED = (9, 13, 14, 6)


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    post = cube.posts
    side = cube.rails & (abs(z)<abs(x))
    # Sixteen physical locations. The four horizontal and vertical strips
    # are the four rows, read clockwise from the top left.
    board = np.flatnonzero(cube.edges & ~side)
    row = np.where(post, np.where(x>0,1,3), np.where(y>0,0,2))[board]
    along = np.where(post,-np.sign(x)*y,np.sign(y)*x)[board]
    unit = np.clip(.5+along/(2*abs(along).max()),0.,.9999)*4
    col = unit.astype(int)
    rim = abs(unit-col.astype(np.float32)-.5)
    corner = np.flatnonzero(cube.corners & (z>0))
    quadrant = np.where(y>0,np.where(x>0,1,0),np.where(x>0,2,3))
    lane = (np.abs(cube.xyz)>1.25).sum(axis=1)>=2
    bus = np.flatnonzero(side)
    return dict(score=Score(), hero=Hero("lead",292,650), bass=Hero("bass",61,220),
                board=board, row=row, col=col, rim=rim, front=z[board]>0, outside=lane[board],
                corner=corner, diag=cube.diagonals[corner], corner_id=quadrant[corner],
                bus=bus, depth=(1-z[bus])*.5, pair=quadrant[bus], strand=lane[bus],
                word=np.array(SEED), written=np.zeros(4,np.float32), pen=3, read=0.,
                tick=0., kick=9., snap=9., note=9., pitch=.5, charge=0., latch=0,
                start=0, pop=9., side=0, mist=0.)


def tint(rgb,i,tone,amount):
    j = np.flatnonzero(amount>.01)
    if j.size:
        rgb[i[j]] += tone*amount[j,None].astype(np.float32)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",292,650),bass=Hero("bass",61,220),pen=3,read=0.,
                 kick=9.,snap=9.,note=9.,charge=0.,latch=0,tick=0.,start=0,pop=9.,side=0,mist=0.)
        v["word"][:] = SEED
        v["written"].fill(0.)
    h,sub = v["hero"], v["bass"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    sub.hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats, pop=0.)
        v["word"][:] = np.roll(v["word"],1)^np.array(SEED)
        v["written"][:] = 1.
    if f.pad["invert"].pressed:
        v["word"] ^= 15
        v["pop"] = 0.
    n = e.beats-v["start"]
    act = (s.scene+s.drops*2)%5
    flip = (n//8)%2
    change = ((n//16)%2==1) ^ bool(s.drops%2) ^ f.pad["transpose"].active
    v["tick"] += b
    v["pop"] += b
    v["note"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["side"] = (v["side"]+1+flip)%4
    k,a = v["kick"],v["snap"]
    fan = min(1.,max(0.,(11-v["pop"])/3))
    go = max(s.drive,fan)
    v["charge"] += (.6*sub.level+.4*e.rumble-v["charge"])*(1-np.exp(-b/.13))
    charge = v["charge"]
    v["mist"] = 1. if sub.note else v["mist"]*np.exp(-b/.45)
    v["written"] *= np.exp(-b/.88)
    # Each pitch is a four-bit word. Catch steps inside a continuous
    # tone as well as fresh attacks. A sustained note holds its row.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.14 and v["note"]>.28):
        v["pen"] = (v["pen"]+(-1 if flip else 1))%4
        v["pitch"],v["note"] = h.pitch,0.
        value = min(15,max(1,round(16*h.pitch)))
        if act==1:
            value ^= SEED[v["pen"]]
        elif act==3:
            value = (value>>1) | ((value&1)<<3)
        v["word"][v["pen"]] = value or 9
        v["written"][v["pen"]] = 1.
    if h.on:
        v["written"][v["pen"]] = max(v["written"][v["pen"]],.7*h.level)
    # The pointer steps on bass attacks, then coasts across quiet cells.
    if sub.note or e.kick:
        v["latch"] += 1+int(act==4)
    v["read"] += b*f.knob["clock"]*(.32+.70*go+.31*charge)
    scan = v["read"]+v["latch"]*.5
    if flip:
        scan = -scan
    row,col = v["row"],v["col"]
    r,q = (col,row) if change else (row,col)
    if act==2:
        q = (q+r)%4
    elif act==4:
        q = np.where(r%2,3-q,q)
    if flip:
        q = 3-q
    threaded = (v["word"][r] & (1<<q))!=0
    # A rear bank is only seen through the holes in the first.
    front, rim = v["front"],v["rim"]
    bank = np.where(front,threaded,~threaded & (q==int(scan)%4))
    live = v["written"][r]
    read = abs((q-.5-scan+2)%4-2)
    cell = np.clip((.81-read)*3.2,0,1).astype(np.float32)
    width = f.knob["aperture"]*(.245+.064*charge+.035*fan)
    bore = .112+.034*np.sin(2.4*v["tick"])-.105*e.thump
    ring = (rim<width) & (rim>bore)
    i = v["board"]
    hot = (.24+.29*go+.17*cell+.26*fan)
    sage = bank & ring
    violet = ~bank & ring & front & ((r+int(scan))%2==0)
    active = .45+.55*go
    if fan:
        # The loom skips every other shuttle. Green and violet exchange
        # rows in pairs, exposing an alternating set of black cavities.
        gate = ((row+col+int(v["pop"]*1.1))%2)==0
        sage &= gate | (~front)
        violet &= ~gate
    tint(rgb,i,c["sage"],sage*hot*np.where(front,1.,.45*go))
    tint(rgb,i,c["violet"],violet*(.34+.39*charge)*active)
    # Exposed wire through the empty core. A kick slams a second set of
    # violet rings through the opposite board, outside to inside.
    tint(rgb,i,c["wire"],v["outside"]*(rim<.45)*front*(.22+.22*cell)*(read<1.24))
    tint(rgb,i,c["ink"],(~front)*ring*(q==v["latch"]%4)*go*(.6+v["mist"]))
    crush = (abs(rim-(.34-.38*min(1.,k*1.32)))<.088) & (~bank | ~front)
    tint(rgb,i,c["violet"],crush*(front | (fan>.1))*go*max(0.,1-k)*.79)
    if fan:
        tint(rgb,i,c["sage"],(~front)*ring*(q==int(v["pop"]*2)%4)*fan*.78)
        tint(rgb,i,c["violet"],front*(rim<.185)*(~bank)*fan*.79)
    # A sharp hit transfers bits down the four depth rails. The bass
    # clocks a second train in the opposite direction on alternate bars.
    j,d,m = v["bus"],v["depth"],v["pair"]
    delta = abs(d-(.08+.89*a))
    line = (v["word"][v["side"]] & (1<<m))!=0
    signal = (delta<.12+.07*charge)*max(0.,1-a*.83)*active
    tint(rgb,j,c["sage"],line*signal)
    tint(rgb,j,c["violet"],(~line)*signal)
    tap = abs(d-(.85-.66*charge if flip else .15+.66*charge))
    tint(rgb,j,c["violet"],(tap<.067+.075*v["mist"])*go*(.36+.51*charge))
    tint(rgb,j,c["wire"],v["strand"]*(d<.22+.36*fan)*(m==v["side"])*(.42+.36*go))
    # Four address lamps. One diagonal means read and a box means write.
    j,addr = v["corner"],v["corner_id"]
    mark = addr==v["pen"]
    tint(rgb,j,c["violet"],v["diag"]*(.32+.52*go)*(addr==int(scan)%4))
    tint(rgb,j,c["wire"],(~v["diag"])*mark*(.35+.5*live.max()))
    if fan:
        tint(rgb,j,c["sage"],v["diag"]*(~mark)*fan*.73)
    dim = .17+.83*min(1.,max(0.,s.togo/8))
    rgb *= s.light*dim
    # The newest word is printed as bright centres, with dark spacers.
    show = front*(rim<.189)*live*s.hero_light
    tint(rgb,i,c["read"],show*threaded*.81)
    tint(rgb,i,c["violet"],show*(~threaded)*.92)
    tint(rgb,j,c["read"],mark*v["diag"]*v["written"][v["pen"]]*s.hero_light*.85)
    rgb *= min(1.,.18+3.5*f.energy)
