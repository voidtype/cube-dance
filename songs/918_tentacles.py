"""Eight severed cables. Four swing down the uprights and trail along the floor.
Four more are thrown back over the rafters. Blue-violet arcs jump off the copper
as each growl jerks a new pair of cyan tips. They all find metal together and
the kicks send current back up the wires. A snare tears the joints open.
Second connection crosses the feeds, pulling the plugs out in diagonal pairs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Tentacles", "artist": "Noisia", "bpm": 172.04, "seconds": 191}
SWATCHES = {"arc": "#03faff", "live": "#1942ff", "bruise": "#7617ff", "tip": "#ccffff"}
KNOBS = {"whip": Knob(1, .25, 1.9), "voltage": Knob(1, .4, 1.5)}
PADS = {"ground": Pad("hold", "arc"), "rip": Pad("fire", "bruise")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Four hooks per tier. The lower wires turn the corner towards the footlights.
    long = cube.posts | (cube.corners & (y<0)) | (cube.rails & (y<0))
    along = np.minimum(np.abs(x),np.abs(z))
    drop = np.where(cube.posts, .5-.5*y, 1+.5*(1-along))
    roof = np.where(np.abs(x)<np.abs(z), .5*np.abs(x), 1-.5*np.abs(z))
    index = ((x>0)+2*(z<0)+4*(~long)).astype(np.intp)
    lane = np.zeros(cube.n, np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.uniform(-1,1)
    return dict(hero=Hero("bass",82,302), score=Score(), cable=index,
                u=np.where(long,drop/1.5,roof).astype(np.float32),
                front=np.where(z>.68,1.,np.where(z>0,.53,.22)).astype(np.float32),
                lace=cube.diagonals, joint=cube.corners, lane=lane,
                speck=cube.rng.random(cube.n).astype(np.float32),
                freq=np.array([.51,.83,.49,.63,.72,1.07,.59,.94]),
                pos=np.linspace(.22,.87,8), speed=np.zeros(8), surge=np.zeros(8),
                time=0., bang=9., rip=9., lock=0., note=0, base=0, second=False,
                low=0., kick=0, rng=cube.rng)


def render(f, rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("bass",82,302), bang=9., rip=9., lock=0., base=0,
                  second=False, note=0, low=0., kick=0)
        st["speed"][:] = st["surge"][:] = 0
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        st.update(base=e.beats, second=s.drops>1, lock=1., kick=0)
        if f.track and f.track.phrase:
            st["second"] = any(p.kind=="chorus" and p.time < f.track.phrase.time-1
                               for p in f.track.phrases)
        st["surge"][:] = 1
    n = e.beats-st["base"]
    bank, reverse = n//8%2,n//16%2
    scene = (s.scene+2*st["second"])%4
    st["time"] += b
    t = st["time"]
    strike = s.drop or e.kick
    st["bang"] = 0. if strike else st["bang"]+b
    st["rip"] = 0. if e.snap or f.pad["rip"].pressed else st["rip"]+b
    if strike:
        st["kick"] += 1
    k, a = st["bang"], st["rip"]
    first = np.clip((11-s.since)/3,0,1)
    active = max(s.drive, first)
    lock = max(first, float(f.pad["ground"].held), float(s.storm>.6 and s.drops>0)*active)
    st["lock"] += (lock-st["lock"])*(1-np.exp(-b/.55))
    build = np.clip(1-s.togo/16,0,1)
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.12))
    bass = st["low"]
    # The rasp grabs one hanging lead and the opposite roof wire.
    st["surge"] *= np.exp(-b/.68)
    if h.note or f.pad["rip"].pressed:
        st["note"] += 1
        pick = (0,5,1,4)[st["note"]%4]
        grab = [pick,pick^5,pick^2]
        st["surge"][grab] = 1.
        st["speed"][grab] += st["rng"].uniform(-1.15,1.15,3)*f.knob["whip"]
    # Each loose end swings at a different rate with a damped spring at the socket.
    j = np.arange(8)
    loose = .51+(.26*np.sin(t*st["freq"]+j)+.14*np.sin(2.21*t+j*3.3))*f.knob["whip"]
    target = loose*(1-build)+(.48+.038*np.cos(4*t+j))*build
    if e.snap:
        st["speed"] += st["rng"].uniform(-.95,.95,8)
    step = min(.13,b)
    st["speed"] += (target-st["pos"])*step*13
    st["speed"] *= np.exp(-step*3)
    st["pos"] = np.clip(st["pos"]+step*st["speed"],.08,.94)
    # Metal catches the tips at the elbows. The next bank pulls free on the snare.
    socket = np.where(j<4,.666,.5)
    diag = (j+j//2+j//4)%2
    pull = diag == (st["kick"]+bank)%2
    if scene==1:
        pull = (j<4) == bool(bank)
    if scene==3:
        pull = j%2 == reverse
    yank = .42*max(0.,1-a)**2*pull*min(1.,s.since/1.25)
    if st["second"]:
        socket += np.where(diag,1,-1)*.24*min(1.,s.since/1.3)*np.cos(s.since*1.55)
    end = st["pos"]*(1-st["lock"])+(socket-yank)*st["lock"]
    wire,u,lane = st["cable"],st["u"],st["lane"]
    gap = end.astype(np.float32)[wire]-u
    hit = st["surge"].astype(np.float32)[wire]
    power = .44+.34*active+.20*first
    # The terminal is solid. Behind it there's bare insulation, then the broken strands.
    radius = .046+.031*hit+.031*bass+.018*first
    stub = np.abs(gap)<radius
    sleeve = (gap>radius+.034)&(gap<radius+.084+.133*bass+.034*first)
    strand = (lane>.12) | (hit>.68) | ((first>.8) & (lane>-.28))
    plasma = (np.abs(gap-.085*lane)<radius+.055)*(st["speck"]>.79)
    # Pulse propagates along the actual length to the tip, reflecting back after it hits.
    offset = (st["second"]*diag*.22 if not bank else (j%2)*.14).astype(np.float32)
    wave = 1.65*(k-offset[wire])
    dist = u if reverse else gap
    current = (np.abs(dist-wave)<.094)*(gap>-.025)*max(0.,min(1.,1.35-k))*active
    # The clap breaks the arc into fingers splayed across separate strips and corner Xs.
    spread = np.abs((gap+lane*(.075+.19*a))-.48*a)
    fork = (spread<.068)*(lane<.55)*max(0.,1-a)*(.55+.45*active)
    joint = st["joint"] & (st["lace"] == bool(bank))
    burn = joint*max(0.,1-1.4*a)*(.46+.37*active)
    # Separate the rear pair from the bright front silhouette between volleys.
    away = np.where((st["front"]<.3) & (lane<.24), .26+.35*first, 1.).astype(np.float32)
    shine = st["front"]*away*(1-.74*build**2)*f.knob["voltage"]
    hot = stub*power*(.58+.32*hit)+plasma*(.08+.35*h.level)+current*.61
    cold = sleeve*strand*power*.83
    tip = (np.abs(gap)<.034)*(.22+.59*hit+.18*first)
    cut = (fork*.94+burn)*s.light
    for channel in range(3):
        rgb[:,channel] = shine*((hot*c["arc"][channel]+tip*c["tip"][channel])*s.hero_light
                                +cold*c["live"][channel]*s.light+cut*c["bruise"][channel])
    np.minimum(rgb,.74+.11*first,out=rgb)
    rgb *= min(1.,.24+3.3*f.energy)
