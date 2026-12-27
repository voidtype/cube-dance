"""Two ribbon microphones, a generation apart. One brass grille takes the line and
the rose one answers in the shape the first remembers. In the chorus the ribbons
lift out of the cases, join in a champagne knot and sway over the audience.
The second time the ribbons cross and the two microphones exchange voices."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Unforgettable", "artist": "Natalie Cole;Nat King Cole", "bpm": 171.34, "seconds": 211}
SWATCHES = {"brass": "#ffad35", "rose": "#ff5089", "silk": "#ffebba", "velvet": "#9a2369"}
KNOBS = {"sway": Knob(1, 0, 1.65), "grille": Knob(1, .65, 1.4)}
PADS = {"together": Pad("hold", "silk"), "trade": Pad("fire", "rose")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).astype(np.float32).T
    cross = np.abs(x) < np.abs(z)
    front = z > .7
    stands = np.flatnonzero(cube.posts & front)
    stage = np.flatnonzero(cube.rails & cross & front & (y<0))
    mounts = np.flatnonzero(cube.corners & front)
    drape = np.flatnonzero(cube.rails & ~cross)
    return dict(score=Score(fade=False), hero=Hero("voice", 245, 895), x=x, y=y, z=z,
                stands=stands,
                crown=np.flatnonzero(cube.rails & cross & front & (y>0)),
                stage=stage,
                drape=drape,
                mounts=mounts, right=(x[stands]>0).astype(int),
                metal=[(x[i]>0).astype(int) for i in (stage,drape,mounts,stands)],
                pole=np.abs(x)+z > 1.88, time=0., beat=0., last=9., solo=0,
                pitch=np.array([.42,.42]), ring=np.zeros(2), hum=np.zeros(2),
                duet=0.,  return_at=0.,
                k=9., brush=9., start=0, take=0, swap=0)


def velvet(d, radius):
    return np.clip((radius-np.abs(d))*24+.5, 0, 1)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",245,895), time=0., beat=0., last=9., solo=0,
                 duet=0., return_at=0., k=9., brush=9.,
                 start=0, take=0, swap=0)
        v["pitch"][:], v["ring"][:], v["hum"][:] = .42, 0., 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["time"] += b
    t = v["time"]
    if s.drop:
        v.update(start=e.beats, take=s.drops)
        if f.track and f.track.phrase:
            v["take"] = sum(p.kind == "chorus" and (not j or f.track.phrases[j-1].kind != "chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    count = e.beats-v["start"]
    joined = (f.track.phrase.kind == "chorus" if f.track and f.track.phrase else s.storm>.62)
    joined = joined or f.pad["together"].held or s.since < 9
    bloom = max(0.,min(1., (12-s.since)/4))
    v["duet"] += (float(joined)-v["duet"])*(1-np.exp(-b/(.9 if joined else 4)))
    duet = v["duet"]
    v["k"] = 0. if e.kick else v["k"]+b
    v["brush"] = 0. if e.snap else v["brush"]+b
    v["beat"] += (e.rumble-v["beat"])*(1-np.exp(-b/.42))
    low = v["beat"]
    # Slow phrasing over a double-time grid. A rest hands the line over,
    # leaving the other grille at the pitch of its last syllable.
    v["last"] += b
    if f.pad["trade"].pressed:
        v["swap"] ^= 1
        v["solo"] ^= 1
    v["ring"] *= np.exp(-b/1.42)
    if h.note or (h.on and abs(h.pitch-v["pitch"][v["solo"]])>.23 and v["last"]>.56):
        if v["last"] > 2.6 or t >= v["return_at"]:
            v["solo"] ^= 1
            v["return_at"] = t+12
        who = v["solo"]
        v["pitch"][who], v["ring"][who] = h.pitch, 1.
        if joined:
            v["ring"][1-who] = .72
            v["pitch"][1-who] = 1-h.pitch
        v["last"] = 0.
    who = v["solo"]
    v["hum"] += (v["pitch"]-v["hum"])*(1-np.exp(-b/.65))
    if h.on:
        v["ring"][who] = max(v["ring"][who], h.level*.87)
    swap = (v["take"]>=2 and s.since>3) ^ bool(v["swap"])
    brass, rose = (c["rose"],c["brass"]) if swap else (c["brass"],c["rose"])
    if "paint" not in v:
        v["paint"] = [[np.array(pair)[idx] for idx in v["metal"]]
                      for pair in ((c["brass"],c["rose"]),(c["rose"],c["brass"]))]
    foot, lining, brasswork_tone, metal = v["paint"][int(swap)]
    silk = c["silk"]
    arc = np.sin(t*np.pi/16)*f.knob["sway"]
    go = .38+.62*s.drive
    x,y,z = v["x"],v["y"],v["z"]
    # Footlights double as weighted feet of the stands. The kick rocks the
    # bases towards each other and the double bass lengthens the reflections.
    i = v["stage"]
    a = x[i]
    tap = np.exp(-v["k"]/.77)
    u = np.abs(a)-.67+.43*tap+.13*arc*np.sign(a)
    if count//16%2:
        u += .2*low
    brasswork = velvet(u,.13+.12*low+.07*duet)
    rgb[i] += (brasswork*(.37+.3*go+.24*tap))[:,None]*foot
    rgb[i] += (velvet(u+.05,.038)*(.24+.65*tap))[:,None]*silk
    if duet>.02:
        rgb[i] += (duet*velvet(a+.24*arc,.12+.1*low)*(.42+.45*h.level))[:,None]*silk
    # Pleated wings draw back on the brushes, exposing a second gold hem.
    i = v["drape"]
    back = 1-z[i]
    brush = np.exp(-v["brush"]/1.1)
    pleat = (back*(2.45+.33*arc)+.38*brush+.17*np.sign(y[i])*arc)
    curtain = velvet(pleat-np.rint(pleat), .14+.032*duet)
    length = .68+.56*go+.47*duet+.16*low
    hem = velvet(back-length+.36*brush,.097+.045*bloom)
    rgb[i] += (curtain*(back<length)*(.34+.21*go+.31*duet))[:,None]*c["velvet"]
    rgb[i] += (hem*(.38+.34*brush+.22*duet))[:,None]*lining
    i = v["mounts"]
    lit = np.where(y[i]<0, ~f.cube.diagonals[i], f.cube.diagonals[i] & (duet>.22))
    rgb[i] += (lit*(.34+.23*tap+.31*duet))[:,None]*brasswork_tone
    rgb *= (.33+.67*min(1.,s.togo/8))*(.8+.27*duet)

    # Ribbed cases with one bright moving filament inside each. The grille
    # moves with the vowel while the narrow stem stays planted at the foot.
    i = v["stands"]
    right = v["right"]
    level, pitch = v["ring"][right], v["hum"][right]
    head = .13+.5*(pitch-.42)+.19*arc*np.where(right,1.,-1.)+.12*duet
    # The listening microphone lowers between vocal turns. During a long
    # refrain both lean into the knot, then split apart for the next phrase.
    active = (right == who)
    head += (1-duet)*(.34*active-.24) + duet*.19*np.cos(t*np.pi/8)
    d = (y[i]-head)/f.knob["grille"]
    mesh = velvet(d,.37+.038*level)
    ribs = velvet(d*6.2-np.rint(d*6.2), .295)
    pole = v["pole"][i] & (d<-.41)
    rim = velvet(np.abs(d)-.38,.04)
    gain = .28+.14*active+.33*level+.22*duet+.16*bloom
    rgb[i] += ((ribs*mesh+rim)*gain + pole*(.28+.25*go))[:,None]*metal
    voice = velvet(d-.4*(pitch-.5),.065+.055*level)
    rgb[i] += (voice*(.24+.83*level)+rim*.36*level)[:,None]*silk
    # The ribbons initially reach only part way. On the first downbeat they
    # touch and hold. The return duet pulls them right through one another.
    i = v["crown"]
    a = x[i]
    knot = .27*arc*duet
    if v["take"] >= 2 and joined:
        knot += .51*np.sin(min(1.,s.since/6)*np.pi)
    if joined and count//32%2:
        knot += .26*np.sin(t*np.pi/6)
    knot = np.clip(knot,-.58,.58)
    for j, (sign, colour) in enumerate(((-1, brass), (1, rose))):
        end = .68-.31*v["ring"][j]-.12*v["hum"][j]
        reach = end*(1-duet)-.055*duet
        u = sign*(a-knot)
        if joined and v["take"]>=2:
            u += .15*np.sign(y[i]-1.)*np.sin(t*np.pi/4)
        ribbon = np.clip((u-reach)*22+.5,0,1)
        shine = velvet(u-reach,.062+.044*duet)
        rgb[i] += (ribbon*(.34+.35*v["ring"][j]+.38*duet))[:,None]*colour
        rgb[i] += (shine*(.41+.58*v["ring"][j]))[:,None]*silk
    rgb[i] += (velvet(a-knot,.1+.105*h.level)*max(duet,bloom))[:,None]*silk
    rgb *= (.46+.54*min(1.,s.togo/7))*(1+.24*bloom)*min(1.,.23+f.energy*3.8)
