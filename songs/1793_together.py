"""Two fugitives on the moor. Slate and rust pull opposite ways around a front
corner. A pitched cry tugs the silver chain tight and throws them back.
The kick leaves paired prints, the snare cracks the chain down the sides and
the sub bends the heather. At the drop they run in step, each on a different
strand of the truss. Later their shadows catch up and run through them."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Together", "artist": "Mefjus", "bpm": 172.0, "seconds": 284}
SWATCHES = {"slate": "#399aff", "rust": "#ff500e", "silver": "#dff8ff",
            "moor": "#213d9f", "clay": "#b72a08"}
KNOBS = {"stride": Knob(1, .4, 1.7), "chain": Knob(1, .45, 1.35)}
PADS = {"yank": Pad("fire", "silver"), "tandem": Pad("hold", "slate")}


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32)/1.3).T
    rad = np.maximum(abs(x), abs(y))
    u, v = x/rad, y/rad
    around = np.where(abs(v) > abs(u), np.where(v < 0, 1+u, 5-u),
                      np.where(u > 0, 3+v, 7-v))*.5
    depth = cube.rails & (abs(z) < .78)
    rim = np.flatnonzero(~depth)
    i = np.flatnonzero(depth)
    # A runner can pass his mate without mixing colours on the same strip.
    return dict(score=Score(), hero=Hero("lead", 310, 890), rim=rim, u=around[rim],
                outer=rad[rim]>.89, face=z[rim]>0, lane=abs(z[rim])>.89,
                side=i, d=(1-z[i])*.5, cross=(x[i]*y[i]>0),
                wind=(x*2.4+y*1.65+z*2.1), low=(y<-.8)&(z>-.5)&(~cube.diagonals),
                step=0., run=0., jerk=8., hit=8., split=8., verse=0,
                trail=np.zeros_like(cube.xyz, dtype=np.float32), tug=0., flight=0., start=0, clock=0., bass=0.)


def render(f, rgb):
    a, c = f.state, f.colour
    if f.discontinuity:
        a["trail"].fill(0)
        a.update(step=0., run=0., hit=8., split=8., jerk=8., flight=0., tug=0.,
                 start=0, verse=0, clock=0., bass=0., hero=Hero("lead", 310, 890))
    h = a["hero"]
    s = a["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        a.update(start=e.beats, flight=1., tug=0.)
        a["verse"] = s.drops
        if f.track and f.track.phrase:
            a["verse"] = max(s.drops, sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                         for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.08))
        a["run"] = a["step"] = .5 if a["verse"]%2 else 1.5
    n = e.beats-a["start"]
    burst = np.clip((12-s.since)/3, 0, 1)
    drive = max(s.drive, burst)
    go = bool(s.storm>.62 or burst or f.pad["tandem"].held)
    flip = -1 if (a["verse"]%2==0) ^ f.reverse else 1
    act = (s.scene + max(0,a["verse"]-1))%4
    a["clock"] += dt
    a["hit"] = 0. if e.kick or s.drop else a["hit"]+dt
    a["split"] = 0. if e.snap or s.drop else a["split"]+dt
    a["jerk"] += dt
    if h.note or f.pad["yank"].pressed:
        a["jerk"] = 0.
        a["tug"] += .10+.11*h.pitch
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-dt/.17))
    bass, t = a["bass"], a["clock"]
    cry = max(np.exp(-a["jerk"]/.43), .65*h.level)
    # A long stride on a kick, then a little free flight. In the verses
    # the chain catches on each corner and neither gets far past it.
    move = 0 if f.freeze else flip*f.knob["stride"]
    a["flight"] += (go-a["flight"])*(1-np.exp(-dt/.46))
    free = a["flight"]
    if e.kick or (e.beat and a["hit"]>.8):
        a["step"] += move*(.18+.10*drive)*(.5+.5*free)
    pull = a["tug"]*(1-np.exp(-dt/.16))
    a["tug"] -= pull
    pace = .10+.10*drive+free*(.14+.08*(act==2))
    a["step"] += move*(dt*pace+pull)
    a["run"] += (a["step"]-a["run"])*(1-np.exp(-dt/.21))
    x = a["run"]
    snag = x-.147*np.sin(2*np.pi*x)
    centre = snag+(x-snag)*free
    reach = (.23+.37*abs(np.sin(2.4*t))+.18*cry)*f.knob["chain"]
    reach *= 1-.76*max(0,1-abs(a["jerk"]-.42)*3)
    span = reach*(1-free)+(.047+.05*cry)*free
    if s.togo<8:
        span *= .38+.62*max(0,s.togo/8)
    # Wind in torn banks below them. Each footprint punches out a black
    # middle as it gets wider. The next pair start on the opposite foot.
    q = a["wind"] + .6*np.sin(1.3*t+a["wind"]*.7)-.72*t
    grass = (np.sin(4*q)>.76-.36*bass)*a["low"]
    rgb += c["moor"]*(grass*(.24+.38*drive+.48*bass))[:,None]
    i, front = a["rim"], a["face"]
    u = a["u"]
    if go and act in (1,3):
        u = np.where(front,u,4-u)
    dist = u-centre
    dist -= 4*np.rint(dist*.25)
    if a["hit"] < 1.1:
        k = a["hit"]
        foot = abs(dist+flip*(.23+.94*k))
        print_ = front & (foot < .17+.20*k) & (foot > .19*k)
        rgb[i[print_]] += c["rust" if n%2 else "slate"]*((1-k/1.1)*(.32+.45*drive))
    # Project the snap through the four depth beams. During the second
    # run the far chain rebounds and the pair on the floor lead the way.
    j, d = a["side"], a["d"]
    if n//8%2:
        d = np.where(a["cross"], d, 1-d)
    wake = abs(d-(.31+.37*bass))
    rgb[j[wake<.045+.084*drive]] += c["moor"]*(.39+.83*bass)
    if a["split"]<1:
        r = a["split"]
        crack = abs(d-(.12+.92*r))
        rgb[j[crack<.113]] += c["slate"]*((1-r)*(.50+.72*drive))
        rgb[j[crack<.06]] += c["silver"]*((1-r)*.75)
    # Long torn shadows behind both coats. Opposite footprints become a
    # second couple at the drop, then separate into two different gaits.
    shadow = .18+.14*drive+.25*bass+.12*burst
    twin = go or (drive>.65 and n//16%2)
    back = .27+.24*drive+.19*burst
    for offset in ([0,2] if twin else [0]):
        gap = dist if not offset else dist-2*np.sign(dist)
        if offset and act==3:
            gap = np.where(front,-gap,gap)
        for side, coat, shade in ((1,"slate","moor"),(-1,"rust","clay")):
            leg = side * (-1 if n//8%2 else 1)
            lane = a["outer"] if leg>0 else ~a["outer"]
            dd = gap-leg*span
            behind = -dd*(flip if free>.5 else leg)
            tail = front & (behind>.13)&(behind<shadow+.15)&lane
            rgb[i[tail]] += c[shade]*(.58+.37*drive)
            wide = .116+.046*drive+.06*burst+.03*cry
            body = (abs(dd)<wide)&(lane | (span>wide))
            body &= front | (a["lane"] & (go or (drive>.58 and n//8%2==0)))
            weight = np.where(front[body],1.,back)
            rgb[i[body]] = c[coat]*weight[:,None]*(.82+.29*drive+.22*cry)
        # The bright link is sparse when slack and rigid when stretched.
        link = front & (abs(gap)<span+.032)&(a["lane"] | ((cry>.72)&(abs(gap)<.12)))
        if free>.5:
            link &= abs(gap)<.044+.049*cry
        else:
            link &= (np.cos(32*gap)>-.28)|(cry>.62)
        hot = (.29+.52*cry+.18*burst)*s.hero_light
        rgb[i[link]] = c["silver"]*hot
    # A short exposure softens fast passing highlights at the corners.
    a["trail"] += (rgb-a["trail"])*(1-np.exp(-dt/.094))
    rgb[:] = a["trail"]
    rgb *= min(1.,.12+3.4*f.energy)*s.light*(.26+.74*np.clip(s.togo/8,0,1))
