"""Echo Loss. A theatre thunder run folds down the front in two halves.
An iron ball is the hole between bronze lips. Every pitched knock lights
one joint and the empty trough rings in successively shorter blue copies.
Five balls break loose at the drop. The second run kicks off the floor
and bounces back up the timbers, with the rear pair falling against it.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Echo Loss", "artist": "Reso", "bpm": 172.0, "seconds": 254}
SWATCHES = {"wood": "#c4480b", "brass": "#ff951e", "ring": "#5563ff", "lip": "#ffedb1"}
KNOBS = {"slope": Knob(1., .5, 1.7), "echo": Knob(1., .1, 1.6)}
PADS = {"release": Pad("fire", "brass"), "rebound": Pad("toggle", "ring")}


def setup(cube):
    x,y,z = (cube.xyz / 1.3).T
    depth = cube.rails & (np.abs(z)<np.abs(x))
    # Each trough starts halfway across the ceiling and ends below that point.
    # Give a joint its own short length, so a ball rolls across the lacing.
    d = np.where(cube.posts, 1-.5*y, np.where(y>0, .5*np.abs(x), 2-.5*np.abs(x)))
    d = np.where(cube.corners, np.where(y>0,.5,1.5)+.29*(np.abs(x)-np.abs(y)), d)
    d = d.astype(np.float32)
    tracks = []
    for side,face in ((1,1),(-1,1),(-1,-1),(1,-1)):
        i = np.flatnonzero(~depth & (x*side>=0) & (z*face>0))
        tracks.append((i, d[i], (np.abs(z[i])>.96) & ~cube.diagonals[i] & ((d[i]*5)%1>.43), (d[i]*3)%1))
    j = np.flatnonzero(depth)
    return dict(score=Score(), hero=Hero("lead",295,695), tracks=tracks,
                beams=(j,(1-z[j])*.5, (x[j]>0), (y[j]>0)), pos=0., kick=9.,
                snap=9., spill=99., knock=9., start=0, count=0, bass=0., push=0.,
                key=0, pitch=.5, joint=np.full(4,9.))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(pos=0.,kick=9.,snap=9.,spill=99.,knock=9.,push=0.,start=0,
                 count=0,bass=0.,hero=Hero("lead",295,695))
        v["joint"][:] = 9.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop or f.pad["release"].pressed:
        v.update(pos=2.15 if s.drops>=2 else .48,spill=0.,start=e.beats,push=0.)
    else:
        v["spill"] += b
    n = e.beats-v["start"]
    rush = max(0.,min(1.,(10-v["spill"])*.5))
    go = max(s.drive,rush)
    full = max(rush, s.storm if s.drops else 0.)
    flip = (n//8)%2
    act = (n//32)%3
    bounce = (s.drops>=2 or act==2) != f.pad["rebound"].active
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.17))
    bass = v["bass"]
    v["knock"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["knock"]>.26):
        v.update(knock=0.,pitch=h.pitch,key=1-v["key"])
        v["count"] += 1
    # Elastic kick impulse in addition to gravity. The rattle dies out
    # one reflection at a time, resetting on the next group of four notes.
    if e.kick:
        v["push"] += .24*go
    shove = v["push"]*(1-np.exp(-b/.14))
    v["push"] -= shove
    v["pos"] += f.knob["slope"]*(b*(.11+go*(.22+.19*bass+.07*act))+shove)
    v["joint"] += b
    echo = (3-v["count"]%4)*f.knob["echo"]
    alive = min(1.,.16+3.6*f.energy)
    build = .23+.77*np.clip(s.togo/8,0,1)
    weight = s.light*build*alive
    for k,(i,d,rail,grain) in enumerate(v["tracks"]):
        front = k<2
        p = v["pos"]*(1. if front else .78+(.13 if k==2 else .31))
        if k%2 and not rush:
            p += (.56 if act==0 else 1.0)*(1 if flip else -.5)
        if not front:
            p += .53*(k-1)
        center = 2-abs(p%4-2) if bounce and front else p%2
        direction = -1 if bounce and front and p%4>2 else 1
        if n//16%2 and k%2:
            center,direction = 2-center,-direction
        if not front and full<=.42 and k!=2+flip:
            continue
        center = float(center)
        gap = (d-center)*direction
        # A fifth ball follows the leader in the opposite groove.
        if k==flip and full>.53:
            other = (center+1)%2
            gap = np.where(np.abs(d-other)<np.abs(gap),(d-other)*direction,gap)
        r = np.abs(gap)
        if abs(abs(center-1)-.5)<.09:
            v["joint"][k] = 0.
        power = (1. if front else .66*go)*weight*(.61+.19*full+.2*rush)
        timber = rail & (r<.49+.21*bass) & front
        face = (gap>.065) & (gap<.205+.14*bass+.10*rush)
        lip = (r>.066) & (r<.127+.033*e.thump)
        wake = (gap<-.14) & (-gap<.16+.18*echo) & (np.sin(-gap*27.96)<0)
        plank = timber*(.34+.31*bass)+face*(.69+.28*bass)
        cold = wake*(.88+.26*go)*np.clip(1+gap*.85,0,1)
        # Floor stop recoils up the posts on the kick. The snare
        # breaks a board in two and throws the pieces away from the ball.
        if front:
            stop = np.abs(d-(1.88-min(.97,v["kick"]*1.72)))<.145
            cold += stop*max(0.,1-v["kick"])*go*front
            splinter = np.abs(r-.16-1.35*v["snap"])<.12
            plank += splinter*max(0.,1-v["snap"])*go*front
        else:
            gate = (grain < .37+.63*full) & (full>.42 or k==2+flip)
            plank *= gate
            cold *= gate
            face &= gate
            lip &= gate
        light = np.empty((len(i),3),np.float32)
        for a in range(3):
            light[:,a] = (plank*c["wood"][a]+cold*c["ring"][a]+
                          face*(.53*c["brass"][a])+lip*c["lip"][a])*power
        light[r<.065] = 0.
        if front:
            # The knocking note leaves a pair of warm, bright rivets.
            point = .32+1.36*v["pitch"]
            near = np.abs(d-(point if k==v["key"] else 2-point))
            note = max(h.level,.88*np.exp(-v["knock"]/.56))
            hot = (near<.133)*(r>.065)*(k==v["key"] or rush>.2)
            light[hot] += c["lip"]*(note*s.hero_light*alive)
        rgb[i] = light
    j,z,right,top = v["beams"]
    age = v["joint"][np.where(right,0,1)]
    tap = np.abs(z-.07-1.32*age)<.15
    pads = (z<.06+.20*bass) & (top==(right^bool(flip)))
    rings = (np.abs(z-1.33*v["snap"])<.17) & (top | (act==1))
    rgb[j] = (tap[:,None]*c["brass"] + pads[:,None]*c["wood"]*.7 +
               rings[:,None]*c["ring"])*weight*go
