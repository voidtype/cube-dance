"""Music is the Answer. Dance a knot out of a marigold cord. Celeda pulls
one bight tight per syllable and the claps slip crossings free, spitting
turquoise. On the downbeat it is a single unbroken hoop. The bass rocks it
on two corners. On the return it turns inside out around the other diagonal."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Music is the Answer (Extended Remix) (feat. Celeda)", "artist":"Danny Tenaglia",
        "bpm":125.0, "seconds":300}
SWATCHES = {"cord":"#ffbf00","under":"#ad5700","release":"#00dacb","glint":"#fffac3"}
KNOBS = {"loops":Knob(1,.5,1.4), "bounce":Knob(1,.1,1.8)}
PADS = {"undo":Pad("fire","release"),"retie":Pad("hold","cord")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype('f').T
    rim = np.flatnonzero(z>.79)
    depth = np.flatnonzero((abs(z)<=.79) & cube.rails)
    posts = np.flatnonzero((z<0) & cube.posts)
    # Length around the rim from upper left, clockwise, in edge lengths.
    r = np.maximum(abs(x),abs(y))
    a,b = x/r,y/r
    u = np.where(b>=abs(a),1+a,np.where(a>=abs(b),3-b,np.where(b<=-abs(a),5-a,7+b)))*.5
    # Each edge is a bundle of physical strips. A cord on the outside
    # strip can duck behind another on the inside. The laces join them.
    lane = (z[rim]>1.15).astype('f')
    lace = cube.diagonals[rim]
    return dict(score=Score(), hero=Hero("voice",320,1080), rim=rim,
                x=x[rim], y=y[rim], u=u[rim], lane=lane, lace=lace, corner=cube.corners[rim],
                depth=depth, d=(1-z[depth])*.5, upper=y[depth]>0, diagonal=x[depth]*y[depth]>0,
                rear=posts, lift=y[posts], sign=np.sign(x[posts]), time=0., rope=0.,
                kick=9., snap=9., note=9., head=.5, pitch=.5, pulls=0, skips=0,
                spark=9., place=.0, since=99., start=0, take=0, loose=0., low=0., pivot=1)


def mark(rgb,idx,tone,amt):
    j = np.flatnonzero(amt>.008)
    if j.size:
        where, val = idx[j],amt[j].astype('f',copy=False)
        for k in range(3):
            rgb[where,k] += val*tone[k]


def arc(u):
    return u-4*np.rint(u*.25)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",320,1080),time=0., rope=0., kick=9., snap=9.,
                 note=9., head=.5, pitch=.5, pulls=0, skips=0, spark=9., place=0.,
                 since=99., start=0, take=0, loose=0., low=0., pivot=1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    for k in ("kick","snap","spark","note","since"):
        v[k] += dt
    if s.drop:
        v.update(since=0., start=e.beats, take=s.drops, skips=0, spark=0., place=0., loose=1.)
        if f.track and f.track.phrase:
            v["take"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
    n = e.beats-v["start"]
    flip, fold = n//8%2, n//16%2
    age, second = v["since"],v["take"]>=2
    scene = (s.scene+2*second)%4
    if e.kick or s.drop:
        v["kick"] = 0.
    if e.snap:
        v.update(snap=0., skips=v["skips"]+1, pivot=-v["pivot"])
    if f.pad["undo"].pressed:
        v["skips"] += 2
        v["loose"] = 1.
    if (e.snap and v["skips"]%2==0) or f.pad["undo"].pressed:
        v["spark"] = 0.
        v["place"] = (0,2,1,3,2,0,3,1)[(v["skips"]//2+fold)%8]
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.17 and v["note"]>.34):
        v.update(note=0.,pitch=h.pitch,pulls=v["pulls"]+1)
        # Alternating calls lift a bight high on one side, low on the other.
        v["head"] = (2.-.94*h.pitch if v["pulls"]%2 else 3.+.94*h.pitch)
        if fold:
            v["head"] = (v["head"]+1)%4
    k,clap,slip = v["kick"],v["snap"],v["spark"]
    open_ring = min(1.,max(0.,(10-age)/2))
    go = max(s.drive,open_ring)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.16))
    low = v["low"]
    loose = (age<9 or (s.storm>.6 and s.togo>30)) and not f.pad["retie"].held
    v["loose"] += (loose-v["loose"])*(1-np.exp(-dt/.7))
    free = v["loose"]
    v["rope"] += dt*(1-2*flip)*(.06+.19*go+.13*low)
    turn,t = v["rope"],v["time"]
    hit = max(0.,1-1.28*k)
    yank = np.sin(np.pi*min(1.,clap*1.3))*v["pivot"]
    sing = max(h.level,np.exp(-v["note"]/.4))
    i,u,x,y = v["rim"],v["u"],v["x"],v["y"]
    lane = v["lane"]
    # One clap in two undoes a crossing. The final loop cannot slip out
    # until the kick. A new verse starts with all the twists back in.
    knots = 8-(v["skips"]//2)%6
    if s.togo<33:
        knots = max(1,min(8,int(np.ceil(s.togo/4)),8-(v["skips"]//2)%3))
    if f.pad["retie"].held:
        knots = 8
    if free<.99:
        # Two passes of the same cord. A dark notch immediately before
        # each overpass keeps the strand legible from the dance floor.
        phase = (knots*u*.25-turn)+.20*yank*x+.16*hit*y
        cross = np.sin(phase*np.pi*2)
        over = ((cross>0) ^ (lane>.5)) ^ v["lace"]
        throat = abs(cross)
        width = .32/f.knob["loops"]+.19*sing
        cord = (over & (throat>width)) | (v["corner"] & (v["lace"]==bool(flip)))
        seam = (~over)&(throat<.09+.05*low)&(~v["corner"])
        mark(rgb,i,c["cord"],cord*(1-free)*(.46+.18*go))
        mark(rgb,i,c["under"],seam*(1-free)*(.41+.34*low))
        mark(rgb,i,c["release"],(throat<.14)*v["lace"]*(1-free)*.7)
    lining = second and (age<16 or scene in (1,3))
    if free>.01:
        # On the first beat the entire cord is level. Then it rocks on
        # two opposite corners and comes forward on the bass drum. Every
        # eight bars change which pair is supporting its weight.
        theta = turn*1.65
        if scene==0:
            rock = (x+y)*.54*np.sin(theta)
        elif scene==1:
            rock = x*np.cos(theta)+y*np.sin(theta)
        elif scene==2:
            rock = (x-y)*.53*np.cos(theta)
        else:
            rock = x*y*np.sin(theta*1.65)
        flex = min(1.,max(0.,age-1))*f.knob["bounce"]
        pull = rock*flex*(.41+.26*low)+.22*yank*y*flex
        # The cross section changes sides as it rocks. Keep an unbroken
        # thread running along the outer strip between the heavier arcs.
        outside = (lane>.5) ^ second ^ bool(fold)
        thick = abs(pull)<(.073+.10*hit+.09*open_ring)
        loop = ((outside & (pull>-.49)) | thick | (~outside & (pull<-.22)))
        if age>1:
            # The lacing is only taut as the rim lands. Let the
            # highlighted side of each joint carry it after that.
            loop &= (~v["corner"] | (v["lace"]==bool(flip)))

        # The second release turns the turquoise lining outwards.
        rim, trace = (c["release"],c["cord"]) if lining else (c["cord"],c["release"])
        mark(rgb,i,rim,loop*free*(.47+.09*go+.19*open_ring))
        mark(rgb,i,trace,(abs(pull-.24)<.085)*free*flex*(~outside)*.48)
        if age<4:
            front = abs(arc(u-(2 if second else 0)))
            mark(rgb,i,c["glint"],(abs(front-age*.65)<.19)*free*.76)
    # Bass draws paired loops back into the truss. Kick pulls the far
    # ends down. Clap flicks the two loose tails apart at the ceiling.
    j,d = v["depth"],v["d"]
    diag = v["diagonal"] ^ bool(flip)
    high = v["upper"]
    bend = .27+.21*low+.17*np.sin(t*1.5)*(2*diag.astype('f')-1)
    strand = (abs(d-bend)<.10+.046*low) & (diag | (free<.45))
    mark(rgb,j,c["under"],strand*(.67+.31*go))
    mark(rgb,j,c["cord"],(~high)*(abs(d-.14-.84*k)<.19)*hit*go)
    mark(rgb,j,c["release"],high*(abs(d-.16-clap)<.18)*max(0.,1-clap)*(.37+.62*go))
    j,r = v["rear"],v["lift"]
    bend = (.53+.24*low)*v["sign"]*np.sin(2*t)
    mark(rgb,j,c["under"],(abs(r-bend)<.16+.11*low)*go*.74)
    # Each kick draws the two lower ends of the knot into one fist.
    draw = abs(arc(u-2.5))-.68*hit
    mark(rgb,i,c["cord"],(abs(draw)<.22)*go*hit)
    hat = max(0.,1-abs(f.audio.beat-.51)*6)*min(1.,e.air*4)
    mark(rgb,i,c["glint"],v["lace"]*(y>0)*hat*.39)
    rgb *= s.light*(.16+.84*min(1.,max(0.,s.togo/8)))
    # A turquoise spark runs both ways from the crossing that let go.
    if slip<1.25:
        gap = abs(arc(u-v["place"]))
        mark(rgb,i,c["release"],(abs(gap-slip*.89)<.16)*(1-slip*.8)*s.hero_light)
    # Celeda's grip eclipses everything directly beneath it.
    diff = abs(arc(u-v["head"]-.14*v["pivot"]*np.exp(-v["note"]/.38)))
    power = max(.13*go,sing)
    rgb[i[diff<.29]] *= 1-.91*power
    mark(rgb,i,c["cord"] if free>.5 and lining else c["release"],(diff<.18+.065*sing)*power*s.hero_light)
    mark(rgb,i,c["glint"],(diff<.07)*power*s.hero_light)
    # Keep overlapping glints from turning whole joints white.
    np.minimum(rgb,.72 if age>1 else .84,out=rgb)
    rgb *= min(1.,.11+3.4*f.energy)
