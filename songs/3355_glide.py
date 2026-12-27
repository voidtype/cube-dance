"""Easy. Scissors bite into a tilted sheet of mint paper one syllable at
a time. The kick feeds the roll, the bass bows it, the clap snaps a crease.
When the angle comes right the blades glide without another snip. The cut
runs across the front and both lips roll back, apricot underneath. The next
sheet is cut on the bias and the last one from both ends at once."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Easy (GA25 Version)", "artist": "Groove Armada", "bpm": 124.15, "seconds": 371}
SWATCHES = {"paper": "#17ffb6", "fold": "#009976", "lining": "#ff812e",
            "scissors": "#fffaf0", "lip": "#ffcf80"}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Unroll the front and back squares from the lower left, one route
    # along the floor and right jamb, the other up the left and across.
    high = abs(y)>abs(x)
    route = np.where(high,np.where(y>0,3+x,1+x),np.where(x>0,3+y,1+y))
    upper = np.where(high,y>0,x<0)
    run = np.zeros(cube.n,np.float32)
    for i in cube.runs:
        run[i] = np.mean(x[i])+np.mean(z[i])
    mask = (z>.75) | (cube.rails & (z>-.18))
    i = np.flatnonzero(mask)
    return dict(hero=Hero("voice",270,1020), score=Score(), i=i,
                x=x[i], y=y[i], z=z[i], path=route[i], upper=upper[i],
                run=run[i], post=cube.posts[i], rail=cube.rails[i],
                u=np.where(abs(x)<abs(z),x,z)[i], t=0., start=0, k=9., clap=9.,
                cut=9., feed=0., position=0., pitch=.5, low=0., drop=0, hand=1)


def band(d,width):
    return np.clip(26*(width-np.abs(d))+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",270,1020), t=0.,start=0,k=9.,clap=9.,cut=9.,
                 feed=0.,position=0.,pitch=.5,low=0.,drop=0,hand=1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear, f.dt/s.span
    v["t"] += dt
    v["k"] = 0. if e.kick or s.drop else v["k"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["cut"] += dt
    if s.drop:
        v.update(start=e.beats,drop=s.drops,feed=0.,position=0.)
        if f.track and f.track.phrase:
            v["drop"] = max(s.drops,sum(
                p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.25*s.span))
    n = e.beats-v["start"]
    flip, bias, act = n//8%2, n//16%2, s.scene%3
    if h.note:
        v.update(cut=0.,pitch=h.pitch,feed=v["feed"]+.21+.23*h.pitch)
    elif e.beat and v["cut"]>1 and s.drive>.4:
        v["feed"] += .13
    if e.snap:
        v["hand"] *= -1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.14))
    v["position"] += (v["feed"]-v["position"])*(1-np.exp(-dt/.115))
    t,k,clap,low = v["t"],v["k"],v["clap"],v["low"]
    run = min(1.,max(0.,(12-s.since)/4))
    go = max(run,s.drive)
    tilt = 1-2*flip
    alive = min(1.,.14+3*f.energy)
    x,y,z,u = v["x"],v["y"],v["z"],v["u"]
    front = z>.75
    depth = np.where(front,1.,.36).astype(np.float32)
    ink = np.zeros((len(x),3),np.float32)

    def put(col,amount):
        i = np.flatnonzero(amount>.012)
        a = amount[i].astype(np.float32)
        for j in range(3):
            ink[i,j] += a*c[col][j]

    # The singer feeds paper through in short uneven steps. At rest the
    # sheet floats and the sprung blades wait open on the front edge.
    lift = .41*np.sin(t*.42)+.14*np.sin(t*.87)
    slope = (.16+.25*low)*tilt
    curve = .27*np.sin(2.4*z+t*(.48+.22*act))
    cut = .55-abs(v["position"]%2.2-1.1)
    centre = lift*(1-go)+cut*go
    if bias:
        centre *= x
    crease = centre+slope*x+.17*(z-.92)+curve*(1-z)*.6
    d = y-crease
    wide = .17+.13*low+.08*go
    paper = band(d,wide)
    underside = band(d+wide+.106,.083+.04*low)
    # A wave of tension comes up the sheet on every kick.
    rising = -1.08+2.34*min(1.,k*1.32)**.72
    tuck = band(y-rising+.15*x*tilt,.235)*max(0.,1.-k)*go
    put("paper",paper*depth*(.41+.34*go)*(1-.78*run))
    put("lining",underside*depth*(.61+.27*go)*(1-.8*run))
    put("paper",tuck*v["post"]*depth)
    # Feed roller under the table. Its seam spirals out into the side
    # rails. The top offcut recoils from the clap in the other direction.
    rail = v["rail"]
    floor = rail & (y<0)
    ceiling = rail & (y>0)
    feed = min(1.,k*1.6)
    roller = (abs(u) if not bias else abs(u+.26*tilt))-.68*feed
    press = max(0.,1-k*.94)
    put("fold",floor*band(roller,.19+.18*low)*go*(.54+.43*depth))
    put("paper",floor*band(roller+.14,.13)*press*go)
    gap = u*v["hand"]+.82-1.77*min(1.,clap*1.45)
    pull = max(0.,1-clap*.92)*go
    put("lining",ceiling*band(gap,.39+.24*low)*pull*(.5+.63*depth))
    put("lip",ceiling*band(gap-.28,.095)*pull)
    hat = min(1.,3*e.air)*max(0.,1-abs(f.audio.beat-.53)*5)
    put("lip",ceiling*(abs(x)>.76)*(np.cos(23*z+flip*np.pi)>.34)*hat*go)
    pinch = min(1.,max(0.,s.togo/8))
    ink *= s.light*(.21+.79*pinch)*(.88-.48*run)
    # Keep a fine tail behind the moving lips rather than letting
    # the entire bright seam wink out when it crosses a corner.
    # With the handles squeezed together the blades travel as one.
    # Both paths start at the same corner and meet at the opposite one.
    if run or (v["drop"] and go>.6 and act==1):
        glide = run if run else .62
        phase = s.since%8
        travel = phase if phase<4 else 8-phase
        path = v["path"]
        if v["drop"]==2:
            path = np.where(v["upper"],4-path,path)
        elif v["drop"]>=3:
            path = 2*abs(path-2)
        if phase>=4:
            path,travel = 4-path,4-travel
        lead = .14+1.10*travel
        behind = lead-path
        curl = behind-.20*np.sin(4*behind+v["run"]*2)
        shown = front*glide*s.hero_light
        put("paper",band(curl+.88,.73)*shown)
        put("lining",band(curl-.98,.77)*shown*(.84+.25*low))
        put("lip",band(curl-1.69,.12)*shown)
        put("fold",band(curl-2.14,.29)*shown*.67)
        put("scissors",band(behind,.185+.072*h.level)*shown*1.26)
    # Two tapered tips against the cut. Each new syllable closes them,
    # with the pivot offset across the parallel strips of the truss.
    open_by = (.083+.28*min(1.,v["cut"]*2.7))*(.8+.45*v["pitch"])
    blades = abs(d+.055*np.sin(4*v["run"]))-open_by
    shine = max(np.exp(-v["cut"]/.42),h.level)
    near = v["post"]*front*(.41+.5*(x*tilt>0)+.23*go)
    put("scissors",band(blades,.057+.039*shine)*near*(.55+.48*shine)*(1-run)*s.hero_light)
    rgb[v["i"]] += ink*alive
