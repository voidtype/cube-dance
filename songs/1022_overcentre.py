"""Lose Control. Two linked arms hung from an amber pin. The upper arm
levers across the lintel on the kick, the lower one whips up the uprights
on the snare. Each high synth attack puts a pale knot in the pink trace.
The drop throws the loose arm over its pivot and tears the trace into strips.
Later throws change direction and the second arm casts a mirrored shadow."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Lose Control (feat. Ciara & Fat Man Scoop)", "artist": "Missy Elliott, Ciara, Fatman Scoop", "bpm": 125.45, "seconds": 226}
SWATCHES = {"pin":"#ffbd33", "arm":"#ff6800", "bob":"#ff008c", "scar":"#99004d", "note":"#ffe1ef"}
KNOBS = {"gravity": Knob(1,.45,1.65), "drag": Knob(1,.5,2)}
PADS = {"toss": Pad("fire","bob"), "couple": Pad("hold","pin")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    vertical = cube.posts | cube.corners
    front = z>0
    across = ~vertical & (abs(z)>abs(x))
    rails = ~vertical & ~across
    p = np.flatnonzero(vertical)
    a = np.flatnonzero(across)
    r = np.flatnonzero(rails)
    # The rip in the trail follows each run of the truss separately.
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.uniform(-1,1)
    return dict(hero=Hero("lead",820,1345), score=Score(), arm=(a,x[a],y[a]>0,front[a]),
                post=(p,y[p],np.sign(x[p]),front[p],np.cos(19*y[p]+lane[p]*2)>.06),
                rails=(r,z[r],y[r]>0,x[r]>0), trail=np.zeros(len(p),np.float32),
                A=.24, B=-.5, u=0., v=0., kick=9., slap=9., note=9., hand=1,
                pitch=.5, count=0, start=0, low=0., toss=9., spin=1)


def advance(q,dt,g,drag):
    # Equal masses and unequal rods. Integrate at most 1/120 of a beat
    # at once so even a dropped frame cannot kick the lower mass free.
    a,b,u,v = q["A"],q["B"],q["u"],q["v"]
    steps = max(1,int(np.ceil(dt*120)))
    step = dt/steps
    for _ in range(steps):
        sn,cs = np.sin(a-b),np.cos(a-b)
        upper = -2*g*np.sin(a)-.68*v*v*sn
        lower = -g*np.sin(b)+u*u*sn
        du = (upper-cs*lower)/(2-cs*cs)
        dv = (lower-cs*du)/.68
        u = min(6.,max(-6.,u+(du-u*drag)*step))
        v = min(11.,max(-11.,v+(dv-v*drag*.83)*step))
        a += u*step
        b += v*step
    q.update(A=a,B=b,u=u,v=v)


def render(f,rgb):
    q,c = f.state,f.colour
    if f.discontinuity:
        q.update(A=.24,B=-.5,u=0.,v=0.,kick=9.,slap=9.,note=9.,toss=9.,start=0,
                 hero=Hero("lead",820,1345),count=0,low=0.)
        q["trail"].fill(0.)
    h = q["hero"]
    s = q["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        q["start"] = e.beats
    n = e.beats-q["start"]
    mirror = n//8%2
    split = n//16%2
    q["low"] += (e.rumble-q["low"])*(1-np.exp(-dt/.18))
    low = q["low"]
    q["note"] += dt
    q["kick"] += dt
    q["slap"] += dt
    q["toss"] += dt
    if e.kick:
        q["u"] += (1.2+1.48*low)*(1 if q["u"]>=0 else -1)
        q["kick"] = 0.
    if e.snap:
        q["hand"] *= -1
        q["v"] += q["hand"]*(2.9+1.1*split)
        q["slap"] = 0.
    # Detect the changes of pitch inside a sustained run as well as gaps.
    if h.note or (h.on and abs(h.pitch-q["pitch"])>.19 and q["note"]>.16):
        q["pitch"],q["note"] = h.pitch,0.
        q["count"] += 1
        q["v"] += (.88+h.pitch)*(-1 if q["count"]%2 else 1)
    if s.drop or f.pad["toss"].pressed:
        q["spin"] = -1 if s.drops%2==0 else 1
        q.update(B=0.,v=10.8*q["spin"],u=-1.8*q["spin"],toss=0.,kick=0.)
    launch = max(0.,min(1.,(10-q["toss"])/2))
    # The rapid vocal break can thin the sub without losing the drums.
    chorus = f.track and f.track.phrase and f.track.phrase.kind=="chorus"
    response = min(.88, .24+low+.5*e.air) if chorus else 0.
    go = max(s.drive,launch,response)
    drag = (1.78-1.14*go+.6*e.lift)*f.knob["drag"]
    if f.pad["couple"].held:
        q["v"] += (q["u"]-q["v"]+6*np.sin(q["A"]-q["B"]))*min(1.,dt*8)
    advance(q,dt,6.3*f.knob["gravity"],drag)
    a,b = q["A"],q["B"]
    # Orthographic projections. Upper joint on the lintel and tip on the
    # foot rail. Both posts see the height but the near one takes the mass.
    joint = .78*np.sin(a)
    foot = .47*np.sin(a)+.33*np.sin(b)
    height = .35-.46*np.cos(a)-.63*np.cos(b)
    k,slap = q["kick"],q["slap"]
    hit = np.exp(-k/.28)
    note = max(.47*h.level,np.exp(-q["note"]/.29))
    quiet = min(1.,.19+3*f.energy)
    light = quiet*s.light*(.21+.79*min(1.,max(0.,s.togo/8)))
    power = (.48+.39*go+.24*launch)*light
    i,x,top,front = q["arm"]
    lever = (abs(x-.5*joint)<.5*abs(joint)+.08+.13*hit)
    weight = abs(x-foot)<.14+.17*low+.1*launch
    rgb[i[front & top & lever]] += c["arm"]*power
    rgb[i[front & top & (abs(x-joint)<.1+.07*hit)]] += c["pin"]*power
    rgb[i[front & ~top & weight]] += c["bob"]*power
    reflection = abs(x+foot)<.08+.16*low
    rgb[i[~front & reflection & (top==bool(split))]] += c["scar"]*power*go
    # A fork from the pivot hits both upper corners on each kick.
    fork = abs(abs(x)-.08-1.36*k)<.16
    rgb[i[top & fork]] += c["arm"]*power
    i,z,up,right = q["rails"]
    slip = abs(z-.85+2.45*slap)<.27
    push = abs(z+.8-2.32*k)<.29
    rgb[i[slip & ((right==bool(mirror)) | up)]] += c["bob"]*power*go
    rgb[i[push & ~up]] += c["pin"]*power*go
    i,y,side,front,torn = q["post"]
    # The two shadows separate. In the loudest phrases the opposite one
    # turns upside down, then both drop back into step for the build.
    near = side*foot>=0
    centre = np.where(near,height,-height if split else height-.31*np.sin(b))
    if s.drops%2==0 and launch:
        centre = centre*side
    # Continue the flight over the front lintel when the projection
    # would rise above a post. Leave a witness on the hinge itself.
    if height>.77:
        j,x,top,face = q["arm"]
        arc = abs(x-np.clip(foot*1.6,-.68,.68))
        above = top & face
        rgb[j[above & (arc<.33)]] = c["bob"]*power
        rgb[j[above & (arc<.12)]] = c["note"]*quiet*s.hero_light*(.51+.54*note)
    centre = np.clip(centre,-.83,.83)
    offset = abs(y-centre)
    bob = offset<.14+.12*low+.09*launch+.05*go
    # As control slips, the upper link keeps stretching down the post
    # nearly to the weight, severed by a gap at the lower joint.
    elbow = (side*joint>0) & front & (y>.39-.46*np.cos(a)) & (y<.92)
    rgb[i[elbow & (offset>.36)]] += c["arm"]*power*go
    ink = q["trail"]
    ink *= np.exp(-dt/(.26+.32*go+.6*launch))
    ink[bob] = 1.
    scar = torn & (ink>.23) & ~bob & (front | (launch>.2))
    j = np.flatnonzero(scar)
    rgb[i[j]] += c["scar"]*(ink[j,None]*power)
    rgb[i[bob & front]] += c["bob"]*power
    rgb[i[bob & ~front & near]] += c["bob"]*power*.7*go
    # Snare kicks the hinge away from the lower weight.
    hinge = abs(y-.79+1.72*slap)<.19
    rgb[i[hinge & (front | near)]] += c["arm"]*power*go
    # A bright knot jumps between the two posts with each synth attack.
    active = side==(1 if (q["count"]+mirror)%2 else -1)
    knot = abs(y-centre-.24*(q["pitch"]-.5))<.085+.105*note
    rgb[i[front & knot & (active | (launch>.5))]] = c["note"]*(.42+.69*note)*s.hero_light*quiet
    f.light("toss",c["bob"],.3+.7*launch)
