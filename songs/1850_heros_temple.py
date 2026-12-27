"""Hero's temple. Each clear note feeds the altar. Kick pumps its heat
through two teal pipes, filling a bucket on the rear post. As it sinks
a pair of stepped stone doors inch apart, then grind back shut.
The drop bottoms the bucket. The doors fly open on a gold winged idol.
A clap unfurls its wings. At the second opening water pours out of its
mouth and the fire burns upside down in a reflection at its feet."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Fluid Mechanics", "artist": "Reso", "bpm": 168.0, "seconds": 229}
SWATCHES = {"water": "#00ddb9", "deep": "#007e82", "stone": "#ffcd86",
            "coal": "#ff3300", "fire": "#ff9400", "sun": "#fff3af"}
KNOBS = {"pressure": Knob(1., .45, 1.7), "wings": Knob(1., .4, 1.45)}
PADS = {"pour": Pad("fire","water"), "reveal": Pad("hold","sun")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Distance from the keystone measured down either side of the arch.
    post = cube.posts | cube.corners
    beam = cube.rails & (abs(x)<abs(z))
    arch = np.flatnonzero((post | (beam & (y>0))) & (z>0))
    altar = np.flatnonzero(beam & (z>0) & (y<0))
    pipe = np.flatnonzero(cube.rails & ~beam)
    bucket = np.flatnonzero(post & (z<0))
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.uniform(-1,1)
    return dict(score=Score(), hero=Hero("lead",295,655),
                arch=arch, u=np.where(post[arch],2-y[arch],abs(x[arch])),
                side=np.sign(x[arch]), wall=post[arch], fluting=lane[arch],
                altar=altar, x=x[altar], wick=lane[altar], pipe=pipe,
                z=z[pipe], upper=y[pipe]>0, offset=lane[pipe],
                bucket=bucket, shaft=y[bucket], left=x[bucket]<0,
                stripe=lane[bucket], time=0., k=8., clap=8., flame=0., pitch=.4,
                volume=0., aperture=0., heat=0., bass=0., note=8., slug=8.,
                start=0, second=False, buffer=np.zeros((cube.n,3),np.float32))


def paint(rgb,i,colour,w):
    a = np.flatnonzero(w>.012)
    rgb[i[a]] += w[a,None]*colour


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(time=0., k=8., clap=8., flame=0., pitch=.4, volume=0., aperture=0.,
                 heat=0., bass=0., note=8., slug=8., start=0, second=False,
                 hero=Hero("lead",295,655))
        v["buffer"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, volume=1., heat=1., second=s.drops>1)
        if f.track and f.track.phrase:
            v["second"] |= any(p.kind=="chorus" and p.time < f.track.phrase.time
                               for p in f.track.phrases)
    second = v["second"]
    n = e.beats-v["start"]
    v["time"] += b
    t = v["time"]
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["clap"] = 0. if e.snap or s.drop else v["clap"]+b
    v["slug"] = 0. if f.pad["pour"].pressed else v["slug"]+b
    v["note"] += b
    if h.note or (h.on and v["note"]>.32 and abs(h.pitch-v["pitch"])>.17):
        v.update(note=0., pitch=h.pitch, flame=1.)
    v["flame"] = max(h.level*.86,v["flame"]*np.exp(-b/.49))
    v["heat"] += (v["flame"]-v["heat"])*(1-np.exp(-b/1.8))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.17))
    k,r,low = v["k"],v["clap"],v["bass"]
    flame,heat = v["flame"],v["heat"]
    burst = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive, burst)
    show = max(burst, float(f.pad["reveal"].held), s.storm if s.drops and s.calm<4 else 0.)
    if not s.drops and s.opened<24:
        go *= .48
    act = (n//32+second)%3
    flip = 1-2*(n//8%2)
    # Water collects with each stroke. The siphon breaks every four bars.
    stroke = min(k,v["slug"])
    pump = f.knob["pressure"]
    filling = (heat*.18+low*.10+.38*(stroke<.26))*pump
    drain = .44 if n%16>=14 else .12
    v["volume"] = min(1.,max(burst,v["volume"]+b*(filling-drain)))
    level = v["volume"]
    target = max(float(f.pad["reveal"].held), burst, min(1.,level*(.19+.69*show)+.08*low))
    v["aperture"] += (target-v["aperture"])*(1-np.exp(-b/(.19 if burst else .82)))
    door = v["aperture"]
    # A double-acting pump. Dark gaps between water and the two menisci.
    j,z,upper = v["pipe"],v["z"],v["upper"]
    position = np.where(upper,1+z,1-z)
    surge = np.where(upper,r,stroke)
    d = position-(2.75*surge-.09*v["offset"])
    charge = np.clip((.31-abs(d))*6,0,1)
    head = np.clip((.125-abs(d))*19,0,1)
    wet = max(go,1. if v["slug"]<1.2 else .19+heat*.6)
    paint(rgb,j,c["water"],charge*wet*.77)
    paint(rgb,j,c["sun"],head*wet*.54)
    # The pipe fills from the front as the fire warms it.
    fill = (position<(.23+.52*heat+.19*low)*pump)&(~upper)
    paint(rgb,j,c["deep"],fill*(.49+.23*go)*(1-charge))
    hat = min(1.,3*e.air)*max(0.,1-abs(f.audio.beat-.5)*5)
    paint(rgb,j,c["water"],upper*(abs(np.sin(10*z))<.33)*hat*.81)
    # One weighted bucket, and on the return a second in counterphase.
    j,y = v["bucket"],v["shaft"]
    centre = np.where(v["left"],1.,-1.)*(.73-1.55*level)
    rim = y-centre
    active = v["left"] | (second & (n//8%2==0))
    paint(rgb,j,c["water"],(abs(rim)<.13+.1*low)*active*(.58+.35*level))
    paint(rgb,j,c["stone"],(abs(rim-.25)<.042)*active)
    paint(rgb,j,c["stone"],(rim>.31)*active*(v["stripe"]>.64)*.38)

    # The halves of the doorway slide out from the centre of the lintel,
    # stack at the jambs, and run down the posts as heavy stepped mouldings.
    i,u,side = v["arch"],v["u"],v["side"]
    groove = v["fluting"]
    step = .085*np.rint(2*groove)
    edge = .16+1.62*door+.19*low+.10*side*flip*(1-burst)
    sill = u-edge-step
    stone = (sill>=0)&(sill<.58+.25*go)
    blocks = np.cos(15*sill)>.05
    paint(rgb,i,c["stone"],stone*(.07+.59*blocks)*(.72+.28*go))
    paint(rgb,i,c["fire"],(abs(sill)<.066)*(.65+.31*go))
    # Fire inside the chamber. On the backbeat the outer feathers spring
    # down the pillars, while the bass fans the inner set outwards.
    lift = min(1.,r*3.45)*max(0.,1-r/1.35)
    span = (.38+door*.91+low*.49+lift*1.75)*f.knob["wings"]
    bend = .19*side*flip if n//16%2 else 0.
    ray = u+.12*groove+bend
    if act==2:
        ray = abs(ray-1.25)
    feather = np.cos(ray*(9+3*act)-3.4*low-.58*np.sin(t*1.57))>.08
    fan = (u<span)*feather*(~stone)*door*show
    paint(rgb,i,c["fire"],fan*(.87+.13*burst))
    paint(rgb,i,c["coal"],(u<span)*(~feather)*(~stone)*burst*.06)
    jet = abs(u-3.7*r)
    paint(rgb,i,c["water"] if second else c["stone"],(jet<.195)*go*.87)
    # A second opening reverses the crown: teal water through gold rays.
    if second:
        mouth = (abs(u-.44)<.192)&(~v["wall"])
        rgb[i[mouth]] = c["water"]*(.42+.57*flame)*show
    # Twin plumes climbing from the altar. At full pressure the water
    # runs the other way, through the stone and into the reflected fire.
    q = (3-u if not second else u-1)+groove*.12
    impact = abs(q-2.64*k)
    paint(rgb,i,c["water"],(impact<.218)*v["wall"]*go*.84)
    if second:
        falls = (np.cos(10*q+5*t)>.80)&v["wall"]
        paint(rgb,i,c["deep"],falls*door*.70)
    buf = v["buffer"]
    buf += (rgb-buf)*(1-np.exp(-b/(.036 if s.since<.3 else .093)))
    rgb[:] = buf
    rgb *= s.light*(.15+.85*min(1.,s.togo/8))*(1-.22*flame)
    # Hero. A pitch change moves the flame out to a new wick. As the
    # doors clear the crown it ignites a second image in the keystone.
    j,x = v["altar"],v["x"]
    shift = (v["pitch"]-.5)*.73
    fire = abs((abs(x)-.36 if second else x)-shift*(.39 if second else 1))
    width = (.143+.16*flame+.085*heat)*(1+.28*np.sin(t*3+v["wick"]*3))
    glow = np.clip((width-fire)*12,0,1)*s.hero_light
    paint(rgb,j,c["coal"],glow*.88)
    paint(rgb,j,c["fire"],glow*(fire<width*.67)*(.49+.48*flame))
    paint(rgb,j,c["sun"],glow*(fire<width*.21)*flame)
    face = u+.075*groove
    crown = (face<.21+door*.54)&(np.cos(18*face)>.04)
    if second:
        crown &= ~mouth
    paint(rgb,i,c["sun"],crown*door*show*(.44+.56*flame)*s.hero_light)
    gem = abs(u-.25-.54*v["pitch"])<.112
    if second:
        gem &= ~mouth
    paint(rgb,i,c["fire"],gem*flame*door*show*s.hero_light)
    rgb *= min(1.,.16+4*f.energy)
