"""Two porch lights waiting for someone to come home. A sung syllable turns
on a rose light. Its echo turns on another across the road, a little late.
The snare blows the light sideways through mist, the bass rocks the pools
and the kick puts a foot in one of them. At the chorus the reflections join.
On the next the whole street tips over into its reflection."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "If You’re Here feat. Sophia Wardman", "artist": "LSB", "bpm": 174.04, "seconds": 401}
SWATCHES = {"porch": "#ff2c61", "reply": "#9232ff", "pearl": "#ffe1cd", "wet": "#5814c7"}
KNOBS = {"delay": Knob(2., .5, 4.), "mist": Knob(1., .25, 1.6)}
PADS = {"knock": Pad("fire","pearl"), "invert": Pad("toggle","reply")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    post = np.flatnonzero(cube.posts & (z>0))
    # The piers and the two rows of doorways. One on each side of the road.
    rail = np.flatnonzero(~cube.posts & (z>-.46) & (~cube.diagonals | (x*y>0)))
    right = (x>0).astype(int)
    far = (z<0).astype(int)
    length = 1-np.abs(x[rail]) + .84*(1-z[rail])
    beam = np.abs(x[post]) + np.abs(z[post])
    return dict(score=Score(), hero=Hero("voice", 330, 1030), start=0, chorus=0, time=0.,
                step=9., wind=9., foot=0, breeze=1, tide=0., depth=.0, edge=0.,
                rail=rail, rside=right[rail], choice=tuple(np.flatnonzero(right[rail]==m) for m in range(2)),
                rearpost=np.flatnonzero(cube.posts & (z<0)), crossing=abs(x[rail])<.82, y=y[rail], path=length,
                rain=(cube.rng.random(cube.n)[rail]*6.28).astype(np.float32),
                post=post, pside=right[post], rear=far[post], height=y[post],
                cord=beam>1.82, echo=[], lamps=np.zeros(2), last=np.full(2,9.),
                tune=np.full(2,.5), turn=0, flash=9.)


def paint(rgb,i,c,v):
    j = np.flatnonzero(v>.01)
    rgb[i[j]] += v[j,None]*c


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(step=9.,wind=9.,echo=[],turn=0,chorus=0,start=0,hero=Hero("voice",330,1030))
        a["last"][:] = 9.
        a["lamps"][:] = 0.
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        a.update(start=e.beats,chorus=s.drops)
        if f.track and f.track.phrase:
            a["chorus"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                     for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+s.span*.45))
    n = e.beats-a["start"]
    act = s.scene%4
    change, swap = n//8%2,n//16%2
    join = min(1.,max(0.,(12-s.since)/3))
    go = max(s.drive,join)
    reverse = bool(a["chorus"] and a["chorus"] in (2,4,5) and s.storm>.54) ^ f.pad["invert"].active
    up = -1 if reverse else 1
    a["time"] += b
    t = a["time"]
    a["step"] = 0. if e.kick or s.drop else a["step"]+b
    if e.kick:
        a["foot"] ^= 1
    if e.snap:
        a["breeze"] *= -1
    a["wind"] = 0. if e.snap else a["wind"]+b
    a["depth"] += (e.rumble-a["depth"])*(1-np.exp(-b/.24))
    low = a["depth"]
    a["tide"] += b*(.29+.74*low+.23*go)
    a["edge"] += (low*go-a["edge"])*(1-np.exp(-b/.6))
    k,w = a["step"],a["wind"]
    a["lamps"] *= np.exp(-b/1.54)
    a["last"] += b
    # Keep the original timing and pitch of the call for the other door.
    sender = (s.scene//2+a["chorus"])%2
    if h.note or f.pad["knock"].pressed:
        a["last"][sender],a["lamps"][sender],a["tune"][sender] = 0.,1.,h.pitch
        a["echo"].append((t+f.knob["delay"],1-sender,h.pitch))
    waiting = []
    for due,j,note in a["echo"]:
        if due<=t:
            a["last"][j],a["lamps"][j],a["tune"][j] = 0.,.96,note
        else:
            waiting.append((due,j,note))
    a["echo"] = waiting
    a["lamps"][sender] = max(a["lamps"][sender],h.level*.86)
    if s.drop:
        a["lamps"][:] = 1.
        a["last"][:] = 0.
    if join:
        a["lamps"][:] = np.maximum(a["lamps"],.67*join)
    accent = a["lamps"].astype(np.float32)
    colour = [c["porch"],c["reply"]]
    # Wet asphalt. The heel and toe make two rings with slightly different
    # speeds and the nearer ring lifts the reflection off the ground.
    i,d,j = a["rail"],a["path"],a["rside"]
    floor = up*a["y"]<0
    side = 2*j-1
    roll = np.sin(d*8-a["tide"]*2.8+side*swap)
    broken = .54+.46*np.sin(a["rain"]+roll*1.7+t*.6)
    reach = .10+.38*a["edge"]+.11*accent[j]+.1*roll
    reach = reach*(1-join)+join*(1.18+.16*low)
    pool = np.clip((reach-d)*10,0,1)*floor*(broken>.43-.2*join)
    ring = np.abs(d-(1.46*k-.08))
    heel = np.clip((.145-ring)*12,0,1)*(j==a["foot"])*(k<1.65)
    toe = np.clip((.085-abs(d-1.14*k+.31))*15,0,1)*(k<1.9)
    # The two spectators hear each other in the reflections before their
    # lamps come on. In the last choruses the colours exchange sides.
    streak = np.clip(1-abs(d-.94+.43*np.sin(a["tide"]+j*2.6))*5.2,0,1)
    gleam = pool*(.36+.42*broken+.2*join)
    echo = floor*streak*(.06+.54*go)*(.36+.64*broken)*a["crossing"]
    foam = floor*(heel*.93+toe*.6)*(.24+.76*go)
    # Snare sends a gust from either house across the eaves.
    gust = d-.32-a["breeze"]*side*.18-1.68*w
    mist = np.clip(1-abs(gust)/.32,0,1)*(w<1.4)
    roof = ~floor
    paint(rgb,i,c["wet"],roof*mist*(.32+.58*go))
    foam += roof*(abs(gust)<.09)*(.25+.54*go)*(w<1.32)
    if join:
        foam += floor*(abs(d-1.0)<.23)*join*(.37+.58*broken)
    paint(rgb,i,c["pearl"],foam)
    back = a["rearpost"]
    depth = up*f.cube.xyz[back,1]
    paint(rgb,back,c["wet"],(abs(depth+.84-1.7*low)<.22+.18*join)*(.15+.48*go))
    # Shafts of light are interrupted by horizontal pockets of fog.
    # A moving bank of mist folds toward the centre every other phrase.
    p = a["post"]
    j,r = a["pside"],a["rear"]
    y = (1-up*a["height"])*.5
    along = 1-y if act==2 else y
    offset = (.26*np.sin(a["tide"]*.7+j*(1+swap)+r*1.4))
    cloud = along-.48-offset-.15*change
    glow = np.clip(1-abs(cloud)/(.105+.14*low),0,1)
    veil = (.06+.82*a["cord"])*np.where(r,.48,1.)*f.knob["mist"]
    paint(rgb,p,c["wet"],glow*veil*(.26+.64*go))
    surge = np.clip(1-abs(y-.95+.97*k+r*.18)*6,0,1)
    paint(rgb,p,c["reply"],surge*(.25+.69*go)*(k<1.38))
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    # Each syllable pulls a bright lip of light down the post. A held
    # vowel keeps the whole cone breathing after that lip has passed.
    for m,tone in enumerate(colour):
        age,voice,pitch = a["last"][m],accent[m],a["tune"][m]
        on = (j==m)*np.where(r, (.32+.32*join)*go,1.)
        fall = age*(.62+.34*pitch)-.16*r
        lip = np.clip(1-abs(y-fall)*9,0,1)
        length = min(.96,.09+.41*voice+.08*low+.35*join)
        cone = np.clip((length-y)*7,0,1)*(.95-.74*y)
        beam = cone*(.25+.67*voice+.18*join)*(.16+.84*a["cord"])
        paint(rgb,p,tone,on*beam*s.hero_light)
        paint(rgb,p,c["pearl"],on*lip*.91*s.hero_light)
        idx = a["choice"][m]
        rim = np.clip((.10+.31*voice+.14*join-d[idx])*12,0,1)*roof[idx]
        reflection = gleam if a["chorus"]<3 or not swap else echo
        other = echo if reflection is gleam else gleam
        dim = s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
        paint(rgb,i[idx],tone,rim*(.21+.74*voice)*s.hero_light+reflection[idx]*dim)
        paint(rgb,i[idx],colour[1-m],other[idx]*dim)
        paint(rgb,i[idx],c["pearl"],rim*(d[idx]<.23)*voice**2*.82*s.hero_light)
    rgb *= min(1.,.14+3.5*f.energy)
