"""Seven days of glass. Seven bars go out above a straw nest afloat on slate water.
The lead stirs three ivory eggs in turn, then sends a shiver out to both wingtips.
The drop lets the water go. The kick throws up a breaker, snares shred its lip
into spindrift and the sub pitches the nest over it. On successive returns the
sea rolls across, curls overhead, splits, and finally carries the eggs into flight."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Halcyon (The Upbeats)", "artist": "Noisia", "bpm": 172.0, "seconds": 365}
SWATCHES = {"deep":"#2414d9", "slate":"#2963b4", "crest":"#319cfb",
            "shell":"#fffae7", "straw":"#ff9d15"}


def setup(cube):
    x,y,z = np.ascontiguousarray((cube.xyz/1.3).T,dtype=np.float32)
    # A strip of front rail bent down at each end. The bird can bank right
    # round a corner without vanishing into the empty middle of the cube.
    i = np.flatnonzero(z>.74)
    u = np.where(abs(x)>abs(y),np.sign(x)*(2-y),np.where(y>0,x,np.sign(x)*(4-abs(x))))
    return dict(hero=Hero("lead",295,1130),score=Score(),x=x,y=y,z=z,front=i,u=u[i],
                pos=np.flatnonzero(cube.posts),sky=np.flatnonzero(cube.rails&(y>0)&(z>.75)),
                foam=cube.rng.random(cube.n).astype(np.float32),near=(z>.72), flank=(z>-.15),
                far=np.where(z>.68,1.,.42).astype(np.float32),low=0.,sea=0.,tilt=0.,
                note=9.,egg=0,pitch=.5,kick=9.,snap=9.,swing=1,rounds=0,start=0,clock=0.)


def add(rgb,idx,col,a):
    j = np.flatnonzero(a>.009)
    rgb[idx[j]] += col*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",295,1130),low=0.,sea=0.,tilt=0.,note=9.,egg=0,pitch=.5,
                 kick=9.,snap=9.,swing=1,rounds=0,start=0,clock=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(rounds=s.drops,start=e.beats,sea=0.)
        if f.track and f.track.phrase:
            parts = f.track.phrases
            v["rounds"] = max(s.drops,sum(p.kind=="chorus" and (not j or parts[j-1].kind!="chorus")
                                          for j,p in enumerate(parts) if p.time<=(f.track.elapsed or 0)))
    v["clock"] += b
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.18 and v["note"]>.28):
        v.update(egg=(v["egg"]+1)%3,pitch=h.pitch,note=0.)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["swing"] *= -1
    n = e.beats-v["start"]
    act = (s.scene+max(0,v["rounds"]-1))%4
    side = 1-2*(n//8%2)
    doubled = n//16%2
    release = min(1.,max(0.,(12-s.since)/3))
    intro = f.track and f.track.phrase and f.track.phrase.kind=="intro"
    go = max(s.drive*(.18 if intro else 1.),release)
    v["low"] += (min(1.,max(e.rumble,f.audio.bass))-v["low"])*(1-np.exp(-b/.17))
    low = v["low"]
    wild = max(release,s.storm*go if s.drops else 0.)
    v["tilt"] += (wild-v["tilt"])*(1-np.exp(-b/(.17 if s.drop else .85)))
    storm = max(release,v["tilt"])
    v["sea"] += b*(.21+.40*go+.61*low*go)
    t = v["sea"]
    x,y,z = v["x"],v["y"],v["z"]
    grain = v["foam"]
    # Two crossed swells. Below the glass the compressed wave is still
    # visible, running along the floor. Release it sideways, then overhead.
    a = side*x if act<2 else (abs(x)*2-1 if act==2 else side*z)
    up = -y if act==1 and storm>.43 else y
    roll = np.sin(2.17*a+.91*z-t)
    chop = np.sin(4.6*z-1.7*x+1.34*t)
    amplitude = .055+.24*go+storm*(.48+.34*low)
    gap = up-(-.77+.31*go+.45*storm+amplitude*(roll+.28*chop))
    # Indigo behind the falling lip and a separate, broken reflection.
    bank = v["near"] | (v["flank"] & (x*side>0))
    deep = ((gap<-.06)&(gap>-.24-.09*low)) & bank
    bed = (up<-.74) & (abs(roll-.16)<.24+.08*low) & bank
    foam = np.clip((.095+.048*storm-abs(gap))*14,0,1)
    light = v["far"]
    foam *= bank | ((x*side<0)&(storm>.45))
    dark = (deep*np.float32(.69)+bed*np.float32(.26+.46*go))*light
    blue = foam*np.float32(.54+.41*low)*light
    spray_light = np.zeros_like(x)
    # A curling lip runs all the way up one bank, with spray thrown back
    # across the direction of travel. A new snare flips the wind.
    k = v["kick"]
    if k<1.35:
        rise = up+.97-2.22*k+.33*roll
        lip = (abs(rise)<.145+.06*low) & (v["near"]|((side*x>0)&(z>-.65)))
        spray_light += lip*np.float32(go*(.78-.31*k))
    snap = v["snap"]
    if snap<1.14:
        arc = .84-1.76*(snap-.46)**2
        air = up-arc+.29*v["swing"]*x+.17*chop
        spray = (abs(air)<.18+.08*grain)&(grain>.36+.24*snap)&bank
        spray_light += spray*light*np.float32(go*max(0.,1-.83*snap))
    if release:
        # The first breaker folds over the top corners in two curling tongues.
        fold = abs(up-.77*np.cos(2.6*a-1.9*t)-.25*z)
        blue += (fold<.265)*np.float32(release*.82)
        spray_light += (fold<.09)*np.float32(release*.48)
    for channel in range(3):
        rgb[:,channel] += (dark*c["deep"][channel]+blue*c["slate"][channel]
                           +spray_light*c["crest"][channel])
    # Seven days, one darkened every four beats as the promised calm ends.
    i = v["sky"]
    day = (x[i]+.77)*4.54
    if storm<.56:
        left = min(7,int(max(0.,s.togo)/4))
        add(rgb,i,c["slate"],(day<left)*(day%1<.38)*(.43+.38*e.air))
    rgb *= s.light*(.12+.88*min(1.,max(0.,s.togo/10)))
    # The nest rides the swell but never leaves the front posts in quiet water.
    # Refract the far half below it. The gold weave stays clear of the sea.
    lean = .053*np.sin(v["clock"]*.48)+(.14*go+.51*storm)*np.sin(t)
    heave = (.08+.54*storm)*np.sin(t*.67)+.27*(low-.5)*go
    i = v["pos"]
    nest = y[i]-heave-lean*x[i]
    braid = abs(abs(nest)-.245)
    add(rgb,i,c["straw"],(braid<.054)*(.05+.90*v["near"][i])*(1-.44*storm)*s.hero_light)
    # The eggs become three feathers when the water breaks. A note travels
    # from the chosen egg over the front corner and out along the wing.
    i,u = v["front"],v["u"]
    home = side*(2-heave-side*lean)
    wing = .97*np.sin(t*.41)*storm
    if v["rounds"]>=4:
        wing += .53*storm*np.cos(t*.62)
    middle = home-side*wing
    delta = u-middle
    if abs(middle)>3.25:
        delta = np.where(delta>4,delta-8,np.where(delta< -4,delta+8,delta))
    voice = max(h.level,np.exp(-v["note"]/.48))
    spread = .165+.175*storm
    tip = abs(delta)
    eggs = delta/spread
    index = np.clip(np.rint(eggs),-1,1)
    chosen = index==v["egg"]-1
    body = abs(eggs-index)<(.285+.093*chosen*voice)
    age = v["note"]
    ripple = abs(tip-(.21+1.37*age))
    shiver = (ripple<.099+.045*storm)*max(0.,1-age/1.25)
    if doubled or release:
        shiver = np.maximum(shiver,(abs(u+middle)<.14+.19*voice)*.54*go)
    shiver *= tip>1.64*spread
    rgb[i[tip<1.68*spread]] *= .06
    add(rgb,i,c["shell"],(body*(.40+.67*chosen*voice)+shiver)*s.hero_light)
    add(rgb,i,c["straw"],(abs(tip-1.61*spread)<.044)*.91*s.hero_light)
    rgb *= min(1.,.17+3.4*f.energy)
