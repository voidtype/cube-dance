"""My Dreams. Ten mallards doze on the log, each breathing at its own rate.
One end bird keeps a gold eye open. The voice blows a lilac dream up just
one side, stopping at the middle of the sky. On the chorus they all shuffle
one place. The eye changes ends and the dream opens in rose and midnight
blue. In the heavy bridges the two halves cross overhead and dive back down."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "My Dreams - Zero T Remix", "artist": "London Elektricity/Robert Owens/Zero T", "bpm": 174.0, "seconds": 267}
SWATCHES = {"down": "#cc6126", "eye": "#ffcf00", "lilac": "#9660ff",
            "rose": "#ff166f", "midnight": "#172bff", "pearl": "#ffe1f7"}
KNOBS = {"breath": Knob(1.,.35,1.65), "float": Knob(1.,.55,1.6)}
PADS = {"change ends": Pad("fire","eye"), "dream": Pad("hold","rose")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    deep = cube.rails & (abs(z)<abs(x))
    left = x<0
    sky = (cube.posts | ((y>0)&~deep))
    i = np.flatnonzero(sky)
    # An arch over the log, zero at either foot, three at the crown.
    u = np.where(cube.posts,1+y,3-abs(x))
    log = np.flatnonzero((y<0)&~cube.posts&~deep&(z>0))
    return dict(score=Score(), hero=Hero("voice",315,1050),
                log=log, seat=(x[log]+1)*5, keel=y[log], eye=cube.diagonals[log],
                sky=i, u=u[i], near=z[i]>0,
                side=np.where(left[i],-1.,1.).astype(np.float32),
                lane=a.lane[i].astype(np.float32), depth=np.flatnonzero(deep),
                z=z[deep], top=y[deep]>0, 
                clock=0., float=0., kick=9., snap=9., wing=1, start=0, end=1,
                age=99., changes=0, sighs=[], pitch=0., note=9., low=0., opened=0.,
                phrase=None, due=False, pick=0)


def mist(d, r):
    t = np.maximum(0.,1.-np.square(d/r))
    return t*t


def lay(rgb, pixels, tint, amount):
    at = np.flatnonzero(amount>.008)
    val = amount[at].astype(np.float32,copy=False)
    for k in range(3):
        rgb[pixels[at],k] += tint[k]*val


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",315,1050), age=99., kick=9.,snap=9.,changes=0,
                 start=0,end=1,sighs=[],note=9.,low=0.,opened=0.,phrase=None,due=False,
                 float=0.,clock=0.,pick=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["age"] += b
    v["note"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.19))
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["wing"] *= -1
    # The quiet early chorus is followed by two much heavier bridge
    # entries. Wait for sound before the next watch changes hands.
    ph = f.track.phrase if f.track else None
    if ph and ph.time!=v["phrase"]:
        v["due"] = ph.kind=="bridge" and v.get("kind")!="bridge"
        v.update(phrase=ph.time,kind=ph.kind)
    exchange = v["due"] and (e.beat or e.kick) and f.energy>.1
    if s.drop or exchange or f.pad["change ends"].pressed:
        v.update(start=e.beats,age=0.,changes=v["changes"]+1,end=-v["end"],
                 due=False,opened=1.,sighs=[],float=0.)
    age,low,t = v["age"],v["low"],v["clock"]
    n = e.beats-v["start"]
    act = (n//32+max(0,v["changes"]-1))%4
    cross = v["changes"]>=2
    surge = np.clip((12-age)/4,0.,1.)
    go = max(s.drive,surge)
    wide = max(surge,float(f.pad["dream"].held),s.storm,
               s.drive if v["changes"] or s.opened>48 else 0.)
    v["opened"] += (wide-v["opened"])*(1-np.exp(-b/2))
    full = v["opened"]
    v["float"] += b*f.knob["float"]*(.24+.34*go+.21*low)
    rise = v["float"]
    # Syllables lift a new bubble from a different bird. Pitch also
    # catches changes within a sustained vowel.
    if h.note or (h.on and v["note"]>.33 and abs(h.pitch-v["pitch"])>.14):
        v.update(note=0.,pitch=h.pitch,pick=(v["pick"]+3)%10)
        side = -v["end"] if full<.4 else (1 if v["pick"]<5 else -1)
        v["sighs"] = v["sighs"][-2:]+[[0.,side,h.pitch]]
    # The log. A dark separator before every back, a soft highlight on
    # top, and one bead in the end lacing. Feet tuck in with the kick.
    i = v["log"]
    step = min(1.,age/1.35)
    shuffle = step*step*(3-2*step)
    q = v["seat"]+v["end"]*(1-shuffle)
    seat = np.floor(q)
    bird = (seat-v["changes"])%10
    breath = .5+.5*np.sin(t*f.knob["breath"]*(.42+.031*bird)+2.4*bird)
    kick = np.exp(-v["kick"]/.36)
    watch = seat==(9 if v["end"]>0 else 0)
    foot = abs(q-seat-.5)
    body = mist(foot,.29+.13*breath+.042*kick)
    feather = ((v["keel"]>-.93) | (breath>.57))*(.50+.27*breath+.17*kick)
    lay(rgb,i,c["down"],body*(.21+feather))
    lay(rgb,i,c["lilac"],(bird==v["pick"])*body*h.level)
    eye = (watch & (foot<.18)) | (v["eye"] & (abs(v["seat"]-(5+v["end"]*4.8))<.98))
    lay(rgb,i,c["eye"],eye*(.96-.62*np.sin(np.pi*step)))
    # On kicks a pair of ripples spread away from under the row. On
    # snares the reflection breaks up into pearl feathers in the rafters.
    i = v["depth"]
    z,top = v["z"],v["top"]
    wave = 1-z-2.36*v["kick"]
    wake = mist(wave,.34)+.51*mist(wave+.65,.19)
    lap = mist(np.sin(z*3+rise*2),.22+.19*low)
    lay(rgb,i,c["midnight"],~top*(.84*wake+.66*lap)*go)
    lay(rgb,i,c["lilac"],~top*wake*.55*go)
    sweep = mist(1-z-2.75*v["snap"],.38)
    lay(rgb,i,c["pearl"],top*sweep*(.27+.45*go))
    lay(rgb,i,c["rose"],top*lap*full*(.40+.25*low))
    # Two folded wings over the birds. As the sub rolls, the outer rim
    # and the inside curl in opposite directions. Silence leaves one half.
    i,u,sign = v["sky"],v["u"],v["side"]
    near = v["near"]
    visiting = sign==v["end"]
    open_side = np.where(visiting,full,1.).astype(np.float32)
    weight = open_side*np.where(near,1.,.085*go+.31*surge).astype(np.float32)
    offset = .19*np.sin(2.5*u+rise*1.35+v["lane"]*3)
    centre = 1.52+(.84+.32*low)*np.sin(rise*(1.12 if act==2 else .82)+.62*sign*(n//8%2))
    if act==1:
        centre = 1.5+sign*(centre-1.5)
    elif act==3:
        centre = .56+abs(centre-1.5)*1.84
    if age<4:
        centre = .24+2.62*(1-(1-age/4)**2)
        if cross:
            centre = np.where(visiting,3.-centre,centre)
    r = .42+.25*low+.52*surge
    distance = u-centre+offset
    cloud = mist(distance,r)
    rim = mist(abs(distance)-r*.88,.11+.06*low)
    coloured = cloud*weight*(.54+.39*go+.22*surge)
    rose = visiting if n//16%2==0 else ~visiting
    lay(rgb,i,c["rose"],rose*coloured*full)
    lay(rgb,i,c["midnight"],~rose*coloured*full)
    lay(rgb,i,c["lilac"],(1-full)*coloured+rim*weight*(.37+.36*low))
    # Snare opens the crown like the pages of a book. Kicks send
    # two deep blue waves up the arch, swelling into a full sky at dawn.
    flip = 3-u-2.95*v["snap"]
    lay(rgb,i,c["rose"],mist(flip,.36)*weight*go*(.52+.39*(sign==v["wing"])))
    lay(rgb,i,c["midnight"],mist(u-2.8*v["kick"],.40)*weight*go*.86)
    if surge:
        seam = abs(u-2.9+1.13*(age%4))
        lay(rgb,i,c["lilac"],mist(seam,.63)*surge*weight*.71)
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))
    # One pearl per note. In the bridge a pearl can get all the way
    # over the crown and come down on the other side of the log.
    for cloud in v["sighs"]:
        cloud[0] += b*f.knob["float"]*(.63+.52*cloud[2]+.26*go)
        a,side,pitch = cloud
        d = np.where(sign==side,u,6-u) if cross and full>.48 else np.where(sign==side,u,10.)
        gap = d-a-.14
        power = min(1.,max(0.,(5.98-a)/2))*s.hero_light
        lay(rgb,i,c["pearl"],near*mist(gap,.22+.14*pitch)*power*.91)
        lay(rgb,i,c["lilac"],near*mist(gap+.22,.32)*power*.51)
    v["sighs"] = [q for q in v["sighs"] if q[0]<(6 if cross else 3.46)]
    np.minimum(rgb,.90,out=rgb)
    rgb *= .19+.81*min(1.,3.5*f.energy)
