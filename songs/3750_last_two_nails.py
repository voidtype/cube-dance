"""Scatterbrain. Corrugated tin heaves between four rusted nails. The drums
hammer it back down, the bass bows the leading edge, and every lifted syllable
sends a crooked white bird skidding sideways through hail. First one nail
pulls out, then another. At the swell the roof stands on end, held by two
corners. Everything blows through it. In the coda the loose sheet subsides."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Scatterbrain", "artist": "Radiohead", "bpm": 126.0, "seconds": 201}
SWATCHES = {"tin": "#246f94", "rain": "#3461cb", "paper": "#ffeecf",
            "rust": "#eb571b", "zinc": "#55c9e4"}
KNOBS = {"gust": Knob(1., .35, 1.75), "wings": Knob(1., .6, 1.65)}
PADS = {"tear": Pad("fire","rust"), "flock": Pad("fire","paper")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz.astype(np.float32)/1.30).T
    # A route across the eaves, folding round the rafters at either end.
    face = z > .78
    routes = []
    for side in (1,-1):
        i = np.flatnonzero(face & ~cube.corners & ((side*y>.8) | (cube.posts & (side*y>-.48))))
        routes.append((i, x[i]+np.sign(x[i])*(1-side*y[i])))
    roof = np.flatnonzero((y>.8) | cube.posts)
    wind = np.flatnonzero(cube.posts | ((y<-.80) & (z>-.72)))
    return dict(score=Score(fade=False), hero=Hero("voice",335,890),
                x=x,y=y,z=z,face=face, routes=routes, roof=roof, wind=wind,
                rib=np.cos(20*x+9*z+3*y).astype(np.float32),
                lane=a.lane.astype(np.float32), nail=np.flatnonzero(cube.corners & (y>0) & (z>0)),
                beam=np.flatnonzero(cube.rails & (y<0)), turn=0., velocity=0.,
                t=0., gust=0., kick=8., clap=8., tear=99., birds=[], side=1,
                low=0., note=9., pitch=.5, count=0)


def edge(q, r):
    return np.clip((r-np.abs(q))*29+.5, 0, 1)


def paint(rgb, i, colour, amount):
    j = np.flatnonzero(amount>.012)
    if j.size:
        rgb[i[j]] += colour*amount[j,None]


def render(f, rgb):
    st,c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",335,890),birds=[],kick=8.,clap=8.,turn=0.,
                  velocity=0.,tear=99.,note=9.,count=0,low=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    st["t"] += b
    t = st["t"]
    st["note"] += b
    st["kick"] = 0. if e.kick else st["kick"]+b
    st["clap"] = 0. if e.snap else st["clap"]+b
    st["tear"] = 0. if f.pad["tear"].pressed or s.drop else st["tear"]+b
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.25))
    low = st["low"]
    rise = max(0.,min(1.,(24-s.togo)/22))
    torn = max(0.,min(1.,(15-st["tear"])/5))
    sail = max(torn, .76*s.storm if s.drops and s.calm<4 else 0.)
    drive = max(s.drive,.54*min(1.,2*f.energy), sail)
    act = s.scene%3
    st["gust"] += b*f.knob["gust"]*(.42+.33*low+.36*drive+.65*sail)
    gust = st["gust"]
    if e.snap:
        st["side"] *= -1
    # A spring pulled by the wind, with a sharp negative impulse on impact.
    target = .14+.34*low+.12*np.sin(t*.62)+.15*h.level+.22*rise
    if e.kick:
        st["velocity"] -= 1.42*drive
    dt = min(b,.15)
    st["velocity"] += dt*(11*(target-st["turn"])-3.1*st["velocity"])
    st["turn"] = max(.015,min(1.,st["turn"]+st["velocity"]*dt))
    lift = st["turn"]

    # Lifting the sheet reveals a dark cut on the near side. The loose
    # end folds over the audience and comes down both posts at the swell.
    i = st["roof"]
    x,y,z = st["x"][i],st["y"][i],st["z"][i]
    fold = min(1.,st["tear"]*1.4)*sail
    height = (1+z)*.5*(lift+.18*x*np.sin(t*.85))*(1-fold)
    length = height+fold*(1.46+.34*np.sin(t*1.7+x))
    seam = y- .94+length
    side = (z>.76)
    metal = (y>.77) & ((z<.88-height) | (np.abs(x) < .94-.46*lift))
    ridges = np.clip(.59+.52*st["rib"][i], .17, 1.)
    shade = np.where(z<-.78,.105,1.).astype(np.float32)
    sheet = np.maximum(metal*(ridges>.57)*ridges, side*(seam>0)*(.15+.85*(np.cos(y*15+x*4+gust)>.03)))
    power = (.63+.28*drive+.45*sail)*shade
    paint(rgb,i,c["tin"],sheet*power*(.76+.44*sail))
    paint(rgb,i,c["zinc"],edge(seam,.067+.082*low)*side*(.53+.34*drive+.46*sail))
    # A kick hammers across the tin and kicks up a second rusty edge below.
    k = st["kick"]
    if k<1.1:
        dent = edge(np.abs(x)-1.17*k,.24)*(y>.8)*(z>.72)
        paint(rgb,i,c["rust"],dent*drive*shade*(1-.6*k))
    i = st["nail"]
    free = (st["z"][i]>0) & (rise+.95*sail > np.where(st["x"][i]>0,.26,.70))
    paint(rgb,i,c["rust"],np.where(free,.04,.33+.53*e.thump+.26*low)*np.where(st["z"][i]>0,1.,.46))
    # Rust trails the nails as they pull clear in succession.
    i = st["beam"]
    a = np.minimum(abs(st["x"][i]),abs(st["z"][i]))
    # The loose piece skates from one side to the other.
    skid = (st["x"][i]>0) == bool((e.beats//8)%2)
    warp = a-.84+.76*low
    paint(rgb,i,c["rust"],edge(warp,.11+.09*low)*(.29+.57*drive)*(st["z"][i]>.75)*skid)
    if k<1:
        paint(rgb,i,c["zinc"],edge(a-1+k,.16)*drive*(1-k)*.86*(st["z"][i]>0))

    # Oblique hail. Three different winds, each one raked across the posts
    # at a different angle. A snare tears a broad rent across this pattern.
    i = st["wind"]
    x,y,z = st["x"][i],st["y"][i],st["z"][i]
    lane = st["lane"][i]
    slant = (.24,.53,-.32)[act]
    slip = .48*x + slant*y + .18*z
    hail = (slip*(2.3+lane)+lane*5-gust*(.61+lane*.35))%1
    near = np.where(z>.75,1.,.16+.24*sail).astype(np.float32)
    paint(rgb,i,c["rain"],(hail<.074+.11*drive+.105*sail)*near*(.19+.52*drive+.35*sail))
    if st["clap"]<1.3:
        rake = edge(y+.41*x*st["side"]-.96+1.59*st["clap"],.18)
        paint(rgb,i,c["zinc"],rake*near*drive*.79)
    if sail:
        scrap = (slip*1.65-gust*.68+lane*.4)%1
        paint(rgb,i,c["paper"],(scrap<.145)*near*sail*.72)
        # The upended roof leaves two long bright ribs facing the crowd.
        paint(rgb,i,c["rain"],(y>-.84)*(y<.87)*(z>.76)*(lane<.6)*sail*.81)
    rgb *= (1-.77*rise)*(1-.27*h.shine)

    # Ejected nail heads trace the moment of release on the front uprights.
    i,q = st["routes"][0]
    for sign,start in ((1,.26),(-1,.70)):
        dist = (rise-start)*3.8
        if 0<dist<1.68:
            paint(rgb,i,c["rust"],edge(q-sign*(1+dist),.14)*.96)
    # Two wings separated by air. A tucked wing suddenly opens again
    # as the bird is caught by the crosswind. The newest owns the vocal.
    call = h.note or (h.on and st["note"]>.52 and abs(h.pitch-st["pitch"])>.22)
    burst = s.drop or f.pad["flock"].pressed
    if call or burst:
        st.update(note=0.,pitch=h.pitch,count=st["count"]+1)
        for j in range(5 if burst else 1):
            d = 1 if (st["count"]+j)%3 else -1
            st["birds"].append([j%2 if burst else int(st["count"]%4==0), d, -.23*j, .81+.46*h.pitch+.12*j])
        st["birds"] = st["birds"][-5:]
    for bird in st["birds"]:
        side, direct, age, speed = bird
        bird[2] += b*1.32*speed*f.knob["gust"]
        if age<0 or age>3.1:
            continue
        i,q = st["routes"][side]
        pos = direct*(-1.62+1.13*age+.19*np.sin(age*5))
        gap = direct*(q-pos)
        wing = (.16+.18*abs(np.sin(age*4.6)))*f.knob["wings"]
        body = np.maximum(edge(gap,.062),edge(gap+wing,.054+.18*wing)*.74)
        paint(rgb,i,c["paper"],body*min(1.,(3.1-age)*2)*(.91+.29*h.level)*(1-.58*rise))
    st["birds"] = [r for r in st["birds"] if r[2]<3.1]
    rgb *= min(1.,.2+f.energy*2.4)
