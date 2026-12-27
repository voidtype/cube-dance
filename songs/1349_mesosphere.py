"""Bad Red. Bruised thunderheads bunch along the foot of the rig. A kick sends
a blue leader up through the cloud, and the high repeating call ignites a red
sprite above it. On the drop three vast bells hang in the sky, their frayed
tentacles dripping all the way back to earth. Later strikes turn the bells inside out."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bad Red", "artist": "Culture Shock", "bpm": 174.0, "seconds": 293}
SWATCHES = {"storm": "#53436b", "leader": "#8996ed", "sprite": "#ff0b01",
            "ember": "#920017", "heart": "#ff9563", "arc": "#ff3433"}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # The three parallel strips on a truss have distinct strand lengths.
    # Keep one strand nearly continuous, let the others break into droplets.
    i = np.flatnonzero(g.post)
    rank = np.where(z[i]>0,0,2)+(x[i]>0).astype(int)
    thread = g.lane[i].astype('f')
    depth = 1.-y[i]
    j = np.flatnonzero((y<-.83) & (z>-.45))
    folds = 5.3*x[j]+3.7*z[j]+.38*np.sin(7*x[j]-6*z[j])+.29*g.lane[j].astype('f')
    k = np.flatnonzero((y>.83) & ((z>-.76) | g.corner))
    sky = g.gaps[k][:,[3,7,2,6]]*2.
    nearest = sky.argmin(1)
    radius = sky.min(1)
    return dict(score=Score(),call=Hero("lead",493,822), thunder=Hero("bass",78,224),
                stalk=(i,rank,depth,thread, np.sin(depth*17.+thread*21.)*.07),
                cloud=(j,folds,x[j],z[j],g.grain[j],g.corner[j]),
                crown=(k,nearest,radius,g.corner[k],cube.diagonals[k],g.lane[k].astype('f')),
                bloom=np.zeros(4,'f'), pitch=np.full(4,.5,'f'), age=np.full(4,10.,'f'),
                roll=0., clock=0., boom=8., crack=8., beat=0, which=0, bolt=0,wind=0.)


def glow(rgb,i,color,a):
    for ch in range(3):
        rgb[i,ch] += color[ch]*a


def render(f,rgb):
    st,c = f.state,f.colour
    h,bass = st["call"],st["thunder"]
    s = st["score"].follow(f,h)
    dt,e = f.dt/s.span,s.ear
    bass.hear(f.audio,e,f.dt,s.span)
    if f.discontinuity:
        st.update(roll=0.,clock=0.,boom=8.,crack=8.,beat=0,which=0,bolt=0,wind=0.)
        st["bloom"][:] = 0.
        st["age"][:] = 10.
    if s.drop:
        st.update(clock=0.,beat=0,boom=0.,crack=0.)
        st["age"][:] = 0.
        st["bloom"][:] = 1.
    if e.beat:
        st["beat"] += 1
    bar = st["beat"]//8%4
    act = (st["beat"]//32+s.drops)%3
    if e.kick:
        st["boom"] = 0.
        st["bolt"] = 1-st["bolt"]
    if e.snap:
        st["crack"] = 0.
    if h.note:
        # The high call makes a wide bell, the lower reply a narrow one.
        who = 1-st["which"] if bar in (0,3) else int(h.pitch>.43)
        st["which"] = who
        st["pitch"][who] = h.pitch
        st["bloom"][who] = 1.
        st["age"][who] = 0.
        if act==2 or s.storm>.7:
            st["bloom"][3-who] = .76
            st["age"][3-who] = 0.
    alive = min(1.,3.8*f.energy)
    big = s.since<9
    drive = max(s.drive,.78*e.drive,float(big))
    storm = max(float(big),s.storm)
    invert = s.drops>1 and s.drops%2==0
    hush = min(1.,.18+.10*max(0.,s.togo)) if s.since>12 else 1.
    st["roll"] += (bass.level*.63+e.rumble*.37-st["roll"])*(1.-np.exp(-dt/.36))
    st["wind"] += dt*(.29+drive*.49)
    st["clock"] += dt
    t, low, wind = st["clock"],st["roll"],st["wind"]
    kick,snap = st["boom"],st["crack"]
    st["boom"] += dt
    st["crack"] += dt
    st["age"] += dt
    st["bloom"] *= np.exp(-dt/(.79+.61*drive))
    # A fresh current feeds three standing columns behind the short eruptions.
    keep = np.array((1.,1.,bar%2==0,bar%2==1),'f')
    base = np.array((.18,.18,.0,.0),'f')*drive
    base[st["which"]] += .22+h.shine*.22
    strength = np.maximum(st["bloom"],np.maximum(base, keep*storm*(.96 if big else .74)))
    if big:
        strength[2:] *= keep[2:]
    # Two waves moving against each other tear holes in the storm deck.
    j,fold,x,z,noise,corner = st["cloud"]
    rolling = np.sin(fold-wind)+.51*np.sin(fold*2.35+wind*1.55)
    cloud = np.clip((rolling+.78*low-.36)*2.6,0,1)*(.78+.22*noise)
    flash = np.clip(1.-np.abs(x-(1. if st["bolt"] else -1.))*.62-kick*1.65,0,1)
    cloud *= np.where(z>0,1.,.62)*np.where(corner,.64,1.)
    glow(rgb,j,c["storm"],cloud*(.72+.84*low+.46*drive))
    glow(rgb,j,c["leader"],cloud*flash*drive*.83)
    # An upstroke with a ragged trailing edge, followed by free-falling
    # red streamers. They fall at different rates on the three wires.
    i,rank,d,lane,fray = st["stalk"]
    front = rank<2
    up = 2.-d
    age = st["age"][rank]
    length = (.47+1.14*low+.49*storm+.5*big)*(.43+.73*lane)
    length += .20*np.sin(wind*2.5+lane*6.+rank)+fray
    q = up if invert else d
    under = np.clip(9*(length-q),0,1)
    hot = strength[rank]
    bead = (q*(1.5+lane) - t*(1.32+.47*lane)+rank*.36)%1.
    stream = (.20+.80*np.clip((.62-bead)*3.,0,1))*under
    # A long dark interval between droplets on the outer filaments.
    broken = (bead>.65) & (lane<.75) & (q>.32)
    stream[broken] = 0.
    under[broken] = 0.
    fall = np.clip(1.-np.abs(q-(age*(1.38+lane)))*3.7,0,1)
    glow(rgb,i,c["ember"],hot*under*.63)
    glow(rgb,i,c["sprite"],hot*(stream+.76*fall))
    strike = (rank%2==st["bolt"]) | big
    shock = np.clip(1.-np.abs(up-3.25*kick+lane*.31+fray)*1.93,0,1)
    glow(rgb,i,c["leader"],shock*strike*drive*np.where(front,1.06,.51))
    glow(rgb,i,c["heart"],hot*fall*(lane>.35)*.65)
    rgb *= alive*hush*s.light

    # Red jellyfish bells spread over a corner in three directions. A
    # snare dislodges a separate ring that leaps away across the canopy.
    k,which,r,corner,lace,lane = st["crown"]
    power = strength[which]
    size = .11+.30*st["pitch"][which]+.28*power+.15*big
    size += .06*np.sin(wind*2.+which+lane*5.)
    shell = np.clip(1.-np.abs(r-size)*6.5,0,1)
    cap = (r<size)*np.where(corner & ~lace,.54,1.)*((which<2) | (power>.48))
    ring = np.clip(1.-np.abs(r-(.18+1.63*snap))*4.5,0,1)
    show = alive*hush*s.hero_light
    glow(rgb,k,c["sprite"],show*power*(cap*.92+shell*.72)*(1. if big else 1.-.26*(which!=st["which"])))
    glow(rgb,k,c["arc"],ring*drive*alive*hush*s.light*(.68+.32*(which<2)))
    core = np.clip(1.-st["age"][which]*1.76,0,1)
    glow(rgb,k,c["heart"],(lace | (r<.19))*power*show*(.17+.74*core))
