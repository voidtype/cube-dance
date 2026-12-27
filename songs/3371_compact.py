"""A gold powder compact on the night bus. Bass pries the lid away from the
pan, a crack of peach opening to a silver mirror. The voice dabs a powder puff
along the front, its reflection answering above. Clap it shut on the drop and
only the airborne ring of rose dust remains. The second snap sends two rings
through each other and leaves the mirror on the underside."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Woman Like You", "artist": "kryptogram", "bpm": 120.0, "seconds": 245}
SWATCHES = {"gold":"#ffad19", "peach":"#ff6336", "silver":"#afdcff",
            "powder":"#ff1672", "puff":"#ffe4ce", "rouge":"#c00045"}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    posts = np.flatnonzero(cube.posts | cube.corners)
    rims = np.flatnonzero(cube.rails)
    # Include the turn onto the side rails in distance along each gilt lip.
    along = np.where(abs(z)>abs(x),x,np.sign(x)*(2-z))
    front = np.flatnonzero(z>.78)
    ang = np.arctan2(y,x)
    return dict(score=Score(), hero=Hero("voice",300,940), x=x,y=y,z=z, p=posts,
                r=rims, u=along[rims], f=front, grain=g.grain, lane=g.lane.astype(np.float32),
                rad=np.hypot(x,y), waves=[(np.sin(ang*j),np.cos(ang*j)) for j in range(2,6)],
                tick=0., snap=9., kick=9., lid=.06,
                base=0, dabs=[], hand=1, roll=0., bass=0., turn=0.)


def light(rgb,i,tone,a):
    k = np.flatnonzero(a>.01)
    rgb[i[k]] += tone*a[k,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",300,940), tick=0.,snap=9.,kick=9.,lid=.06,
                  base=0,dabs=[],roll=0.,bass=0.,turn=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        st.update(base=e.beats, lid=.02,dabs=[],roll=0.)
    st["tick"] += b
    t = st["tick"]
    n = e.beats-st["base"]
    flip = n//8%2
    split = n//16%2
    later = s.drops>=2
    if s.drops and f.track and f.track.phrase:
        later = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                    for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))>=2
    act = (s.scene+int(later))%3
    burst = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,burst)
    dance = max(burst,s.storm*go if s.drops else 0.)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    k,q = st["kick"],st["snap"]
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-b/.18))
    bass = st["bass"]
    if e.beat and n%4==0:
        st["roll"] = (st["roll"]+(.12+.22*bass)*go)%1.
    opening = .19+.54*st["roll"]+.30*bass
    if not s.drops:
        opening *= min(1.,.14+t/20)
    if s.calm>5:
        opening = .16+.10*np.cos(t*.34)
    opening *= min(1.,s.togo/6)*min(1.,s.since/6)
    st["lid"] += (opening-st["lid"])*(1-np.exp(-b/.47))
    st["turn"] += b*(.3+.56*bass+.5*dance)
    a = st["turn"]
    # The catch recoils from each clap. The two lips meet at a fixed
    # hinge on the rear posts. A thin line of peach leaks through the seam.
    lid = st["lid"]*(1-.68*np.exp(-q/.21))
    case = (1-min(1.,max(0.,(5-s.since)/3)))*(.65+.35*go)
    i = st["p"]
    x,y,z = st["x"][i],st["y"][i],st["z"][i]
    depth = np.where(z>0,1.,.11)
    gap = .084+lid*(.48+.38*z)+.065*x*np.sin(t*.79)
    off = abs(y)-gap
    inside = abs(y)<gap-.04
    edge = abs(off)<.074+.025*go
    rim = np.where((y>0)^later,1.,.24)
    light(rgb,i,c["gold"],edge*case*depth)
    light(rgb,i,c["peach"],inside*(off>-.225)*(off<-.113)*(rim<1)*case*depth*.69)
    light(rgb,i,c["silver"],inside*(off>-.23)*(off<-.113)*(rim==1)*depth*case*.63)
    light(rgb,i,c["puff"],(abs(y)<.065)*(z>0)*case*(.26+.67*np.exp(-q/.32)))
    # Polished arcs, with a travelling specular highlight and a wide
    # powder cake below. On the backbeat it catches the lights of the bus.
    i,u = st["r"],st["u"]
    z,y = st["z"][i],st["y"][i]
    top = (y>0)^later
    side = np.where(z>-.75,1.,.17)
    d = abs(u)
    length = .32+.49*lid+.29*bass
    bevel = (d>length)&(d<length+.19)
    hit = abs(d-1.66*min(1.,q*1.25))
    knock = abs(d-2.42*k)
    light(rgb,i,c["gold"],bevel*side*case)
    light(rgb,i,c["powder"],(~top)*(d<length)*case*side*(.50+.32*bass))
    shine = abs(u-.93*np.sin(a))
    light(rgb,i,c["silver"],top*(shine<.24+.39*lid)*case*side*(.49+.26*e.air))
    light(rgb,i,c["puff"],top*(hit<.29)*max(0.,1.-q)*side*go)
    light(rgb,i,c["peach"],(~top)*(knock<.34)*side*max(0.,1.-k)*go)
    # A round cloud escapes the instant the compact shuts. It starts
    # at the hinge, billows forward, then floats free of the case.
    release = min(1.,max(0.,(s.since-1.15)*2))
    rgb *= release
    if dance>.035:
        sn,cs = st["waves"][act]
        fs,fc = st["waves"][3]
        wave = .14*(sn*np.cos(a)-cs*np.sin(a))+.06*(fs*np.cos(a*2)+fc*np.sin(a*2))
        for j in range(1+int(later or act==2)):
            i = st["f"] if j else slice(None)
            z,drift = st["z"][i],wave[i]
            radius = 1.12+.095*np.sin(a*1.6)+.13*e.thump
            if s.since<1.6:
                radius = .96+.39*np.sin(1.97*s.since)
            r = st["rad"][i]-radius+drift*(1-2*j)+.14*(1-z)
            dust = st["grain"][i]
            cloudy = abs(r+.135*(dust-.5))<(.085+.042*bass+.054*(1-release))
            lit = (.33+.67*(z>.56))*(.33+.67*dust)*dance*(1.6-.6*release)
            if j:
                lit *= .69
            loc = np.flatnonzero(cloudy & (dust>.19))
            led = st["f"][loc] if j else loc
            rgb[led] += c["peach" if j else "powder"]*lit[loc,None]*1.27
            sparkle = (abs(r)<.055)&(dust>.66)
            led = st["f"][sparkle] if j else sparkle
            rgb[led] += c["puff"]*lit[sparkle,None]
    rgb *= s.light*(.20+.80*min(1.,s.togo/8))*(1-.19*h.shine)
    # Each syllable stamps a new round dab on the pan and leaves a
    # print. The silver reflection follows the puff up into the lid.
    if h.note or s.drop:
        st["hand"] *= -1
        pos = (.16+.72*h.pitch)*st["hand"]
        st["dabs"] = [[pos,0.]]+st["dabs"][:2]
    i = st["f"]
    x,y = st["x"][i],st["y"][i]*(-1 if later else 1)
    for j,dab in enumerate(st["dabs"]):
        pos,age = dab
        dab[1] += b
        if age>1.5:
            continue
        fade = np.exp(-age/.61)
        r = np.hypot(x-np.where((y>0)&bool(flip),-pos,pos),abs(y)-.96)
        dabsize = .21+.16*fade+.13*h.level
        ink = s.hero_light*fade*min(1.,.4+s.togo/8)*release
        light(rgb,i,c["puff"] if not j else c["rouge"],(r<dabsize)*(y<0)*ink*1.3)
        light(rgb,i,c["silver"],(abs(r-dabsize)<.104)*(y>0)*ink*(.52+.42*split))
    if s.since<.04:
        rgb.fill(0)
    rgb *= min(1.,.14+3*f.energy)
