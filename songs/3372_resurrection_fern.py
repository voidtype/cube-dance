"""A dry fist skitters along the front sill. Each voice shakes down one
silver drop, each impact loosens a curled finger. At the first downpour
the fist bursts into twelve serrated fronds with hot pink tips. The duet
sends the two halves up in canon. In the last shower they grow down as
well as up, touching tip to tip on the clap."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Rain On Me (with Ariana Grande)", "artist":"Lady Gaga, Ariana Grande", "bpm":123.0, "seconds":182}
SWATCHES = {"husk":"#d06419","fern":"#00d73f","bud":"#ff087b","rain":"#b0eaff"}
KNOBS = {"fronds":Knob(1.,.4,1.5), "rainfall":Knob(1.,.3,2.)}
PADS = {"shower":Pad("fire","rain"), "bloom":Pad("hold","bud")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.30).T
    flat = abs(x)<abs(z)
    floor = np.flatnonzero(~cube.posts & (y<0))
    roof = np.flatnonzero(~cube.posts & (y>0))
    i = np.flatnonzero(cube.posts)
    # A narrow vein and two alternating sets of leaflets on each stalk.
    side = np.sign(x[i])
    face = z[i]>0
    lane = (abs(x[i])>.91).astype(np.float32)
    return dict(hero=Hero("voice",365,1170), score=Score(),floor=floor,roof=roof,
                x=x,z=z,d=np.where(flat,x,z),flat=flat,diag=cube.diagonals,
                post=i,up=(y[i]+.81)/1.62,side=side,face=face,lane=lane,
                vein=(abs(x[i])+abs(z[i])>1.94),t=0.,start=0,wind=0.,
                wet=0.,which=1,note=9.,pitch=.5,rain=[],clap=9.,kick=9.,
                roots=0.,shower=9.,low=0.,act=0)


def add(rgb,i,colour,v):
    j = np.flatnonzero(v>.01)
    q,a = i[j],v[j].astype(np.float32)
    for ch in range(3):
        rgb[q,ch] += a*colour[ch]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",365,1170),t=0.,start=0,wind=0.,wet=0.,rain=[],
                  clap=9.,kick=9.,note=9.,roots=0.,shower=9.,low=0.,act=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        st.update(t=0.,start=e.beats,wet=1.,act=s.drops)
        if f.track and f.track.phrase:
            st["act"] = max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                        for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1))
    st["t"] += b
    n,t = e.beats-st["start"],st["t"]
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["clap"] = 0. if e.snap else st["clap"]+b
    st["shower"] = 0. if f.pad["shower"].pressed else st["shower"]+b
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.18))
    flood = max(0.,min(1.,(11-s.since)/2))
    go = max(s.drive,flood)
    full = max(flood,float(f.pad["bloom"].held),s.storm*go if s.drops else 0.)
    rain = max(full,min(1.,max(0.,3-st["shower"])))
    side = 1 if n//8%2 else -1
    st["note"] += b
    sing = h.note or (h.on and abs(h.pitch-st["pitch"])>.16 and st["note"]>.32)
    if sing or f.pad["shower"].pressed or s.drop:
        st.update(which=-st["which"],pitch=h.pitch,note=0.)
        st["rain"] = st["rain"][-4:]+[[0.,st["which"],.82+.52*h.pitch]]
    st["wet"] *= np.exp(-b/(7 if go>.4 else 3))
    for bead in st["rain"]:
        was = bead[0]
        bead[0] += b*bead[2]
        if was<1<=bead[0]:
            st["wet"] = min(1.,st["wet"]+.24)
    st["rain"] = [q for q in st["rain"] if q[0]<1.32]
    opening = min(1.,st["wet"]*.43+.30*go+.55*full)
    st["roots"] += (opening-st["roots"])*(1-np.exp(-b/.65))
    st["wind"] += b*(.34+.28*go)
    curl = st["roots"]
    low = st["low"]
    # The old ball of curled fingers rolls bodily along the front. Pairs
    # of roots split from it on the kick and take hold of the corners.
    i = st["floor"]
    x,z,d = st["x"][i],st["z"][i],st["d"][i]
    close = (z>.8)
    pivot = .63*(1-full)*np.sin(st["wind"])*(1-.68*curl)
    gap = abs(x-pivot)
    shell = (gap<.34+.10*low)&close
    ribs = .43+.57*(np.sin(29*(x-pivot)+t*1.5)>.0)
    add(rgb,i,c["husk"],shell*ribs*(1-full)*.94)
    length = .18+.66*curl+.27*low
    reach = np.where(close,gap,1-d)
    support = np.where(close,1.,np.where(st["flat"][i],.06,.68*go*(x*side>0)))
    blade = (reach<length)&(np.cos(17*reach-2*t)>.0)
    add(rgb,i,c["fern"],blade*support*(.20+.78*curl))
    wave = abs(reach-.1-min(2.,st["kick"]*1.68))
    add(rgb,i,c["bud"],np.clip((.24-wave)*18,0,1)*support*go*max(0.,1.25-st["kick"]))
    add(rgb,i,c["bud"],(abs(reach-length)<.12)*support*curl)
    # Veins reach up first, with leaves unrolling behind in left/right
    # pairs. The second shower delays one singer, the third inverts it.
    i,u,x,front = st["post"],st["up"],st["side"],st["face"]
    angle = t*np.pi*(.5 if n//16%2 else .25)
    phase = angle+x*(.8 if st["act"]==2 else .34)*side+(~front)*1.6
    active = np.where(front,1.,.07+.40*full*(x==side)).astype(np.float32)
    height = (.06+.43*curl+.24*low+.21*full+.18*np.sin(phase)+.15*e.thump)
    if s.since<1.5:
        height = .30+.68*(1-(1-s.since/1.5)**3)
    height = np.clip(height*f.knob["fronds"],.09,.99)
    twin = st["act"]>=3 or (s.scene%3==2 and full>.45)
    if twin:
        height = np.minimum(.48,height*.46+.16*e.crack)
    v = np.minimum(u,1-u) if twin else u
    lag = height-v
    teeth = np.sin(36*lag+st["lane"]*3.14+1.4*np.sin(phase))>.06
    leaf = (lag>.06)&(st["vein"]|teeth)
    add(rgb,i,c["fern"],leaf*active*(.17+.71*curl+.33*full))
    bud = np.clip((.10+.035*h.level-abs(lag))*32,0,1)
    add(rgb,i,c["bud"],bud*active*(.25+.55*curl+.28*full))
    # Storm needles occupy alternate strips, with a different flight
    # on each side. The voice drops below cut across all the strips.
    if rain>.05:
        line = (u+t*1.39+st["lane"]*.48+x*.16+(~front)*.28)%1
        add(rgb,i,c["rain"],np.clip(1-line/(.22*f.knob["rainfall"]),0,1)*rain*active)
    j = st["roof"]
    d,z = st["d"][j],st["z"][j]
    w = np.where(z>.70,1.,np.where(z>-.5,.60*go,.05))
    edge = abs(d)
    clap = min(1.5,st["clap"]*1.9)
    arc = np.clip((.22-abs(edge-clap))*12,0,1)
    add(rgb,j,c["rain"],arc*w*(.30+.58*go))
    tassel = (np.cos(13*d+side*t*1.5)>.32)&~st["diag"][j]
    add(rgb,j,c["fern"],tassel*w*full*(.62+.35*low))
    add(rgb,j,c["bud"],st["diag"][j]*w*(.26+.62*rain+.30*e.crack))
    glint = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,3*e.air)
    add(rgb,j,c["rain"],(np.sin(21*d)>.65)*w*glint)
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))
    for age,hand,speed in st["rain"]:
        gap = u-(1-age**1.65)
        bead = np.clip((.134-abs(gap))*36,0,1)
        tail = np.clip(1-gap/.46,0,1)*(gap>.13)*.48
        v = (x==hand)*front*(bead+tail)*s.hero_light
        rgb[i] *= (1-.87*v[:,None])
        add(rgb,i,c["rain"],v)
        if age> .92:
            j = st["floor"]
            splash = abs(st["x"][j]-hand)+abs(st["z"][j]-1)
            add(rgb,j,c["rain"],(abs(splash-.15-(age-.92)*1.6)<.11)*max(0.,1.32-age)*2*s.hero_light)
    rgb *= min(1.,.24+3*f.energy)
