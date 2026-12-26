"""Dubplate SZN. A silver edge rocks about two bearings on the front posts.
Each bass attack bites the blank, leaving a tight purple curl on the cutting bed.
The kick bucks the platter, the snare blows the shaving up the side. At the first
drop the black disc flips to a blood-orange B-side. At the second it splits and
the two halves seesaw against one another over the cutter."""
import numpy as np
from cube_dance.songkit import Place, Hero, Score

API = 1
SONG = {"title": "237. Lens - Dubplate SZN", "artist": "", "bpm": 174.0, "seconds": 190}
SWATCHES = {"silver": "#bdc5e3", "cut": "#fff3e6", "rim": "#ff3005",
            "hot": "#ff8341", "curl": "#ae23e5", "vinyl": "#5417ac"}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    bed = np.flatnonzero((y<-.74)&(z>.74))
    posts = np.flatnonzero(cube.posts | (g.corner & (z>0)))
    top = np.flatnonzero((y>.74)&(z>.74))
    # Coordinate folded up over the shoulder and onto the roof.
    travel = np.where(abs(x)>abs(y),1+y,np.where(y>0,3-abs(x),abs(x)-1))
    face = np.flatnonzero(z>.75)
    return dict(s=Score(), h=Hero("bass",48,232),x=x,y=y,z=z,face=face,
                posts=posts, bed=bed, top=top, path=travel[face],
                kick=9., crack=9., tooth=0., count=0, curls=[], first=0,
                t=0., bass=0., lean=0., side=1, chip=0., split=False,
                light=np.where(z>.74,1.,np.where(z>-.75,.61,.4)).astype(np.float32),
                spindle=abs(x)+.65*(1-z), ridge=(abs(x)*10)%1 < .63,
                pieces=(np.minimum(g.gaps[:,3],g.gaps[:,5]),
                        np.minimum(g.gaps[:,1],g.gaps[:,7])))


def draw(rgb, tone, level, index=None):
    mask = np.flatnonzero(level>.008)
    k = mask if index is None else index[mask]
    power = level[mask].astype(np.float32)
    for i in range(3):
        rgb[k,i] += power*tone[i]


def line(d,w):
    return np.clip((w-abs(d))*38+.5,0,1)


def render(f,rgb):
    st,c = f.state,f.colour
    h = st["h"]
    s = st["s"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if f.discontinuity:
        st.update(curls=[],kick=9.,crack=9.,count=0,first=0,chip=0.,split=False)
    if s.drop:
        # Chorus 1 opens the final cut even if the deck was cued straight to it.
        st["split"] = s.drops>=2 or bool(f.track and f.track.phrase and f.track.phrase.name=="Chorus 1")
        st.update(first=e.beats,kick=0.,crack=0.,curls=[[-1,0.],[1,0.]],lean=0.)
    st["t"] += dt
    t = st["t"]
    st["kick"] = 0. if e.kick else st["kick"]+dt
    st["crack"] = 0. if e.snap else st["crack"]+dt
    block = (e.beats-st["first"])//8
    thrust = min(1.,max(0.,(10-s.since)/2))
    power = max(s.drive,thrust)
    live = min(1.,4*f.energy)
    st["bass"] += (min(1.,e.rumble)-st["bass"])*(1-np.exp(-dt/.16))
    bass = st["bass"]
    x,y,z = st["x"],st["y"],st["z"]
    k = st["kick"]
    if h.note:
        st["count"] += 1
        st["chip"] = 1.
        # A fresh groove skips by one or two teeth according to the attack.
        st["tooth"] = ((st["count"]*3+int(h.pitch*5))%7-3)*.235
    if e.snap:
        st["side"] *= -1
        st["curls"] = st["curls"][-1:]+[[st["side"],0.]]
    st["chip"] *= np.exp(-dt/.5)
    # The disc pivots about a diameter. Bass tips the near lip, the kick
    # throws it past its balance point and the bearings pull it back.
    bside = s.drops>0 and (s.storm>.41 or power>.55)
    base = c["rim"] if bside else c["silver"]
    bevel = c["hot"] if bside else c["vinyl"]
    tilt = (.34,.65,.48,.78)[s.scene%4]
    st["lean"] += dt*(.24+.32*power+.23*e.thump)
    flip = np.pi*min(1.,s.since/1.65) if s.drops else 0.
    roll = tilt*np.sin(st["lean"])+flip*(1 if block%2==0 else -1)
    swing = np.sin(t*np.pi/4)*.32
    bounce = .58*np.exp(-k/.48)*np.cos(5.3*k)
    across = x
    if st["split"]:
        swing = .47*np.cos(st["lean"]*1.44)
        bounce *= np.sign(x)
    d = y*np.cos(roll) + z*np.sin(roll) - across*swing + bounce
    lip = .08+.27*bass+.08*thrust
    weight = st["light"]*(.48+.44*power+.26*thrust)
    # A black centre between a knife edge and a much heavier underside.
    # The inner wall of the cut catches a white bevel as the side flips.
    if thrust:
        catch = line(d+lip-.185,.097)*thrust
        draw(rgb,c["silver"],catch*st["light"]*.92)
    weight *= (z>-.72) | ((abs(x)>.76) & (y>0) & (thrust>.5))
    draw(rgb,base,line(d+lip,.094+.082*power+.08*thrust)*weight)
    draw(rgb,bevel,line(d-lip,.047+.045*bass+.035*thrust)*weight)
    if thrust and st["split"]:
        # Opposite corners retain the hot fragments of the B-side.
        # A pair opens while the other contracts, so the impact holds.
        for j,dist in enumerate(st["pieces"]):
            reach = .185 + (.13 if j else -.13)*np.cos(s.since*np.pi/2)
            shard = np.clip((reach-dist)*36,0,1)
            draw(rgb,c["hot"] if j else c["rim"],shard*thrust*.86)
    if k<1.05:
        u = st["posts"]
        hit = line(abs(y[u])-.14-.94*k,.23)*(1-k/1.05)
        draw(rgb,c["rim"] if bside else c["silver"],hit*(z[u]>0)*(.35+.74*power)*st["light"][u],u)
    # The label passes the needle. In the second phrase the teeth appear
    # in negative, the next eight bring the other half of the label round.
    u = st["top"]
    centre = .61*np.sin(st["lean"]*1.25)
    tooth = st["ridge"][u] ^ bool(block%2)
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*e.air
    draw(rgb,bevel,line(x[u]-centre,.31+.26*power)*tooth*(.4+.58*hat),u)

    # A torn spiral leaves the spindle and ricochets around the shoulder.
    u = st["face"]
    st["curls"] = [pair for pair in st["curls"] if pair[1]<1.7]
    for pair in st["curls"]:
        pair[1] += dt
        side,age = pair
        d = 2.42*age-st["path"]
        wave = np.cos(15*d+2*age)
        strip = np.clip((1.19-d)*2,0,1)*(d>-.10)*(x[u]*side>0)
        draw(rgb,c["curl"],strip*(wave>-.13)*(.54+.43*power),u)
        draw(rgb,c["cut"],line(d,.14)*(x[u]*side>0)*(.55+.45*power),u)
    if st["crack"]<.95:
        a = st["crack"]
        peel = line(st["spindle"]-.25-2.1*a,.29)*(y>.75)*(z>-.3)
        draw(rgb,c["curl"],peel*(1-a)*(.42+.58*power))
    rgb *= live*s.light*(.18+.82*min(1.,max(0.,s.togo/11)))*(1-.18*h.shine)

    # The silver chisel digs into the front rail. Shavings close up
    # behind the cutting head as the low end of the record gets heavier.
    u = st["bed"]
    skip = 1 if block%4<2 else -1
    gap = x[u]-skip*st["tooth"]-.085*np.sin(4*t)
    core = .11+.14*st["chip"]+.1*h.level
    edge = line(gap,core)
    curls = line(gap,.33+.55*bass)*(np.cos(22*gap-3*t)>.02)*(1-edge)
    draw(rgb,c["curl"],curls*(.43+.53*h.level)*live*s.hero_light,u)
    draw(rgb,c["cut"],edge*(.45+.71*h.level+.27*st["chip"])*live*s.hero_light,u)
