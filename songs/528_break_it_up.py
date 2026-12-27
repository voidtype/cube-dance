"""Two mobs tussle across the front of the club. Every growl shoves the
line of contact sideways and sparks fly off it. On the drop the bouncer
comes in from the crowd, parting them with a white wedge. The second
time he pins them to floor and ceiling. One troublemaker slips through
along a side rail and starts the whole thing again."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Break It Up (Original Mix)", "artist": "Skope, Disprove",
        "bpm": 174.0, "seconds": 309}
SWATCHES = {"brick": "#ff2913", "pool": "#00dfba", "shoes": "#ff8e42", "shirt": "#eeffff"}
KNOBS = {"elbows": Knob(1., .55, 1.4), "shove": Knob(1., .3, 1.45)}
PADS = {"bouncer": Pad("fire", "shirt"), "infiltrate": Pad("fire", "pool")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Two ways of dividing the room. Each wall has a staggered crowd
    # on the bars, with a half-step between the inside and outside rows.
    rooms = []
    for u,v in ((x,y),(y,-x)):
        cross = (abs(u)<abs(v)) & (abs(z)>.79)
        rail, wall = np.flatnonzero(cross), np.flatnonzero(~cross)
        track = np.where(abs(z)<.79, z, v)
        row = np.where(abs(z)<.79, np.sign(v)*2, np.sign(z))
        stagger = (.11*np.sign(cube.normals[:,0]+cube.normals[:,1]+cube.normals[:,2])).astype(np.float32)
        rooms.append((rail,u[rail],np.sign(v[rail]),z[rail],stagger[rail],
                      wall,track[wall],np.sign(u[wall]),row[wall],z[wall],stagger[wall]))
    return dict(rooms=rooms, score=Score(), hero=Hero("bass",48,245),
                stab=Hero("lead",300,850), pitch=.3, thud=9., slap=9., voice=9.,
                side=1, clash=9., target=0., push=0., travel=0., clock=0.,
                muscle=0., gate=99., run=99., start=0, round=0, last=0.)


def paint(rgb,i,tone,a):
    k = np.flatnonzero(a>.01)
    rgb[i[k]] += a[k,None].astype(np.float32)*tone


def dots(d,r):
    return np.clip((r-abs(d-np.rint(d)))*22+.5,0,1)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("bass",48,245),stab=Hero("lead",300,850),
                  thud=9.,slap=9.,voice=9.,clash=9.,target=0.,push=0.,travel=0.,
                  clock=0.,muscle=0.,gate=99.,run=99.,start=0,round=0,last=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    stab = st["stab"].hear(f.audio,e,f.dt,s.span)
    for k in ("thud","slap","voice","clash","gate","run","clock"):
        st[k] += dt
    if s.drop or f.pad["bouncer"].pressed:
        st.update(gate=0.,start=e.beats,thud=0.,run=99.,push=0.,target=0.)
        st["round"] += 1
        if s.drop and f.track and f.track.phrase:
            seq = f.track.phrases
            st["round"] = max(s.drops,sum(p.kind=="chorus" and (not k or
                seq[k-1].kind!="chorus") for k,p in enumerate(seq)
                if p.time<=(f.track.elapsed or 0)+s.span*.2))
    n = e.beats-st["start"]
    act,mirror,answer = n//32%3,n//8%2,n//16%2
    age = st["gate"]
    big = min(1.,max(0.,(11-age)/3))
    go = max(s.drive,big)
    if e.kick:
        st["thud"] = 0.
    if e.snap:
        st["slap"] = 0.
        st["side"] *= -1
    if h.note or (abs(h.pitch-st["pitch"])>.14 and h.on and st["clash"]>.28):
        st.update(pitch=h.pitch,clash=0.)
        st["target"] = (1 if st["target"]<=0 else -1)*(.14+.44*h.pitch)
    if stab.note or (stab.on and abs(stab.pitch-st["last"])>.16 and st["voice"]>.25):
        st.update(voice=0.,last=stab.pitch)
    if f.pad["infiltrate"].pressed or (e.snap and age>5 and st["run"]>6 and go>.55):
        st["run"] = 0.
    muscle = max(h.level,e.rumble*.86)
    st["muscle"] += (muscle-st["muscle"])*(1-np.exp(-dt/.18))
    low = st["muscle"]
    st["push"] += (st["target"]-st["push"])*(1-np.exp(-dt/.14))
    st["travel"] += dt*(.15+go*(.69+1.2*low))
    kick = np.exp(-st["thud"]/.46)
    snap = np.exp(-st["slap"]/.43)
    punch = np.exp(-st["clash"]/.41)
    flash = max(.36*stab.level,np.exp(-st["voice"]/.38))
    # When the crowd surges back, the bouncer opens his elbows again.
    upright = (st["round"]==2) ^ bool(act==2 and not big)
    i,u,v,z,lane,j,d,team,row,deep,offset = st["rooms"][int(upright)]
    if mirror:
        team,u = -team,-u
    front = z>0
    weight = np.where(front,1.,.047+.052*go).astype(np.float32)
    bias = st["push"]*f.knob["shove"]*(.37+.63*go)
    if answer:
        bias *= v
    centre = bias*(1-big)+.11*np.sin(st["clock"]*1.5+v)
    dist = u-centre
    radius = f.knob["elbows"]*(.078+.048*go+.031*low)
    # Different mobs take the high and low rails. A snare pulls one mob
    # back as the other's front rank drives into the gap on the kick.
    force = np.where(v>0,snap,kick)
    stagger = st["round"]>=3
    opening = np.maximum(0.,age-.54*(v<0)) if stagger else age
    part = np.where(opening<1.,.18+.56*np.minimum(1.,opening*1.45),
                    .47+.20*low+.11*kick)
    if stagger:
        centre += .27*v*big*np.sin(age*1.54)
        dist = u-centre
    wedge = big*np.maximum(0.,part-.46*(1-z)-.13*(1-v)*.5)
    gap = abs(dist)-wedge
    march = (3.7 if act!=1 else 2.65)*abs(dist)+st["travel"]+lane+.33*v-.8*force
    pack = dots(march,radius+.038*force)*(gap>-.08)
    rush = np.clip((.235+.12*punch-gap)*18,0,1)*(gap>-.03)
    mob = np.maximum(pack*(.64+.3*go),rush*(.45+.51*force))*weight
    paint(rgb,i,c["pool"],mob*(dist<0))
    paint(rgb,i,c["brick"],mob*(dist>=0))
    # Bright hits move with the point of contact, alternating top/bottom.
    lead = abs(gap-.12*min(1.,st["voice"]*3))<.096+.065*flash
    paint(rgb,i,c["shirt"],lead*flash*weight*(v==st["side"]))
    paint(rgb,i,c["shoes"],rush*weight*punch*(v!=st["side"]))
    if big:
        # A solid nose and two white shoulders. Leave the centre black
        # once he's through, so the two walls can be read separately.
        nose = abs(dist)<np.maximum(0.,.26-opening*.35)
        bar = ((abs(gap)<.12+.047*force)&(wedge>.02)) | (nose&front)
        paint(rgb,i,c["shirt"],bar*weight*big*.86)
        paint(rgb,i,c["shoes"],(abs(gap+.21)<.055)*big*front)

    # Under pressure the two walls fill with compressed rows. On the
    # front posts a single heel stamp runs up and a backhand comes down.
    near = deep>.8
    pile = (3.25+.9*big)*d+offset+row*.23+team*(.35*st["travel"]+.42*punch)
    full = dots(pile, radius+.034*big)
    mask = np.where(near,1.,np.where(deep<-.8,.048+.052*go,.14+.29*go)).astype(np.float32)
    mask *= (near | (row==2) | ((row==-2)&(team==st["side"])) | (deep<-.8))
    if go<.45:
        mask *= np.where((team==st["side"])|near,1.,.2)
    stack = full*mask*(.48+.37*go+.23*big)
    paint(rgb,j,c["pool"],stack*(team<0))
    paint(rgb,j,c["brick"],stack*(team>0))
    heel = abs(d+1-2.55*st["thud"])<.19+.15*low
    slap = abs(d-1+2.9*st["slap"])<.27
    paint(rgb,j,c["shoes"],heel*go*mask*.94)
    paint(rgb,j,c["shirt"],slap*go*mask*(team==st["side"])*.76)
    if big:
        crush = (abs(d)<.47+.22*low)&near
        paint(rgb,j,c["brick"],crush*(team>0)*big*.69)
        paint(rgb,j,c["pool"],crush*(team<0)*big*.69)
    rgb *= (1-.17*flash)*s.light*(.19+.81*min(1.,s.togo/9))
    # A turquoise jacket slips down the wrong post after crossing the bar.
    r = st["run"]
    if r<3:
        rail = (v>0)&front
        runner = (abs(u+1-1.5*r)<.16)&rail
        wall = (abs(d-3+1.5*r)<.18)&near&(team>0)
        rgb[i[runner]] = c["pool"]
        rgb[j[wall]] = c["pool"]
    rgb *= (.18+.82*min(1.,3*f.energy))*(.63+.37*go+.16*big)*s.hero_light
