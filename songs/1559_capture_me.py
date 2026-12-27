"""Motion capture. Forty mint markers, with a pair of violet cameras above them.
A sung note catches one wrist in a new pose, bass twists the hips and the break
stamps a foot and trips the shutters. Occasionally a knee tracks backwards.
At the drop the markers fly loose like beads of water. Three weights bounce
independently, then the cameras try to pin them down. The second take runs
upside down, the little ones hitting the ceiling first."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Capture Me", "artist": "Rollz", "bpm": 175.0, "seconds": 308}
SWATCHES = {"marker": "#21ffbf", "lens": "#8410ff", "film": "#4111b8", "catch": "#d3fff3"}
KNOBS = {"stride": Knob(1,.35,1.5), "weight": Knob(1,.55,1.5)}
PADS = {"release": Pad("fire","marker"), "misread": Pad("hold","lens")}


def setup(cube):
    x,y,z = (cube.xyz / 1.3).astype(np.float32).T
    p,r,i = [np.flatnonzero(m) for m in (cube.posts,cube.rails,cube.corners)]
    # Distance along each straight truss, end to end excluding the camera boxes.
    cross = np.abs(x[r]) < np.abs(z[r])
    return dict(score=Score(), hero=Hero("voice",365,1150), p=p,r=r,i=i,
                u=y[p]*1.3, side=np.sign(x[p]), rear=(z[p]<0).astype(np.float32),
                v=np.where(cross,x[r],z[r])*1.3, top=y[r]>0, cross=cross,
                depth=np.where(cross,z[r]<0,False).astype(np.float32),
                left=np.sign(x[r]), cam=np.sign(x[i]), roof=y[i]>0, front=z[i]>0,
                lace=cube.diagonals[i], glass=(np.abs(z[i])>.89),
                time=0., strike=9., snap=9., take=99., hand=1, foot=1,
                height=.6, accent=0., low=0., start=0, upside=False)


def mark(rgb,idx,col,power):
    j = np.flatnonzero(power>.01)
    rgb[idx[j]] += col * power[j,None]


def dot(distance,radius):
    return np.clip((radius-np.abs(distance))*50+.5,0,1)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(time=0.,strike=9.,snap=9.,take=99.,accent=0.,low=0.,start=0,
                  upside=False,hero=Hero("voice",365,1150))
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    st["time"] += db
    st["take"] += db
    if s.drop or f.pad["release"].pressed:
        st.update(take=0.,start=e.beats)
        st["upside"] = s.drops%2 == 0 if s.drop else not st["upside"]
        if s.drop and f.track and f.track.phrase:
            st["upside"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))%2==0
    age = st["take"]
    n = e.beats-st["start"]
    scene, echo, turn = n//32%3,n//16%2,n//8%2
    st["strike"] = 0. if e.kick or s.drop else st["strike"]+db
    st["snap"] = 0. if e.snap else st["snap"]+db
    if e.kick:
        st["foot"] *= -1
    if h.note or (h.on and abs(h.pitch-st["height"])>.24 and st["accent"]<.42):
        st.update(hand=-st["hand"],height=h.pitch,accent=1.)
    st["accent"] *= np.exp(-db/.45)
    st["low"] += (min(1.,e.rumble)-st["low"])*(1-np.exp(-db/.16))
    surge = np.clip((11-age)/3,0,1)
    drive = max(s.drive,surge)
    free = max(surge,s.storm*drive if s.drops else 0.)
    t,low,kick,snap = st["time"],st["low"],st["strike"],st["snap"]
    light = min(1.,.22+3*f.energy)*(.29+.71*np.clip(s.togo/8,0,1))
    pulse = max(st["accent"],h.level)
    stride,size = f.knob["stride"],f.knob["weight"]
    bad = f.pad["misread"].held or (n%32 in (22,23) and not turn)
    # Foot, knee, hip and wrist. The far pair is a delayed copy of the pose.
    p,u,side,rear = st["p"],st["u"],st["side"],st["rear"]
    step = np.sin(t*np.pi*(.25+.25*echo)-rear*1.2)*side
    bend = np.maximum(0.,step)*stride
    foot = -.87+.26*bend*(.42+.58*drive)
    knee = -.48+.32*bend
    if bad:
        knee = np.where(side<0,.70-.24*bend,knee)
    hip = -.035+side*(low-.4)*.41+.10*step
    reaching = side==st["hand"]
    hand = np.where(reaching,.27+.63*st["height"],.58-.26*step)
    # Each marker comes unstuck at a different speed. Gravity reverses on take two.
    strength = (1-(.91-.24*surge-.17*drive*echo)*rear)*(.65+.23*drive+.12*surge)
    body = np.zeros_like(u)
    for j,at in enumerate((foot,knee,hip,hand)):
        radius = (.069,.048,.075,.088)[j]
        if free>.02:
            phase = (age/(2.8+.65*j)+.23*j)+.17*rear
            phase = phase+side*(.11+.12*turn) if scene!=1 else phase*1.45
            bounce = 1-2*(2*(phase%1)-1)**2
            if st["upside"] ^ bool(echo):
                bounce = -bounce
            at = at+(bounce*.90-at)*free*min(1.,age*1.65)
            radius += (.012,.032,.047,.036)[j]*free
        if j==2:
            radius += .066*low
        if j==3:
            radius += .104*pulse*reaching
            wrist = dot(u-at,radius*size)*reaching
        if j!=1 or not bad:
            body = np.maximum(body,dot(u-at,radius*size))
        else:
            mark(rgb,p,c["lens"],dot(u-at,.14)*strength)
    mark(rgb,p,c["marker"],body*strength)
    # Camera shutters open in alternating upper corners. Footfalls on the floor
    # leave a violet exposure running backwards down the two side beams.
    i,roof,front = st["i"],st["roof"],st["front"]
    cam,lace = st["cam"],st["lace"]
    shutter = np.exp(-snap/.55)
    stamp = np.exp(-kick/.60)
    selected = cam==(1 if (n//2+turn)%2 else -1)
    mono = np.where(front,1.,.07+.15*surge)
    aperture = roof*(lace | (selected & st["glass"]))*mono
    mark(rgb,i,c["lens"],aperture*(.4+.35*drive+.42*shutter))
    mark(rgb,i,c["film"],(~roof)*((cam==st["foot"]) & (lace | (kick<.47)))*mono*(.28+.75*low+.40*stamp))
    if surge:
        mark(rgb,i,c["marker"],(lace ^ roof)*mono*surge*.78)
    r,v,top,cross = st["r"],st["v"],st["top"],st["cross"]
    fog = (1-.92*st["depth"])*np.where(cross,1.,.19+.58*drive)
    shutter_d = np.abs(v) if echo else v*(1-2*turn)
    cone = dot(shutter_d-.91+1.92*snap,.24+.15*shutter)
    mark(rgb,r,c["lens"],cone*top*fog*max(0.,1-snap)*(.55+.6*drive))
    stride_d = np.where(cross,v*st["foot"],v)
    heel = dot(stride_d-.68+1.9*kick,.30+.11*low)
    mark(rgb,r,c["lens"],heel*(~top)*fog*(.35+.85*drive)*np.clip(1.3-kick,0,1))
    # Three head markers and three toe markers per rail. The outer ones
    # fly apart first, leaving the slow, heavy bead between them.
    pose = .32*np.sin(t*.75)*stride
    beads = np.zeros_like(v)
    for j in (-1,0,1):
        parked = j*(.34+.3*low)+pose*np.where(top,1.,-.85)
        flight = (age*(.48+.17*j)+j*.55+.22*top+.24*st["depth"])
        if st["upside"]:
            flight = -flight+.33*j
        if scene==2:
            flight += .32*st["left"]
        moving = .92*(1-2*np.abs(2*(flight%1)-1))
        position = parked+(moving-parked)*free*min(1.,age*(1.6+.55*j))
        rad = (.053+.034*(j==0)+.020*drive+free*(.057-.042*j))*size
        beads = np.maximum(beads,dot(v-position,rad))
    mark(rgb,r,c["marker"],beads*fog*(.54+.29*drive+.17*surge))
    rgb *= light*s.light*(1-.20*st["accent"])
    mark(rgb,p,c["catch"],wrist*(.32+.95*pulse)*(1-rear)*s.hero_light*light)
