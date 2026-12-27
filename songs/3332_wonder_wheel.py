"""The Wonder Wheel at Coney Island. A kick advances the gilded rim one notch.
Plum cars swing from their hangers on the clap. A passenger leans out of an
apricot window on each new note. On the drop the cars run off the wheel into
the cube, leaving four bare sockets, then barrel back at the crowd. Later the
two rims turn against each other and swap passengers in midair."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Topic - The Brooklyn Gypsy", "artist": "Danny Tenaglia", "bpm": 123.0, "seconds": 461}
SWATCHES = {"plum":"#9c0dff","wine":"#87004d","brass":"#ff7804","apricot":"#ffb44c","ivory":"#fff3d5"}


def wheel(cube,corners):
    parts,arc = [],[]
    for j,a in enumerate(corners):
        i,u = cube.route(a,corners[(j+1)%4])
        rail = ~cube.corners[i]
        parts.extend((i[rail],cube.corner[a]))
        arc.extend((j+u[rail],np.full(len(cube.corner[a]),j,np.float32)))
    i,u = np.concatenate(parts),np.concatenate(arc)
    return i,u,cube.diagonals[i],cube.corners[i]


def setup(cube):
    front = (1,3,7,5)
    rail,depth,lane = [],[],[]
    for j,v in enumerate(front):
        i,u = cube.route(v,v^1)
        keep = ~cube.corners[i]
        rail.append(i[keep])
        depth.append(u[keep])
        lane.append(np.full(keep.sum(),j))
    return dict(score=Score(),hero=Hero("lead",315,930),
                rim=[wheel(cube,front),wheel(cube,tuple(i^1 for i in front))],
                slides=(np.concatenate(rail),np.concatenate(depth),np.concatenate(lane)),
                beat=0,angle=.45,notch=0.,rock=9.,bang=9.,note=9.,rider=0,flip=1,
                low=0.,pitch=.5,clock=0.,verse=0,echo=0,old=9.)


def paint(rgb,i,tone,a):
    k = np.flatnonzero(a>.009)
    if k.size:
        rgb[i[k]] += a[k,None]*tone


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(beat=0,verse=0,notch=0.,angle=.45,rock=9.,bang=9.,note=9.,low=0.,
                  hero=Hero("lead",315,930),old=9.,clock=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    st["clock"] += db
    st["rock"] += db
    st["bang"] += db
    st["note"] += db
    st["old"] += db
    if s.drop:
        st.update(beat=e.beats,angle=0.,notch=0.,verse=s.drops,bang=0.)
        if f.track and f.track.phrase:
            st["verse"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.18)
    n = e.beats-st["beat"]
    v = st["verse"]
    act = (s.scene+v)%4
    block = n//8%4
    fan = float(np.clip((10-s.since)/2,0,1))
    go = max(s.drive,fan)
    racing = v>0 and s.storm>.60
    way = -1 if (n//32+v)%2 else 1
    if e.kick:
        st["bang"] = 0.
        st["notch"] += way*(.095,.125,.18,.125)[block]*go
    if e.snap:
        st.update(rock=0.,flip=-st["flip"])
    if h.note or (h.on and st["note"]>.26 and abs(h.pitch-st["pitch"])>.19):
        st["old"],st["echo"] = st["note"],st["rider"]
        move = 1 if h.pitch>.48 else -1
        st.update(note=0.,rider=(st["rider"]+move*way)%4,pitch=h.pitch)
    st["low"] += (min(1.,e.rumble)-st["low"])*(1-np.exp(-db/.09))
    bass = st["low"]
    k,b = st["bang"],st["rock"]
    kick = np.exp(-k/.32)
    swing = np.cos(b*6.2)*np.exp(-b/.64)*st["flip"]
    # A ratchet leaves enough momentum for the cars to keep turning
    # between kicks. A loose clutch spins freely after the release.
    advance = st["notch"]*(1-np.exp(-db/.125))
    st["notch"] -= advance
    st["angle"] += advance+way*db*(.029+(.074+.085*bass)*go+.098*racing)
    phase = st["angle"]
    if s.togo<4:
        phase += (round(phase)-phase)*(1-max(0.,s.togo/4))
    if fan:
        phase *= min(1.,max(0.,(s.since-1.3)/1.45))
    voice = max(h.level,np.exp(-st["note"]/.41))
    # Four rails pointing at the crowd. Late choruses release the cars
    # in diagonal pairs, then exchange them with the wheel at the back.
    i,u,lane = st["slides"]
    pair = (lane+block)%2
    if fan or racing:
        run = s.since%(2 if v in (3,5) else 4)
        period = 2 if v in (3,5) else 4
        lag = .24*pair if v in (2,4,5) else 0.
        p = (run/period-lag)%1
        away = .095+.81*np.sin(np.pi*p)**2
        if v>=4:
            away = np.where(lane>=2,1-away,away)
        gap = np.abs(u-away)
        gate = np.where((lane%2)==(n//2%2),1.,.5) if not fan else 1.
        paint(rgb,i,c["plum"],(gap<.115+.057*bass+.057*fan)*gate)
        paint(rgb,i,c["apricot"],(gap<.055+.025*fan)*gate)
    else:
        # The drive chain and the brass counterweights under the wheel.
        chain = np.abs((u*6-phase*2)%1-.5)
        paint(rgb,i,c["wine"],(chain<.067)*(lane%3==0)*(.25+.62*go))
        mass = np.abs(u-.69+.43*bass)
        paint(rgb,i,c["brass"],(mass<.061+.05*kick)*(lane%3==0)*go*.75)
    # On the snare the bearings kick back down the rails.
    edge = np.abs(u-.10-1.48*b)
    paint(rgb,i,c["apricot"],(edge<.12)*max(0.,1-b)*go*((lane%2==block%2)|bool(fan)))
    rgb *= s.light
    for rear,(i,u,diag,corner) in enumerate(st["rim"]):
        if rear and not (fan or (racing and v>=2)):
            continue
        centre = (-phase if v>=2 or act==3 else phase)+.5 if rear else phase
        # Adjacent cabins tip in opposite directions. The pivot stays
        # bolted to the rim while the much heavier seat overshoots.
        q = u-centre
        car = np.rint(q)
        pivot = q-car
        which = car.astype(int)%4
        dirn = 1-2*(which%2)
        lean = dirn*(.15*swing+.053*np.sin(phase*6.28))*(.4+.6*go)
        if act==2:
            lean += dirn*.073*bass
        d = pivot-lean
        far = np.abs(d)
        who = which==st["rider"]
        radius = .090+.051*bass+.032*kick+.036*fan
        level = .52+.24*go+.22*fan
        if rear:
            level *= go*(.41+.30*fan)
            level = level*(which%2==block%2)
        # Brass rims with dark stretches between the lamps.
        bulb = np.abs((pivot*(6 if block<2 else 8))%1-.5)<.082
        rim = bulb & (far>radius+.041) & (~diag)
        if rear:
            rim &= (u<1.9)
        paint(rgb,i,c["brass"],rim*level*(.61+.36*kick))
        # During the opening plunge only the sockets and their hangers
        # are left. Empty brackets still mark where the cars will return.
        empty = max(0.,1-abs(s.since-1.35)/1.5)
        hull = (far<radius)&(~diag)
        glass = (np.abs(d-.027*dirn)<.044+.03*kick)
        power = level*(1-.85*empty)*(1-.44*voice*who)
        paint(rgb,i,c["plum"],hull*power)
        paint(rgb,i,c["apricot"],glass*power)
        paint(rgb,i,c["brass"],(np.abs(pivot)<.034)*level)
        paint(rgb,i,c["apricot"],corner*diag*level*(.68*abs(swing)*(which%2==n%2)+.84*fan))
        # Kick opens large wedges behind the rim and the clap rocks
        # each pair clear of its opposite passenger.
        claw = np.abs(np.abs(pivot)-.28-.13*min(1.,k*2))
        paint(rgb,i,c["wine"],(claw<.083)*kick*level*(which%2==n%2))
        rgb[i] *= (s.light*(.22+.78*min(1.,max(0.,s.togo/8))))
        if not rear:
            # A single ivory passenger, with a gold afterimage left in
            # the previous window as the next one leans out.
            dot = np.abs(d-.045*dirn*(2*st["pitch"]-1))
            paint(rgb,i,c["apricot"],(which==st["echo"])*(far<.12)*np.exp(-st["old"]/.6)*s.hero_light)
            paint(rgb,i,c["ivory"],who*(dot<.078+.072*voice)*(.32+.83*voice)*s.hero_light)
            if fan:
                paint(rgb,i,c["plum"],(np.abs(pivot)>.26)*(np.abs(pivot)<.396)*fan)
    rgb *= min(1.,.2+3*f.energy)*s.hero_light
