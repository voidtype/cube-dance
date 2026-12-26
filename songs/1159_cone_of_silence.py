"""Two transparent spy domes descend on thin wires. Pistachio lips part
and close around a pink zigzag bouncing from wall to wall inside each bell.
Every syllable changes which wall answers. At the chorus the winch jams,
the kick jerks both bells up and the snare spills a secret across the roof.
The second winch runs backwards. When the big breakbeat takes over the
glass doubles in depth and the bass forces the two halves wide apart.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Safe In Sound", "artist": "Sub Focus", "bpm": 173.96, "seconds": 279}
SWATCHES = {"rim": "#c5ff74", "glass": "#00dda6", "hush": "#026e62",
            "talk": "#ff267c", "shout": "#ffb9de"}


def setup(cube):
    a = Place(cube)
    x,y,z = cube.xyz.T/1.3
    left = x<0
    depth = ~a.post & ~a.corner & (np.abs(z)<.77)
    horizontal = ~a.post & ~a.corner & ~depth
    # A post passes through a bell off centre, each of its four strands
    # meeting the curved glass at a different height.
    bells = []
    for sign in (-1,1):
        i = np.flatnonzero((x*sign>.48) & ((z>.74) | a.post) & (~a.corner | (z>.998)))
        u,v = sign*x[i]-.70, np.abs(z[i])-.74
        rings = np.hypot(u,v)
        azimuth = np.arctan2(v-.11,u-.16)
        wire = (u>.23) & (v>.20) & a.post[i]
        bells.append((i,y[i],rings,azimuth,wire,z[i]>0,a.post[i]))
    # The sound path branches in two when it hits a roof or floor corner.
    routes = []
    for sign in (-1,1):
        for high in (1,-1):
            i = np.flatnonzero((y*high>.74) & ~a.post & (~a.corner | (z>.998)))
            d = np.where(depth[i],.88-z[i]+1.80*(x[i]*sign<0),
                         .89-x[i]*sign+1.55*(z[i]<0))
            routes.append((i,d,a.corner[i],z[i]>.74))
    return dict(score=Score(),voice=Hero("voice",295,745),bells=bells,routes=routes,
                height=np.array([.68,.84]), rate=np.zeros(2), bass=0.,kick=9.,snap=9.,
                t=0.,speaker=0, words=[],leaks=[],winch=0,bridge=False,burst=99.,
                depth=depth, horizontal=horizontal, top=y>0, x=x, z=z, face=z>.75,
                grain=a.grain, turn=0, power=0., seen=0.)


def paint(rgb,tone,w,i=None):
    w = np.asarray(w,dtype=np.float32)
    if i is None:
        for k in range(3):
            rgb[:,k] += tone[k]*w
    else:
        for k in range(3):
            rgb[i,k] += tone[k]*w


def render(f,rgb):
    st,c = f.state,f.colour
    h = st["voice"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if f.discontinuity:
        st.update(t=0.,speaker=0,words=[],leaks=[],winch=0,bridge=False,burst=99.,
                  kick=9.,snap=9.,turn=0,power=0.,bass=0.,seen=0.)
        st["height"][:] = .68,.84
        st["rate"][:] = 0.
    st["t"] += dt
    t = st["t"]
    section = f.track.phrase if f.track else None
    bridge = bool(section and section.kind=="bridge")
    if s.drop:
        st["winch"] = s.drops
        if section:
            n,prev = 0,False
            for p in f.track.phrases:
                if p.time>section.time:
                    break
                n += int(p.kind=="chorus" and not prev)
                prev = p.kind=="chorus"
            st["winch"] = max(s.drops,n)
    winch = st["winch"]
    # The long drum breaks land in the bridges, well outside the vocal choruses.
    if (bridge and not st["bridge"] and e.drive>.43) or s.drop or e.drop:
        st["burst"] = 0.
    st["burst"] += dt
    st["bridge"] = bridge
    big = max(0.,min(1.,(13-min(s.since,st["burst"]))/4))
    live = min(1.,.12+f.energy*3.7)
    st["power"] += (max(s.drive,e.drive*.86)-st["power"])*(1-np.exp(-dt*1.45))
    st["bass"] += (min(1.,e.rumble)-st["bass"])*(1-np.exp(-dt*8))
    bass = st["bass"]
    go = max(st["power"],big)
    if section and section.kind=="intro":
        go *= .12
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    k,r = st["kick"],st["snap"]
    if e.kick:
        st["turn"] ^= 1
    if h.note:
        st["speaker"] ^= 1
        st["words"].append((t,st["speaker"],h.pitch))
    if e.snap or s.drop:
        high = (e.beats//8 + st["speaker"])%2
        st["leaks"].append((t,2*st["speaker"]+high))
        if s.drop or (go>.75 and bridge):
            st["leaks"].append((t,2*(1-st["speaker"])+1-high))
    part = (int(s.since) if winch else e.beats)//8
    dim = .22+.78*min(1.,max(0.,s.togo/8))
    st["seen"] = min(1.,st["seen"]+dt/27)
    # A spring on each winch. The second one sticks and recoils out of phase.
    for side in range(2):
        swing = np.sin(np.pi*t/8+side*2.2)
        up = .66-1.08*st["seen"]+.19*swing
        jump = max(0.,1-k/1.02)**2
        if (winch==2 or part%4==3 or (winch>=3 and e.beats%4<2)) and side==1:
            jump = .83-jump
        goal = up + go*(.055+1.13*jump-.25*bass+.12*(side==st["turn"]))
        rate = st["rate"][side]
        for _ in range(3):
            step = min(dt/3,.054)
            rate += ((goal-st["height"][side])*98-13*rate)*step
            st["height"][side] += rate*step
        st["rate"][side] = rate
    # The bass separates two green jaws in the lower rail. Bright points
    # at the ends show the distance the secrets can squeeze through.
    x,z,face = st["x"],st["z"],st["face"]
    jaw = np.abs(np.abs(x)-(.13+.48*bass))
    floor = st["horizontal"] & ~st["top"] & (face | (big>.2))
    paint(rgb,c["glass"],floor*(jaw<.125+.12*go)*(.36+.54*bass))
    paint(rgb,c["rim"],floor*(jaw<.055)*(.41+.40*bass))
    if k<1.2:
        kick = (1-k/1.2)*go
        pull = st["depth"] & (np.abs(z-.87+1.85*k)<.47)
        paint(rgb,c["glass"],pull*kick*.98)
    # The winch runs the two roof cables in opposite directions.
    cable = st["horizontal"] & st["top"] & face
    spindle = np.abs(x-.48*np.sin(t*np.pi/4))
    paint(rgb,c["rim"],cable*(spindle<.105+.17*go)*(.43+.46*e.air))
    if big:
        paint(rgb,c["talk"],st["depth"]*(np.abs(z)<.56)*big*.75)
    # Snare echoes take the short and long way across the cage.
    st["leaks"] = [v for v in st["leaks"][-5:] if t-v[0]<1.85]
    for when,j in st["leaks"]:
        age = t-when
        i,d,corner,near = st["routes"][j]
        tail = .24+age*2.33-d
        wave = np.clip(1-tail/(.48+.41*go),0,1)*(tail>0)
        weight = (.26+.74*go)*min(1.,1.85-age)*(.53+.47*near)
        paint(rgb,c["talk"],wave*weight,i)
        paint(rgb,c["shout"],(np.abs(tail)<.095)*weight*(~corner),i)
    rgb *= live*s.light*dim
    # Shape each dome as a short cylinder and a curved crown. The rim,
    # gasket and hairline reflection move together, the wire pays out above.
    if h.on and st["words"] and t-st["words"][-1][0]>.87:
        st["words"].append((t,st["speaker"],h.pitch))
    st["words"] = [v for v in st["words"][-3:] if t-v[0]<1.65]
    for side,(i,y,rad,angle,wire,near,post) in enumerate(st["bells"]):
        level = st["height"][side]
        rise = y-level
        radius = .41+.12*bass+.08*big
        glass = np.sqrt(rad*rad+np.maximum(0.,rise-.32)**2)-radius
        show = near | ((go>.67) & post & ((side==part%2) | (big>.2)))
        shade = (.31+.69*near).astype(np.float32)*float(live*dim*s.light)
        inside = (glass<.044) & (rise>0.) & show
        lip = (np.abs(rise)<.082+.07*go) & (rad<radius+.05) & show
        skin = (np.abs(glass)<.052+.03*big) & (rise>.13) & show
        thread = wire & (rise>.62) & near
        body = inside*shade*float(.36+.29*bass)
        reflection = skin*shade*float(.53+.32*go)
        edge = (lip|thread)*shade*float(.65+.43*e.thump)
        if big:
            # Air pressure lifts the lid clear, leaving two detached glowing lips.
            second = np.abs(rise-.41-.19*np.sin(np.pi*t+side))<.135
            edge += second*post*shade*big*.86
        # Fold a voice trajectory back on itself at the walls. Each strand
        # of a post samples a different point of the zigzag.
        speech = np.zeros_like(y)
        for when,speaker,pitch in st["words"]:
            age = t-when-(.32 if speaker!=side else 0.)
            if age<0:
                continue
            flight = age*(1.48+pitch)+.17*angle+pitch
            bounce = .08+.72*(1-np.abs(flight%2-1))
            sound = np.abs(rise-bounce)
            strength = max(0.,1-age/1.55)*(.61+.39*(speaker==side))*live*s.hero_light*dim
            wave = (sound<.16+.115*h.level) & show & (rad<.53)
            np.maximum(speech,wave*strength*(.83+.17*(sound<.054)),out=speech)
        # Pink cuts through the green glass even on the strongest drum hits.
        cover = 1-.84*speech
        glint = np.maximum(0.,speech-.77)*1.38
        for channel in range(3):
            dome = body*c["hush"][channel] + reflection*c["glass"][channel] + edge*c["rim"][channel]
            rgb[i,channel] = ((rgb[i,channel]+dome)*cover + speech*(1.55*c["talk"][channel])
                              + glint*c["shout"][channel])
