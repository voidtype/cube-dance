"""Keep It Exciting. One raspberry balloon floats down the front arch.
A singer's breath lifts it, an aqua palm bats it away from the yellow floor.
As the saves get lower, a whole bag of balloons spills out. The players
start punching from eight corners, forgetting the original on the floor.
Next time the bag tips in from underneath, and the room plays upside down.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Keep It Exciting", "artist": "Mr. Belt & Wezol, Qobra, Alex Hosking", "bpm": 126.0, "seconds": 139}
SWATCHES = {"berry":"#ff006b","gum":"#ff5093","shine":"#ffdaee",
            "palm":"#00ede1","floor":"#ffd51a","cuff":"#006e8f"}
KNOBS = {"gravity":Knob(1.,.46,1.66),"size":Knob(1.,.64,1.35)}
PADS = {"bop":Pad("fire","palm"), "spill":Pad("fire","gum")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Signed arclength from the middle of the top, around either shoulder
    # and on to the floor. The knot always points away from the ceiling.
    arch = np.where(abs(x)<abs(y),np.where(y>0,x,np.sign(x)*(4-abs(x))),np.sign(x)*(2-y))
    i = np.flatnonzero(z>.74)
    # Nine separate flights. Four in front, three down the sides, two at the back.
    lanes = []
    for a,b in ((1,3),(5,7),(3,7),(1,5),(7,6),(3,2),(5,4),(0,2),(4,6)):
        led,d = cube.route(a,b)
        ok = ~cube.corners[led] | cube.diagonals[led]
        lanes.append((led[ok], d[ok].astype(np.float32)))
    index = np.full(cube.n,9,int)
    along = np.zeros(cube.n,np.float32)
    for j,(led,d) in reversed(list(enumerate(lanes))):
        index[led],along[led] = j,d
    pos = np.array([.05,.4,.69,.21,.89,.55,.18,.33,.12])
    speed = np.array([.39,.52,.36,.61,.31,.46,.35,.57,.42])
    distance = np.linalg.norm(cube.xyz[:,None]-cube.corner_xyz[None],axis=2)/2.6
    near = distance.argmin(1)
    return dict(score=Score(),hero=Hero("voice",330,960), face=i,arch=arch[i],z=z,x=x,y=y,
                near=near, r=distance.min(1).astype(np.float32), trim=cube.diagonals,
                cuff=~cube.corners | cube.diagonals, front=np.where(z>.77,1.,.43).astype(np.float32),
                floor=np.flatnonzero((y<-.8)&(z>-.81)), ball=index, along=along, start=pos, tooth=np.sin(distance.min(1)*88)>-.26,
                outer=(abs(x)>.97)&(abs(z)>.97),
                pos=pos.copy(), speed=speed, hand=np.full(8,9.), kind=np.arange(8)%4,
                beat=0, time=0., centre=-.54, velocity=-.12, tap=9., clap=9., pulse=9.,
                blow=0., bass=0., age=99., act=0, hits=0, pack=0., side=-1)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(centre=-.54,velocity=-.12,tap=9.,clap=9.,pulse=9.,act=0,blow=0.,
                  pack=0.,age=99.,hits=0,bass=0.,beat=0,hero=Hero("voice",330,960))
        st["hand"].fill(9.)
        st["pos"][:] = st["start"]
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["time"] += dt
    st["age"] += dt
    st["hand"] += dt
    st["tap"] += dt
    st["clap"] = 0. if e.snap else st["clap"]+dt
    st["pulse"] = 0. if e.kick or s.drop else st["pulse"]+dt
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.15))
    if s.drop or f.pad["spill"].pressed:
        st.update(age=0.,act=st["act"]+1,beat=e.beats,pack=1.)
        st["hand"][:] = 0.
        st["pos"][:] = .18*st["start"] if st["act"]%2==0 else 1.-.18*st["start"]
        st["velocity"] = np.sign(st["centre"] or 1)*.15
    n = e.beats-st["beat"]
    second = st["act"]%2==0 and st["act"]>0
    now,age = st["time"],st["age"]
    burst = min(1.,max(0.,(10-age)/2))
    go = max(burst,s.drive)
    goal = max(burst, float(st["act"]>0)*min(1.,max(0.,(s.storm-.5)*2.5))*go)
    st["pack"] += (goal-st["pack"])*(1-np.exp(-dt/2))
    pack = st["pack"]
    low, k, a = st["bass"],st["pulse"],st["clap"]
    build = max(e.lift,min(1.,max(0.,1-s.togo/24)))
    # The air resists the fall. A successful save has enough speed to
    # clear the shoulder and continue down the other side.
    p,vel = st["centre"],st["velocity"]
    sign = 1 if p>=0 else -1
    if h.note:
        st["blow"] = 1.
        if pack<.4 and vel*sign>0:
            vel -= sign*.19
        if pack>.4:
            # An individual ball changes direction on every syllable.
            j = (st["hits"]+round(3*h.pitch))%4
            st["speed"][j] *= -1
            st["hand"][(1,5,3,7)[j]] = 0.
            st["hits"] += 1
    st["blow"] *= np.exp(-dt/.38)
    reach = 1.86+.87*build+.17*(n//8%2)
    manual = f.pad["bop"].pressed
    if manual or (pack<.42 and sign*vel>0 and abs(p)>reach and
                  (e.kick or h.note or abs(p)>2.82)):
        st.update(tap=0.,side=sign,hits=st["hits"]+1)
        vel = -sign*(1.83+.36*low+.55*build)*np.sqrt(f.knob["gravity"])
        hand = 5 if sign>0 else 1
        st["hand"][hand] = 0.
        st["kind"][hand] = st["hits"]%4
    pull = sign*min(1.,abs(p)*1.6)*(.27+.21*build+.13*pack)*f.knob["gravity"]
    vel = (vel+pull*dt)*np.exp(-dt*(.14+.18*max(0.,sign*vel)))
    p += vel*dt
    if abs(p)>3.39:
        p = np.sign(p)*3.39
        vel *= -.24
    st.update(centre=p,velocity=vel)
    # Kicks punch from below, claps bat back down. Each new pair of bars
    # swaps a palm for a heel, an elbow, a head or the teeth of a dustpan.
    if e.kick:
        lead = 1 if (n//2+n//8)%2 else 5
        st["hand"][lead] = 0.
        st["kind"][lead] = (n//8)%4
        if go>.5 and (pack>.4 or n//8%2):
            st["hand"][lead^4] = .11
        if pack>.3:
            st["hand"][[0,4]] = 0.
    if e.snap:
        lead = 3 if (n+n//8)%2 else 7
        st["hand"][lead] = 0.
        st["kind"][lead] = (n//8+1)%4
        if go>.5 and (pack>.4 or n//8%2):
            st["hand"][lead^4] = .12
        if pack>.3:
            st["hand"][[2,6]] = 0.
    # Warning tape gets closer to the balloon on the bass. The kick
    # knocks the two halves outward, the clap squashes the upper corners.
    i = st["floor"]
    x = st["x"][i]
    phase = x*2.45+now*.19+low*.55
    bars = abs(phase-np.rint(phase))<.085+.078*low
    warning = (.28+.34*go+.33*build)*bars*st["cuff"][i]
    split = (abs(abs(x)-1.75*k)<.25)*max(0.,1-k)
    rgb[i] += (warning+split)[:,None]*c["floor"]
    near,dist = st["near"],st["r"]
    age_hand = st["hand"].astype(np.float32)
    kind = st["kind"][near]
    rad = np.minimum(1.,age_hand*1.8)
    hit = dist-(.09+.30*4*rad*(1-rad))[near]
    shape = np.where(kind==0,abs(hit)<.097,
             np.where(kind==1,(hit<.09)&(hit>-.132),
             np.where(kind==2,abs(abs(hit)-.105)<.038,(abs(hit)<.16)&st["tooth"])))
    strength = np.clip((.79-age_hand)*1.9,0,1)[near]*st["front"]*(.53+.36*go)
    palm = shape*strength*st["cuff"]
    sleeve = (hit<-.14)*st["outer"]*strength*.6
    chop = (st["y"]>.81)*(abs(dist-.65*a)<.084)*max(0.,1-a)*st["front"]*st["cuff"]
    hands = (palm+chop).astype(np.float32)
    for channel in range(3):
        rgb[:,channel] += hands*c["palm"][channel]+sleeve*c["cuff"][channel]
    # Spilled balloons slow at the top of a flight and take turns
    # hitting the frame. Some are only outlines in the quieter bars.
    if pack>.045:
        pace = 1.+.24*(n//16%2)+.19*low
        st["pos"] += st["speed"]*dt*pace*f.knob["gravity"]
        q = st["pos"]%2.
        mid = 1.-(1.-abs(1.-q))**2
        if second ^ bool(n//8%2):
            mid = 1.-mid
        if age<1.4:
            mid = (1.-age/1.4)*(.06 if second else .94)+age/1.4*mid
        size = (.081+.026*burst+.025*low+.014*(np.arange(9)%3))*f.knob["size"]
        j = st["ball"]
        delta = st["along"]-np.append(mid,3.).astype(np.float32)[j]
        size = np.append(size,.01).astype(np.float32)[j]
        shell = abs(delta)<size
        if n//16%2 and not burst:
            shell &= (j<4) | (abs(delta)>.53*size)
        spot = abs(delta+.56*size)<.015
        power = np.where(j<4,1.,.51).astype(np.float32)*pack*(.78+.17*burst)
        tone = np.array([c["gum"] if m%3 else c["berry"] for m in range(10)])
        body = shell*power
        gloss = spot*power
        for channel in range(3):
            rgb[:,channel] += body*tone[j,channel]+gloss*c["shine"][channel]
    rgb *= s.light*(.24+.76*max(0.,min(1.,s.togo/8)))
    # The original has a knot, a short curling thread and one curved glint.
    i = st["face"]
    d = (st["arch"]-p)*(1 if p>=0 else -1)
    r = (.375+.14*h.level+.092*st["blow"]-.08*pack)*f.knob["size"]
    ball = abs(d)<r
    highlight = abs(d+.57*r)<.064
    knot = (d>r+.04)&(d<r+.15)
    string = (d>r+.16)&(d<r+.44)&(st["z"][i]>.93)
    strength = (.91+.22*st["blow"]-.38*pack)*s.hero_light
    image = rgb[i]
    image[abs(d)<r+.09] *= .045
    rgb[i] = image+strength*((ball|knot)[:,None]*c["berry"]+highlight[:,None]*c["shine"]+
                        .45*string[:,None]*c["gum"])
    rgb *= min(1.,.14+3.3*f.energy)
