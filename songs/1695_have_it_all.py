"""A dim sum trolley. One bamboo steamer lands on the next until the stack
is too tall, wobbling on the bass. Each syllable lifts a lid at the front
and sends up a curl of steam. In the break only the last basket stays open.
A kick sends a shock up the stack, a snare tosses the lids. At the drop
the lids go through the roof and eight more stacks telescope out of the
corners, prawn pink, jade and custard. The second time the stacks come
out sideways too and the lids tumble back onto the opposite baskets."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Have It All", "artist": "Culture Shock/Raphaella", "bpm": 174.0, "seconds": 303}
SWATCHES = {"bamboo": "#f77723", "custard": "#ffd16a", "prawn": "#ff2078",
            "jade": "#00e5a6", "steam": "#ffe2f3"}
KNOBS = {"wobble": Knob(1.,0.,1.8), "lid height": Knob(1.,.5,1.6)}
PADS = {"pop lids": Pad("fire","steam"), "more please": Pad("hold","prawn")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    columns = np.flatnonzero(cube.posts)
    roof = np.flatnonzero((y>0) & ~cube.posts)
    cart = np.flatnonzero((y<0) & ~cube.posts)
    axis = abs(cube.xyz).argmin(1)
    across = np.where(axis==0,x,z)
    # Distances along the three possible directions in which a corner can open.
    reach = g.arm.astype(np.float32)
    # Outer hoops only on the return stroke, exposing the dark interior.
    reach_mask = (z>.76) | ((z<-.76) & (axis==2)) | ((abs(z)<=.76) & (x*y>0))
    shells = np.flatnonzero(reach_mask)
    face = np.where(z[shells]>.76,1.,.55).astype(np.float32)
    return dict(shells=shells,face=face,score=Score(),hero=Hero("voice",300,930),columns=columns,roof=roof,
                cart=cart,near=g.near,dist=reach,axis=axis,across=across,
                front=z>.76,sign=np.sign(x),up=g.up,grain=g.grain,lane=g.lane.astype(np.float32),
                time=0.,lift=9.,kick=9.,flip=1.,since=9.,open=9.,portion=0,
                height=1.,goal=1,drop=0,serve=0.,last=.4,origin=0,tilt=0.,lid=1.,
                steam=[],lean=0.,flavour=0)


def add(rgb,i,tone,a):
    j = np.flatnonzero(a>.01)
    if j.size:
        rgb[i[j]] += tone*a[j,None]


def render(f,rgb):
    st,c,k = f.state,f.colour,f.knob
    if f.discontinuity:
        st.update(lift=9.,kick=9.,since=9.,open=9.,portion=0,height=1.,goal=1,
                  drop=0,origin=0,steam=[],tilt=0.,lean=0.,serve=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    for key in ("time","kick","lift","since","open"):
        st[key] += b
    if s.drop:
        st.update(origin=e.beats,drop=s.drops,open=0.,goal=5,height=5.)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            st["drop"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                    for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed))
    if f.pad["pop lids"].pressed:
        st["open"] = 0.
    n = e.beats-st["origin"]
    pair = (n//8)%2
    swap = (n//16)%2
    act = (n//32)%3
    extra = f.pad["more please"].held
    second = st["drop"]>1
    rush = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,rush)
    feast = max(rush,float(extra),min(s.storm,go) if st["drop"] else 0.)
    bass = min(1.,e.rumble*1.18)
    if e.snap or s.drop:
        st["lift"],st["flip"] = 0.,-st["flip"]
    if e.kick or s.drop:
        st["kick"] = 0.
    if e.beat and n%4==0:
        st["goal"] = st["goal"]%5+1
    if h.note or (h.on and st["since"]>.4 and abs(h.pitch-st["last"])>.19):
        st.update(since=0.,portion=st["portion"]+1,last=h.pitch)
        st["flavour"] = (st["flavour"]+1+int(h.pitch>.58))%3
        st["lid"] = max(1.,round((.32+.68*h.pitch)*st["height"]))
        st["steam"] = st["steam"][-2:]+[[0.,st["lid"],1 if st["portion"]%2 else -1]]
    tall = max(st["goal"],1+4*e.lift,3*go,5*feast)
    if s.calm>6 and e.lift<.14 and not extra:
        tall = 1.45+.75*h.held
    st["height"] += (tall-st["height"])*(1-np.exp(-b/(.51 if tall>st["height"] else 1.9)))
    time,height = st["time"],st["height"]
    # A loaded trolley rocks from one wheel to the other. As the towers
    # approach the ceiling the bass moves their top further than their base.
    st["lean"] += b*(.54+.83*bass+.25*go)
    tilt = np.sin(st["lean"])*(.05+.59*bass)*height/5*k["wobble"]
    st["tilt"] += (tilt-st["tilt"])*(1-np.exp(-b/.19))
    kick,lift = st["kick"],st["lift"]
    steam = max(h.level,np.exp(-st["since"]/.51))
    st["serve"] += (steam-st["serve"])*(1-np.exp(-b/.13))
    flavours = (c["prawn"],c["jade"],c["custard"])
    filling = flavours[st["flavour"]]
    # Two wheels spread from the axle under the kick. The bamboo tray
    # rolls towards the crowd, the handles kicking out at the sides.
    i = st["cart"]
    x = st["across"][i]
    front = st["front"][i]
    width = .3+.19*bass
    gap = abs(x+.22*np.sin(st["lean"]*.5))
    tray = (gap<width)*front
    add(rgb,i,c["prawn"],tray*(.57+.37*bass))
    add(rgb,i,c["custard"],(abs(gap-width)<.074)*front*.94)
    travel = abs(x) if not pair else 1-abs(x)
    wheel = np.clip((.19-abs(travel-min(1.24,1.42*kick)))*9,0,1)
    add(rgb,i,c["bamboo"],wheel*(.31+.6*go)*(kick<.87))
    # A section through the piled steamers. Amber hoops have a dark
    # space inside. The voice prises one open far enough to see the food.
    i = st["columns"]
    y,sign,front = st["up"][i],st["sign"][i],st["front"][i]
    u = 5.65*y-sign*st["tilt"]*y*y
    if act==1 and feast>.46:
        u = np.where(sign>0,5.65-u,u)
    elif act==2 and go>.5:
        u = abs(u-2.82)*1.48
    shock = abs(y-1.53*kick)
    u += .29*np.clip(1-shock*4,0,1)
    row = np.floor(u)
    pos = u-row
    full = np.clip((height-u)*4,0,1)
    depth = np.where(front,1.,.48*(go>.52)*swap*(sign>0))
    ring = (pos<.17+.067*bass)*full
    add(rgb,i,c["bamboo"],ring*depth*.87)
    add(rgb,i,c["custard"],(pos<.079)*full*depth*.62)
    # A bouncing lid on each snare, then a second hop of half the height.
    leap = max(0., 1-((lift-.4)/.4)**2)+.38*max(0.,1-((lift-.99)/.2)**2)
    lid = .42+.45*leap*k["lid height"]*np.where(sign==st["flip"],1.,.41)
    show = abs(row+1-st["lid"])<.2
    lid = np.minimum(.93,lid+.44*show*st["serve"])
    add(rgb,i,c["prawn"],(abs(pos-lid)<.073)*full*depth*(.75+.25*go))
    taste = (pos>.29)&(pos<lid-.1)&show
    add(rgb,i,filling,taste*full*depth*(.34+.66*show))
    add(rgb,i,c["jade"],np.clip((.16-shock)*10,0,1)*depth*(.37+.54*go))
    # At the roof a domed lid tips on one rim. A shove sends it skating
    # across to the next basket, with steam jetting from the open side.
    j = st["roof"]
    v = st["across"][j]
    slide = .38*np.sin(st["lean"]*.72)+.36*leap*st["flip"]
    edge = abs(v-slide)
    arc = ((edge<.47)&(edge>.18))*st["front"][j]
    add(rgb,j,c["prawn"],arc*(.45+.47*st["serve"]))
    add(rgb,j,c["custard"],(abs(edge-.52)<.066)*st["front"][j]*.91)
    add(rgb,j,c["steam"],(abs(abs(v)-1.65*lift)<.19)*(st["grain"][j]>.38)*(.28+.53*go))
    # The corners turn into eight independent stacks. A ring is a shell
    # about a joint. The second helping trades posts for side rails.
    if feast>.06 or st["open"]<3:
        age = st["open"]
        opening = max(0.,1-age/3)
        index = st["shells"]
        distance,near = st["dist"][index],st["near"][index]
        hand = st["face"]
        if second:
            hand = hand*np.where(st["axis"][index]==1,.46,1.)
        phase = .5+.5*np.sin(1.48*time+(near%3)*2.09*(1-rush))
        length = .22+.16*bass+.18*phase+.13*rush
        d = distance/length
        tower = (d<1.)*(abs(d-.52)>.19)*hand*feast
        tint = c["jade"] if second ^ bool(pair) else c["prawn"]
        add(rgb,index,tint,tower*(.63+.18*rush))
        add(rgb,index,c["custard"],(abs(d-.8)<.069)*hand*feast*.67)
        if opening:
            fly = (1-(1-min(1.,age*.45))**2)
            if second:
                fly = 1-abs(1-2*fly)
            burst = np.clip((.113-abs(distance-fly))*12,0,1)*hand*opening
            add(rgb,index,c["steam"],burst*.87)
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8)))*(1-.16*h.shine)
    # Vocal steam curls out of an individual lid and spills across the roof.
    for puff in st["steam"]:
        puff[0] += b
        age,level,side = puff
        high = level/5.65+age*.55
        curl = y-high+.062*np.sin(7*age+st["lane"][i]*6)
        mist = np.clip((.17-abs(curl))*7,0,1)*front*(sign==side)
        a = max(0.,1-age/2.15)*s.hero_light
        add(rgb,i,c["steam"],mist*a)
        if high>.85:
            cloud = abs(v*side-1+1.62*(high-.85))
            add(rgb,j,c["steam"],np.clip((.4-cloud)*3,0,1)*a*st["front"][j]*(st["grain"][j]>.29))
    st["steam"] = [p for p in st["steam"] if p[0]<2.15]
    add(rgb,j,filling,(edge<.16+.17*st["serve"])*st["front"][j]*s.hero_light*(.43+.57*steam))
    rgb *= min(1.,.23+3.35*f.energy)
