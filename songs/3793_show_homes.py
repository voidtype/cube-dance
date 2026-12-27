"""American Dream Part II. Four immaculate pastel show homes with a timed
sprinkler. Every sung note switches a window on. Clap and the awnings snap
back, exposing bare props. The bass stretches the houses like an accordion.
On the drop the street folds flat and the still-lit windows stack up on
one post. The truck takes them away, revealing a huge banded desert sun.
On each return they pack up in a different order under a different sky."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "American Dream Part II", "artist": "TEED", "bpm": 125.0, "seconds": 308}
SWATCHES = {"butter": "#ffce54", "mint": "#03ea89", "shell": "#ff4975", "sky": "#5eabff",
            "bulb": "#ffdb70", "prop": "#847c88", "desert": "#ff3b13", "heat": "#ff0643"}
KNOBS = {"awning": Knob(1.,.4,1.4), "sun": Knob(1.,.72,1.25)}
PADS = {"pack": Pad("fire","desert"), "lights": Pad("hold","bulb")}
PAINT = ("mint","shell","sky","butter")


def setup(cube):
    x,y,z = cube.xyz.T
    lot = ((x>0)*1+(z<0)*2).astype(int)
    feet = np.flatnonzero((y<-.98)&(~cube.posts))
    posts = np.flatnonzero(cube.posts)
    roof = np.flatnonzero((y>.98)&(~cube.posts))
    d = 1.30-np.minimum(abs(x),abs(z))
    outer = (abs(x)>1.20)
    # Distance around the block, starting at the front left.
    street = np.where(abs(x)<abs(z),np.where(z>0,x+1.3,6.5-x),np.where(x>0,3.9-z,9.1+z))
    front = np.flatnonzero(z>.78)
    return dict(score=Score(), h=Hero("voice",320,820), x=x, y=y, z=z, d=d,
                lot=lot, foot=feet, post=posts, roof=roof, diag=cube.diagonals, outer=outer,
                front=front, street=street[feet], clock=0.,kick=9.,slap=9.,age=99.,light=np.zeros(4),
                low=0., tilt=1, start=0, visit=0, lamp=0, note=9., pitch=.5)


def add(rgb,i,tone,v):
    j = np.flatnonzero(v>.009)
    rgb[i[j]] += tone*v[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(clock=0.,kick=9.,slap=9.,age=99.,note=9.,start=0,visit=0,
                  h=Hero("voice",320,820))
        st["light"][:] = 0
    h = st["h"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop or f.pad["pack"].pressed:
        st.update(age=0.,start=e.beats,visit=max(1,s.drops))
        if s.drop and f.track and f.track.phrase:
            st["visit"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
        st["light"][:] = 1.
    else:
        st["age"] += b
    st["clock"] += b
    st["note"] += b
    age,t,n = st["age"],st["clock"],e.beats-st["start"]
    act = s.scene%3
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["slap"] = 0. if e.snap else st["slap"]+b
    if e.snap:
        st["tilt"] *= -1
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.18 and st["note"]>.28):
        st.update(note=0.,lamp=1-st["lamp"],pitch=h.pitch)
        st["light"][st["lamp"]] = 1.
        st["light"][3-st["lamp"]] = .75
    st["light"] *= np.exp(-b/.98)
    window = np.maximum(st["light"],float(f.pad["lights"].held))
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.19))
    low,k,clap = st["low"],st["kick"],st["slap"]
    slam = max(0.,min(1.,(11-age)/2))
    go = max(s.drive,slam)
    alive = min(1.,.16+3.2*f.energy)
    flip = st["visit"]%2
    side = 1 if flip else -1
    order = np.array(((0,1,2,3),(2,3,0,1),(1,0,3,2),(3,1,0,2))[st["visit"]%4])
    # A hinge on each foundation. The front houses pack last on the
    # first removal and first on the second. The empty street rebuilds.
    fold = np.clip((age+.23-.26*order)/1.05,0,1)
    rebuild = np.clip((age-13-.52*order)/3.,0,1)
    standing = 1-np.sin(1.57*fold)*(1-rebuild)
    if age>19:
        standing[:] = 1.
    rise = min(1.,(age+.63)/4)
    sun = min(1.,max(0.,(21-age)/5))*(.81+.19*rise)
    if age>21 and st["visit"] and go>.6 and act==1:
        sun = .58*max(0.,np.sin(t*np.pi/8))
    tones = np.stack([c[name] for name in PAINT])
    # The next block along the street brings the other two fronts
    # into view. Keep the truck in the same colours as the houses.
    if (s.scene+st["visit"])%2:
        tones = tones[[2,3,0,1]]
    bounce = np.sin(np.pi*min(k/.82,1.))*go
    height = (.74+.53*low+.38*bounce+.13*np.sin(t*.73+order*1.45))*standing
    if st["visit"] and act==2:
        height *= .75+.24*np.sin(t*3.14+np.array([0.,3.14,1.57,4.71]))
    if n//8%2:
        height += np.array([1,-1,-1,1])*.24*np.sin(t*1.57)*standing*go
    strength = np.array([1.,1.,.04+.085*go,.04+.085*go]) * standing
    # One light inside each window. The posts have outer painted
    # facades, inner props and striped canvas awnings on spring hinges.
    i = st["post"]
    y,L = st["y"][i]+1.,st["lot"][i]
    up = height[L]
    trim = y-up
    shade = .26*f.knob["awning"]+.39*e.crack
    canvas = (trim<0)&(trim>-shade)&(np.cos(30*trim)>-.33)
    frame = (trim<0)&st["outer"][i]
    back = (trim<-.25)&(~st["outer"][i])&(y<.58+.82*e.crack)
    v = (frame|canvas)*strength[L]*(.63+.24*go)
    rgb[i] += tones[L]*v[:,None]
    add(rgb,i,c["prop"],back*strength[L]*(.13+.47*e.crack))
    pane = (abs(y-.45*up)<.095+.23*window[L])&(~st["outer"][i])
    add(rgb,i,c["bulb"],pane*strength[L]*(.09+.83*window[L]))
    # The pitched voice picks out the whole roofline of the calling house.
    add(rgb,i,c["bulb"],(abs(trim)<.062+.11*window[L])*strength[L]*(.15+.78*window[L]))
    # Front lawns and crossed window panes. Sprinkler heads swing in
    # opposite arcs and jerk back on the backbeat.
    i = st["foot"]
    d,L = st["d"][i],st["lot"][i]
    tick = (np.floor(t*3)%12)/12
    radius = .22+.92*abs(2*tick-1)
    base = d < (.38+.52*low+.32*e.thump)
    paint = base*(~st["diag"][i])*strength[L]*(.44+.42*go)
    rgb[i] += tones[L]*paint[:,None]
    add(rgb,i,c["bulb"],st["diag"][i]*strength[L]*(.08+.81*window[L]))
    add(rgb,i,c["butter"],(L>=2)*st["diag"][i]*window[L]*standing[L]*go*.55)
    add(rgb,i,c["mint"],(abs(d-radius)<.09+.12*e.air)*strength[L]*(.36+.62*e.air))
    # Lintels snap off their props. A kick sends the paving flying
    # apart from the centre. Both still play while the street is flat.
    i = st["roof"]
    d,L = st["d"][i],st["lot"][i]
    catch = abs(d-.12-1.67*clap)<.21+.11*go
    target = (st["x"][i]*st["tilt"]>0)|(n//16%2==1)
    add(rgb,i,c["shell"],catch*(.08+.92*target)*np.where(L<2,1.,.10)*go*max(0.,1-clap))
    # In the louder streets one row of shutters flips over at a time.
    blinds = (abs(st["x"][i])<.96)&(st["z"][i]>0)&(np.cos(22*d+clap*5)>.05)
    if st["visit"] and age>17 and clap<.76:
        add(rgb,i,c["sky"],blinds*go*low*(1-clap)*(.4+.57*target))
    add(rgb,i,c["prop"],(d<.16+.17*low)*strength[L]*go*.59*st["diag"][i])
    i = st["foot"]
    add(rgb,i,c["butter"],(abs(st["d"][i]-1.3+1.84*k)<.26)*(st["z"][i]>0)*go*max(0.,1-k))
    if age<8:
        # Deep apricot reflection across the side rails of the lake.
        v = st["foot"]
        lake = (abs(st["z"][v])<.94)&(np.cos(9*st["z"][v]+2*t)>-.5)
        add(rgb,v,c["desert"],lake*.94)
        # Four bright panes close up along the kerb, ride up the post
        # in a concertina, then recede down the side of the truck.
        i = st["foot"]
        road = (st["street"]-(2.6 if flip else 0)+5.2)%10.4-5.2
        for j in range(4):
            start = (-2.6,0.,-5.2,2.6)[j] if flip else (0.,2.6,-2.6,5.2)[j]
            off = age-.32*order[j]
            if 0<=off<3.:
                gap = abs((road-start*(1-min(1.,off/2.6)**2)+5.2)%10.4-5.2)
                add(rgb,i,tones[j],(gap<.42)*.96)
        i = st["post"]
        Y = st["y"][i]+1
        climbed = np.clip((age-1.8)/2.1,0.,1.)
        slide = max(0.,age-5.)**2*.47
        stack = (st["x"][i]*side>0)&(st["z"][i]>0)
        for j in range(4):
            dy = abs(Y-(.25+.46*j)*climbed+slide)
            add(rgb,i,tones[j],stack*(dy<.19)*climbed)
            add(rgb,i,c["bulb"],stack*(dy<.065)*climbed)
        if age>5:
            i = st["foot"]
            tail = (st["x"][i]*side>.96)&(abs(st["z"][i]-1.3+(age-5))<.44)
            add(rgb,i,c["heat"],tail*.96)
    rgb *= s.light*(1-.23*(1-slam))*(.16+.84*min(1.,max(0.,s.togo/8)))
    if sun>.01:
        # A low disc climbs out of the dry lake. Cut broad dark bands
        # in the disc. On subsequent removals its track slants further.
        i = st["front"]
        x,y = st["x"][i],st["y"][i]
        drift = .24*np.sin(.46*t)+.34*(st["visit"]>1)*side
        centre = -1.36+1.92*rise+.25*np.sin(t*.86)+.28*bounce
        r = (1.47+.34*low+.18*h.level)*f.knob["sun"]
        rho = np.hypot(x-drift,y-centre)
        band = y+.14*x*side+.24*np.sin(t*.86)
        stripes = np.cos(10*band) > -.34
        add(rgb,i,c["heat"],(rho<r)*stripes*sun*1.05)
        add(rgb,i,c["desert"],(rho<r-.14)*stripes*sun*(.55+.45*low))
        add(rgb,i,c["butter"],(abs(rho-r)<.095+.12*e.thump)*sun*.98)
        glint = abs(band+.73-1.49*st["pitch"])<.096+.14*h.level
        add(rgb,i,c["bulb"],glint*max(h.level,np.exp(-st["note"]/.46))*sun)
    rgb *= alive
