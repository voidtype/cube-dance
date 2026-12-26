"""Good Times Bad Times. A pair of chalk marks divides the front into two flats.
Tangerine lanterns swing over dancing feet, next door a blue case clicks shut.
Every growl kicks the cold bulb out on its cord. The tenants swap flats on the
drop. Then the wall cracks, first at the skirting, then all the way through."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Good Times Bad Times - Document One Remix", "artist": "Camo & Krooked/Document One", "bpm": 175.0, "seconds": 296}
SWATCHES = {"paper": "#ff6000", "gold": "#ffbd06", "chalk": "#fff9eb",
            "blues": "#1233ff", "glass": "#64cfff"}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # Walk from party wall to party wall via ceiling, post and floor.
    line = np.where(g.post, 2-y, np.where(y>0,np.abs(x),4-np.abs(x)))
    flats = []
    for sign in (-1,1):
        face = np.flatnonzero((x*sign>0) & ((z>.79) | (g.post & (np.abs(x)>.95))))
        depth = np.flatnonzero((x*sign>0) & ~g.corner & np.isin(g.edge,[3,7,9,11]))
        flats.append((face,line[face],(z[face]>0).astype(np.float32),depth,
                      (.84-z[depth])/1.68,y[depth]>0))
    return dict(score=Score(),hero=Hero("bass",68,235),flats=flats,
                swing=0.,speed=0.,time=0.,heel=9.,lid=9.,ring=9.,foot=1,origin=0,
                strength=0., mix=0., tilt=1)


def ink(rgb, ids, colour, amount):
    show = np.flatnonzero(amount>.009)
    if show.size:
        i, v = ids[show], amount[show].astype(np.float32)
        for channel in range(3):
            rgb[i,channel] += colour[channel]*v


def render(f, rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(swing=0.,speed=0.,time=0.,heel=9.,lid=9.,ring=9.,foot=1,origin=0,
                  strength=0.,mix=0.,tilt=1)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["time"] += dt
    if s.drop:
        st.update(origin=e.beats, heel=0.,lid=0.,ring=0.,mix=0.)
    count = e.beats-st["origin"]
    act = s.scene%4
    other = count//8%2
    together = count//16%2
    opening = min(1.,max(0.,(10-s.since)*.5))
    drive = max(s.drive,opening)
    live = min(1.,3*f.energy)
    st["strength"] += (drive-st["strength"])*(1-np.exp(-dt*1.6))
    # On the quiet pickup the detector can hear a pulse before there is real weight.
    moved_in = min(1.,s.opened/52+float(s.drops>0))
    go = max(st["strength"],opening)*(.08+.92*moved_in)
    for key in ("heel","lid","ring"):
        st[key] += dt
    if e.kick:
        st["heel"] = 0.
        st["foot"] *= -1
    if e.snap:
        st["lid"] = 0.
    # Damped pendulum. A low growl pulls on the cord. A bright one bats it sideways.
    if h.note or s.drop:
        st["tilt"] *= -1
        st["ring"] = 0.
        st["speed"] = st["tilt"]*(1.55+2.1*h.pitch)
    step = min(dt,.12)
    st["speed"] += (-10*st["swing"]-1.85*st["speed"])*step
    st["swing"] = float(np.clip(st["swing"]+st["speed"]*step,-.61,.61))
    pendulum = 1.13+.48*h.level+st["swing"]+.13*np.sin(st["time"]*1.57)
    # The first breach travels under the door. Later the ceiling goes too.
    leak = 0.
    if s.drops and drive>.35:
        leak = (.49 if together else .08) + (.34 if act in (1,3) else 0.)
        if s.drops>=2:
            leak = .5+.42*np.sin(.785*st["time"])
    st["mix"] += (leak-st["mix"])*(1-np.exp(-dt*2))
    split = st["mix"]
    heat = live*s.light*min(1.,.27+.1*max(0.,s.togo))*(.74+.22*s.storm+.35*opening)
    heel,lid = st["heel"],st["lid"]
    hop = max(0.,1.-(2.15*heel-1.)**2)
    shut = np.exp(-2.7*lid)
    party = s.drops%2
    for k,(i,d,front,j,along,roof) in enumerate(st["flats"]):
        warm = k==party
        # Rear posts carry just the far echo of the party.
        power = heat*(front + (1-front)*go*.42)
        floor = power*(.06+.94*moved_in**2)
        edge = np.minimum(d,4-d)
        # Make room for the colour crossing the wall.
        through = (edge<split*1.38)&((d>2)|(s.drops>=2))
        if split>.05:
            power = power*(1-.88*through)
            floor = floor*(1-.88*through)
        # Chalk line ends separate as the wall opens.
        ink(rgb,i,c["chalk"],(np.abs(edge-.48*split)<.055)*power*(1-.84*split))
        if warm:
            sway = .115*np.sin(1.57*st["time"] + 2.7*d)
            pitch = (.55,.69,.46,.63)[act]
            p = (d+sway+.16*other)/pitch
            lamp = np.abs(p-np.rint(p))
            cord = (d>.12)&(d<1.19+1.02*go)
            ink(rgb,i,c["paper"], (lamp<.31)*cord*power)
            ink(rgb,i,c["gold"], (lamp<.135)*cord*power*(.54+.46*e.air))
            # Two unequal hops, one shoe always planted on the floor.
            first = 3.17+.29*st["foot"]-.82*hop
            second = 3.56-.18*st["foot"]-.29*hop
            boot = np.minimum(np.abs(d-first),np.abs(d-second))
            ink(rgb,i,c["paper"],(boot<.24)*floor*(.46+.54*go))
            ink(rgb,i,c["gold"],(boot<.12)*floor*(.28+.72*e.thump))
        else:
            # Hard shell with nickel clasps. The snare slams its lid down the post.
            end = 2.88-.75*go+.86*shut
            case = (d>end)&(d<3.8)&(np.abs(d-3.31)>.09)
            ink(rgb,i,c["blues"], case*floor*(.64+.36*go))
            buckle = (np.abs(d-end)<.15) | (np.abs(d-3.55)<.08)
            ink(rgb,i,c["glass"], buckle*floor*(.44+.56*shut))
            cord = (d>.52)&(d<pendulum)&(np.abs(d-1)>.09)
            ink(rgb,i,c["blues"],cord*power*.55)
            bulb = np.abs(d-pendulum)
            shine = max(h.level,np.exp(-st["ring"]*3))
            light = front*s.hero_light*live
            ink(rgb,i,c["blues"], (bulb<.24+.19*shine)*light)
            ink(rgb,i,c["glass"], (bulb<.12+.1*shine)*light*(.68+.58*shine))
            ink(rgb,i,c["chalk"], (bulb<.07)*light*shine)
        # Sound punches through both flats on the backbeat, followed by a bass echo.
        wave = np.abs(along-(lid-.13))
        kick = np.abs(along-(1.-heel))
        ink(rgb,j,c["gold"] if warm else c["glass"], ((wave<.26)*roof+(kick<.26)*~roof)*go*heat)
        if opening:
            ink(rgb,j,c["paper"] if warm else c["blues"],(along<.53)*heat*opening)
        if split>.05:
            ink(rgb,i,c["blues"] if warm else c["paper"],through*heat*front*.93)
        # A clap sprays confetti in the hall, landing at different heights either side.
        fall = np.abs(d-(.21+2.65*lid+.28*k))
        ink(rgb,i,c["gold"] if warm else c["glass"], (fall<.24)*go*power*.94)
