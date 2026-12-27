"""An old jellyfish folds into a red polyp. Its frayed glass rim sinks down the
front posts and the threads take root on the floor. Each high chime lights a
new bud. On the drop the branches release scarlet hearts in little pink bells,
pumping skyward with the kick. The second brood floats upside down, the third
splits at the surface and the last fills both currents with young."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Reincarnation", "artist": "Camo & Krooked", "bpm": 175.0, "seconds": 292}
SWATCHES = {"heart": "#ff001e", "coral": "#fa4988", "glass": "#faddff",
            "deep": "#5222a5"}


def setup(cube):
    g = Place(cube)
    # Edge distance away from the centre of the crowd-facing beams.
    rim = np.where(abs(g.z)>.75, abs(g.x)+(g.z<0)*2, 2-g.z)
    face = np.flatnonzero(g.z>.75)
    return dict(face=face, hside=np.sign(g.x[face]), hpost=g.post[face], hup=g.up[face],
                hrim=rim[face], hfloor=g.y[face]<0, score=Score(), hero=Hero("lead",585,1140),
                rim=rim, side=np.sign(g.x), post=g.post, roof=~g.post & (g.y>0),
                floor=~g.post & (g.y<0), front=g.z>.75, up=g.up,
                thread=g.lane.astype(np.float32), time=0., fast=0.,
                kick=9., snap=9., bass=0., hand=1, buds=[], start=0,
                rest=0.)


def band(d, width):
    return np.clip(.5+(width-abs(d))*68,0,1)


def render(f, rgb):
    st,c = f.state,f.colour
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if f.discontinuity:
        st.update(time=0.,fast=0.,kick=9.,snap=9.,bass=0.,hand=1,
                  buds=[],start=0,rest=0.)
    if s.drop:
        st.update(start=e.beats,fast=0.,rest=0.)
    st["time"] += dt
    st["rest"] = st["rest"]+dt if s.drive<.42 else 0.
    st["kick"] = 0. if e.kick else st["kick"]+dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    st["bass"] += (e.rumble-st["bass"])*(1.-np.exp(-9*dt))
    t,k,a,bass = st["time"],st["kick"],st["snap"],st["bass"]
    count = e.beats-st["start"]
    block = count//8
    brood = (s.drops-1)%4
    big = min(1.,max(0.,(16-s.since)/5))
    drive = max(s.drive,big)
    build = np.clip((32-s.togo)/28,0.,1.)
    dim = min(1.,max(0.,s.togo/8))
    alive = min(1.,.30+2.25*f.energy)
    post,front,roof,floor = st["post"],st["front"],st["roof"],st["floor"]
    up,side,rim,thread = st["up"],st["side"],st["rim"],st["thread"]
    # The long first generation settles by degrees. Each quiet spell brings
    # back one last adult before it becomes a root.
    old = not s.drops or (s.calm>5 and not big)
    sea = np.sin(t*np.pi/4+side+thread*4)
    opening = min(1.,max(count,t)/122) if not s.drops else min(1.,st["rest"]/24)
    root = max(build, opening if old else .55)
    breath = .5+.5*np.cos(np.pi*t*.5)
    # A colony stretching along the floor. A branch ends in a scarlet
    # capsule, the heartbeat drives the sap out from the axis in pairs.
    end = .17+root*.60+.23*bass
    arm = end+.11*sea
    tips = band(rim-arm,.066+.064*bass)
    carpet = floor & (front | ((drive>.54) & (rim<1.63)) | (big>.15))
    stem = (rim < arm)*((thread>.51) | (np.cos(rim*19+side*t*.7)>.54))
    heart = tips*carpet*(.66+.43*bass)
    coral = stem*carpet*(.35+.33*bass)
    # Fronds curl up the nearest posts. Each lane bends independently.
    reach = root*(.09+.15*bass+.064*sea)+.09*e.thump
    polyp = band(up-reach,.052)*post*front
    heart += polyp*(.62+.38*e.thump)
    purple = ((up<reach)*post*front*(thread>.27))*.68
    glass = np.zeros_like(up)
    if old:
        # The cap dissolves completely when it reaches the floor.
        folded = max(0.,min(1.,(1.-opening)*5))
        height = .91-.81*opening+.055*breath+.052*side*np.sin(t*.57)
        height += .05*e.thump
        bell = post & front
        silk = height-up+.038*sea
        glass += band(silk,.051+.024*h.level)*bell*.74*folded
        heart += band(silk-.109,.053)*bell*folded
        fringe = .10+(.24+.18*thread)*(1-opening)
        purple += ((silk>.15) & (silk<fringe+.15))*bell*(.47+.49*thread)
        veil = band(rim-.46-.24*breath,.24)*roof*front*(1-opening)
        glass += veil*.54
        coral += band(rim-.13,.13)*roof*front*(1-opening)
    else:
        # Swimming is an impulse followed by a glide. Each column is
        # a stream of bells with a constricted neck, heart and trailing cilia.
        st["fast"] += dt*(.021+.041*drive+.33*np.exp(-k*3.6))*dim
        off = .22*(side>0)+.12*(~front)
        stream = up
        if brood==1:
            stream = np.where(side>0,1-up,up)
        elif brood==2:
            stream = np.where(thread>.57,1-up,up)
        elif brood==3:
            stream = np.where((side>0)==front, up, 1-up)
        if block%4 >= 2:
            off = off+.155*np.sin(t*.78+side)
        period = .34 if big or (brood==3 and block%2) else (.46 if drive>.55 else .73)
        d = st["fast"]-stream-off+.016*sea
        d -= np.floor((d+.11)/period)*period
        swarm = post & (front | (big>.2) | ((drive>.52) & (side==(1 if block%2 else -1))))
        bell = band(d,.037+.02*e.thump)*swarm
        heart += band(d-.075,.033+.013*bass)*swarm*1.10
        fringe = band(d-.16-.027*sea,.037)*swarm*(thread>.33)
        glass += bell*(.64+.21*drive+.17*big)
        purple += fringe*(.71+.29*e.air)
        coral += band(d+.045,.022)*swarm*(.50+.27*drive)
        if big:
            # First releases leave a broken ring of empty bud cases.
            shell = band(rim-(.34+.26*side+.56*breath),.235)
            coral += shell*(floor | roof)*big
    # A snare shakes a bell flat at the surface. Twin curved rims spread
    # apart from the centre, then break against the two front knots.
    impact = max(0.,1-a/1.32)
    wave = rim-(.07+1.67*min(a,1.65))
    glass += band(wave,.17)*roof*impact*drive
    purple += band(wave+.39,.195)*roof*drive*impact
    splash = band(up-(.93-.52*min(1.,a)),.091)*post*front
    coral += splash*drive*impact
    # The kick drives a second pulse underneath the rooted bells.
    beat = band(rim-min(1.64,1.78*k),.21)*floor*drive*max(0.,1.2-k)
    heart += beat
    glass += beat*.39
    for i in range(3):
        rgb[:,i] += (heart*c["heart"][i]+coral*c["coral"][i]
                     +glass*c["glass"][i]+purple*c["deep"][i])
    rgb *= alive*(1-.31*h.shine)*s.light*(.29+.71*dim)
    # High notes bud on the front. Each new attack unfolds from a point
    # to two petals with a little red heart still visible between them.
    if h.note:
        st["hand"] *= -1
        st["buds"] = [(st["hand"],h.pitch,0.)]+st["buds"][:2]
    ix = st["face"]
    petals = np.zeros_like(st["hup"])
    seed = np.zeros_like(petals)
    keep = []
    for j,(hand,p,age) in enumerate(st["buds"]):
        pos = .16+.61*p+.09*age
        opening = .035+.142*min(1.,age*1.6)
        dist = np.where(st["hpost"],st["hup"]-pos,(st["hrim"]-.83+.24*p)*.58)
        where = (st["hside"]==hand) & (st["hpost"] | (st["hfloor"]==(p<.5)))
        weight = (1-age/1.55)**1.4
        petals += band(abs(dist)-opening,.054)*weight*where
        seed += band(dist,.047)*weight*where
        age += dt*(.34 if not j and h.on else 1.)
        if age<1.55:
            keep.append((hand,p,age))
    st["buds"] = keep
    for i in range(3):
        rgb[ix,i] += (petals*c["glass"][i]*1.44+seed*c["heart"][i])*s.hero_light*alive
