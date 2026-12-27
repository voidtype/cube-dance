"""Get Down Low. A caver pays out knotted tape from the roof, one length
per syllable. His yellow lamp stops, a chalk survey line shoots across
the dark and a snare sends the echo back. The sub eats a hole in the floor.
At the drop the tape runs out of control and the outline of a turquoise
cavern opens below. Next time a second shaft opens on the opposite wall,
and finally the depth soundings climb all the way back to the roof."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Get Down Low", "artist": "TC", "bpm": 173, "seconds": 260}
SWATCHES = {"lamp": "#ffb600", "wick": "#fff998", "chalk": "#dbeaff",
            "hall": "#00ffdc", "rock": "#5321df", "deep": "#007497"}


def setup(cube):
    p = Place(cube)
    x,y,z = cube.xyz01.T
    front = (p.z>0) & (cube.posts | (cube.rails & (abs(p.x)<abs(p.z))))
    depth = cube.rails & (abs(p.z)<abs(p.x))
    # Cross-section through the floor and both shafts. Distance starts at
    # the winch on the left, passes below the DJ, and ends at the right lip.
    cut = np.where(cube.posts,np.where(x<.5,1.-y,2.+y),1.+x)
    cut = np.where(cube.top & cube.rails,4.-x,cut)
    cut = np.where(cube.corners,np.where(y>.5,np.where(x<.5,0.,3.),np.where(x<.5,1.,2.)),cut)
    def section(mask,*fields):
        return (np.flatnonzero(mask),)+tuple(v[mask] for v in fields)
    lane = p.lane.astype(np.float32)
    return dict(score=Score(),voice=Hero("voice",295,920),
                wall=section(front,cut,lane,cube.posts,cube.bottom),
                abyss=section((front | (depth & (lane>.49))) & cube.bottom,cut,x,y,z,depth,cube.posts),
                tape=section(cube.posts & (p.z>0),1.-y,x>.5,lane),
                echo=section((depth | (cube.posts & (p.z<0))) & (lane>.47),z,y,x>.5,lane,cube.posts),
                lace=section(cube.corners & (p.z>0),cut,cube.diagonals,lane),
                clock=0.,kick=9.,snap=9.,word=9.,lamp=.14,
                stop=.14,side=False,lines=[],bass=0.,)


def light(rgb, idx, colour, intensity):
    i = np.flatnonzero(intensity>.006)
    if i.size:
        rgb[idx[i]] += colour*intensity[i,None].astype(np.float32)


def render(f,rgb):
    a, c = f.state, f.colour
    h = a["voice"]
    s = a["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        a.update(clock=0.,kick=9.,snap=9.,word=9.,lamp=.14,stop=.14,
                 side=False,lines=[],bass=0.,)
    a["clock"] += dt
    a["word"] += dt
    a["kick"] = 0. if e.kick else a["kick"]+dt
    a["snap"] = 0. if e.snap else a["snap"]+dt
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-dt/.19))
    t,k,sn,b = a["clock"],a["kick"],a["snap"],a["bass"]
    shock = min(1.,max(0.,(12.-s.since)/3))
    go = max(s.drive,shock)
    phase = e.beats//8%4
    act = (s.scene+s.drops)%3
    life = min(1.,3.6*f.energy)
    if s.drop:
        a.update(stop=.91,lamp=.12,side=s.drops%2==0,word=0.,lines=[],)
    # Listen for the consonant, advance one knot, and draw a survey bearing
    # from the new position. In the instrumental the low hits take over.
    if (h.note or (e.kick and a["word"]>1.5)) and s.since>.9:
        a["word"] = 0.
        a["stop"] += .095+.16*(1-h.pitch)
        if a["stop"]>.91:
            a["stop"] = .14
            a["side"] = not a["side"]
        start = 3.-a["stop"] if a["side"] else a["stop"]
        along = (-1 if a["side"] else 1)*(-1 if phase==1 else 1)
        a["lines"] = a["lines"][-2:]+[[start,along,.58+.94*h.pitch,0.]]
    a["lamp"] += (a["stop"]-a["lamp"])*(1.-np.exp(-dt/(.22 if shock else .11)))
    lamp = a["lamp"]
    hand = a["side"]

    # A sub-bass sinkhole, wider the lower it sounds. The near edge of
    # the chasm rises up the shafts while the centre of the floor stays out.
    j,u,x,y,z,depth,post = a["abyss"]
    hole = .08+.31*b
    edge = np.where(depth, .20+.47*(1.-z),np.where(post,.5+y,abs(x-.5)))
    rim = edge-hole
    lip = np.clip((.24+.18*go-rim)*15,0,1)*np.clip(rim*23,0,1)
    light(rgb,j,c["rock"],lip*(.31+.56*b)*(.44+.56*go))
    light(rgb,j,c["deep"],(abs(rim)<.048)*(.5+.5*b))
    # Kick loosens a shelf of rock on the two walls and it falls into the pit.
    if k<1.23:
        j,u,lane,post,below = a["wall"]
        fall = np.where(u<1.5,u,3.-u)
        if phase>=2:
            fall = np.where(u>1.5,1.5-fall,fall)
        rubble = np.clip(1.4-abs(fall-(.17+1.39*k*k))*4.25,0,1)
        light(rgb,j,c["hall"],rubble*(u<3)*(.41+.4*go)*(1.-.53*k))
    # Snare sonar. One sweep from the crossbeam and a delayed answer
    # receding from the crowd, leaving alternate pockets of rock untouched.
    j,z,y,right,lane,post = a["echo"]
    if sn < 1.85:
        distance = np.where(post,1.+(y if phase%2 else 1.-y),1.-z)
        gap = abs(distance+.16*(right==hand)-1.4*sn)
        light(rgb,j,c["deep"],(gap<.27)*(.56+.52*go))
        light(rgb,j,c["chalk"],(gap<.081)*(.31+.41*go))
        j,u,lane,post,below = a["wall"]
        arc = (4.-u if hand else u-3.) if phase<2 else abs(3.5-u)*2.
        light(rgb,j,c["chalk"],(u>3)*np.clip(1.22-abs(arc-1.08*sn)*3.1,0,1)*(.37+.35*go))
    j,u,lane,post,below = a["wall"]
    # Each bearing holds briefly, then erases itself from its starting point.
    for line in a["lines"]:
        line[3] += dt
        start,way,length,age = line
        if age<3.4:
            offset = ((u-start)*way)%4.
            beam = (offset<min(length,age*2.5)) & (offset>max(0.,age-1.1)*.76)
            light(rgb,j,c["chalk"],beam*(lane<.53)*(.63-.15*age))
    # The first drop cuts the floor out. The next opens a vertical chasm,
    # the last rolls concentric contours up out of it.
    j2,v,lace,run = a["lace"]
    if shock or s.storm>.46:
        if s.drops==1:
            dist = abs(u-1.5)
            knots = abs(v-1.5)
        elif s.drops==2:
            dist = np.minimum(abs(u-.55),abs(u-2.45))
            knots = np.minimum(abs(v-.55),abs(v-2.45))
        else:
            dist = abs(u-1.5)
            knots = abs(v-1.5)
        limit = .66+min(1.,s.since*1.7)
        outline = (dist<limit)*(u<3.)*(.65+.35*(lane<.5))
        roll = abs(dist-(.75+.65*np.sin(t*1.7)))<.19
        if s.drops==2:
            outline *= dist<.37+.12*np.sin(3*s.since)
        elif s.drops>=3:
            outline *= (abs(dist-(s.since*.58)%1.75)>.22)
        elif act==2:
            roll &= u<3.
        light(rgb,j,c["hall"],np.maximum(outline*shock,roll*(.48+.28*b)*s.storm))
        light(rgb,j2,c["hall"],(knots<limit)*lace*shock)
    if go>.3:
        j,z,y,right,lane,post = a["echo"]
        pool = .42+.26*np.sin(t*.73+right*2.)+.15*b
        light(rgb,j,c["rock"],(abs(y-pool)<.15)*post*go)
        vein = (abs(z-(.24+.49*b))<.19) & ~post & ((right==hand) | (y<.5))
        light(rgb,j,c["deep"],vein*go*(.51+.45*e.air))
        light(rgb,j2,c["rock"],(~lace)*(run<.47)*(v==(2 if hand else 1))*go)
    rgb *= life*s.light*(.17+.83*min(1.,max(0.,s.togo/9)))*(1.-.12*h.level)

    # Warm light only on the caver and tape. A dark halo preserves the wick
    # even as the cavern opens. The knots pass the lamp on the way down.
    j,d,right,lane = a["tape"]
    side = right==hand
    live = life*s.hero_light
    rope = side & (d<lamp) & ((lane<.32) | ((d*8)%1.<.21))
    light(rgb,j,c["lamp"],rope*live*.54)
    offset = abs(d-lamp)
    rgb[j[side & (offset<.225)]] *= .08
    glow = np.clip(1.-offset/.20,0.,1.)
    light(rgb,j,c["lamp"],glow*side*live*(.66+.68*h.level))
    light(rgb,j,c["wick"],(offset<.061+.04*h.level)*side*live*(.64+.49*max(0.,1.-a["word"]/.5)))
