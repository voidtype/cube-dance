"""Stop & Search. Four voices made to stand still. Each syllable ratchets a
blue search plane down a post, doubles it back or passes it to another voice.
An amber dot dodges it by a corner. At the drop the plane hits thin air and
all four pockets turn out at once. Later the searches go in opposing pairs,
with the contents skidding across the floor on every heavy low hit."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Stop & Search", "artist": "Whiney/P Money/Frisco/Sweetie Irie/Hugh Hardie", "bpm": 174.0, "seconds": 202}
SWATCHES = {"uniform": "#1425d6", "scan": "#00b2ff", "ice": "#affbff",
            "cash": "#ff9900", "coin": "#ffda64", "copper": "#d74404"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    front = z>.74
    # The two back voices also have a strip down the inside of each
    # front post so a response is always visible across the crowd.
    seat = ((x>0).astype(int)+2*(z<0)).astype(int)
    cross = cube.rails & (abs(z)>.74)
    floor = cube.rails & (y<0)
    belt = np.where(cross, x, z)
    # Distance around a pocket's lip. Along a post then around its elbow.
    way = np.where(cube.posts, y, np.sign(y)*(2-abs(x)))
    way = np.where(cube.corners, np.sign(y)*(1+.45*(abs(y)-abs(x))), way)
    elbows = front & (cube.posts | cube.corners | cross)
    return dict(score=Score(), mc=Hero("voice", 355, 895), seat=seat,
                x=x, y=y, z=z, arm=belt, way=way, elbows=elbows,
                front=front, floor=floor, cross=cross, post=cube.posts,
                roof=cube.rails & (y>0), stripe=(np.floor((belt+1)*7).astype(int)%2 == 0),
                skew=(.33*(abs(x)-abs(z))+.08*(1-abs(z))).astype('f'),
                diagonal=cube.diagonals, fleck=g.grain,
                lane=g.lane.astype('f'), t=0., hit=9., snap=9., start=0,
                side=1, voice=0, heard=0, tick=9., previous=.67, target=.67,
                here=.67, spill=9., low=0., high=0., hiss=0., stride=0.)


def put(rgb, colour, amount):
    for k in range(3):
        rgb[:, k] += amount*colour[k]


def bar(distance, width):
    return np.clip((width-abs(distance))*38+.5, 0, 1)


def render(f, rgb):
    d, c = f.state, f.colour
    h = d["mc"]
    s = d["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        d.update(t=0., hit=9., snap=9., start=0, side=1, voice=0, heard=0,
                 tick=9., previous=.67, target=.67, here=.67, spill=9.,
                 low=0., high=0., hiss=0., stride=0.)
    if s.drop:
        d.update(start=e.beats, spill=0., heard=0, t=0.)
    n = max(0, e.beats-d["start"])
    verse, bar8 = n//32%4, n//8%4
    hot = min(1., max(0., (10-s.since)/2))
    go = max(hot, s.drive)
    d["t"] += dt
    d["tick"] += dt
    d["spill"] += dt
    d["hit"] = 0. if e.kick or s.drop else d["hit"]+dt
    d["snap"] += dt
    if e.snap:
        d.update(snap=0., side=-d["side"])
    d["low"] += (e.rumble-d["low"])*(1-np.exp(-dt/.16))
    d["hiss"] = max(0., d["hiss"]-dt*3.6)
    if e.air > d["high"]+.06 and .3 < f.audio.beat < .8:
        d["hiss"] = 1.
    d["high"] += (e.air-d["high"])*min(1., 4*dt)
    t, kick, snap, low = d["t"], d["hit"], d["snap"], d["low"]
    # Each MC has a different order of stops. Loud syllables jab and
    # recoil, rests freeze the hand. Exchange voices every eight beats.
    who = (0, 3, 1, 2)[(bar8+verse)%4]
    if h.note or (e.beat and d["tick"]>1.25):
        stops = ((3, 2, 1, 2, 0, -1, -2, -3), (-3, -1, -2, 0, 1, 3, 2, 1),
                 (3, 1, -1, -3, -2, 0, 2, 1), (0, -2, -1, 1, 3, 0, 2, -3))
        key = d["heard"]%8
        d.update(voice=who, heard=d["heard"]+1, previous=d["here"], tick=0.,
                 target=stops[who][key]*.231+.15*(h.pitch-.45))
    r = min(1., d["tick"]*5.2)
    d["here"] = d["previous"]+(d["target"]-d["previous"])*r*(2-r)
    pos = d["here"]
    if s.since < 1:
        pos = .86-1.72*s.since
    x, y, z, seat = d["x"], d["y"], d["z"], d["seat"]
    post, arm = d["post"], d["arm"]
    # A sub pulse runs the length of the depth rails as paired blue
    # brackets, mirrored on the floor in front of the DJ.
    d["stride"] += dt*(.27+.63*low)
    squeeze = .15+.52*low
    if verse%2:
        squeeze = .45+.29*np.sin(d["stride"]*2)
    rail = bar(abs(arm)-squeeze, .098+.128*low)
    bass = rail*(d["floor"] | (d["roof"] & ~d["cross"] & (go>.55)))
    if verse==2:
        bass = rail*(d["floor"] | (d["roof"] & ~d["cross"]))*(z>.08)
    put(rgb, c["uniform"], bass*(.38+.59*go))
    # The kick locks two blue cuffs onto opposite ends of the posts.
    # On alternating phrases the locks cross in the centre, then split.
    punch = np.exp(-kick*3.7)
    at = .72-.56*punch if bar8<2 else .24+.49*punch
    hand = np.where(x*d["side"]>0, 1., -1.)
    band = bar(y-hand*at, .13+.135*low)*post*(d["front"] | (x*d["side"]>0))
    put(rgb, c["uniform"], band*(.26+.64*go+.28*punch))
    if kick < .95:
        lock = bar(y+hand*(.74-1.55*kick), .147)*post
        put(rgb, c["scan"], lock*go*(.84-.47*kick))
    # A clap slams a pair of striped barriers shut from opposite ends.
    # High ticks pick out the missing teeth.
    shut = min(1., snap*3.6)
    gap = abs(arm)-.76+.64*shut
    check = d["stripe"] if d["side"]>0 else ~d["stripe"]
    barrier = d["roof"] & d["front"]
    if verse%2 and bar8 in (1, 3):
        barrier = d["floor"] & d["front"]
    if verse==3:
        gap = arm*d["side"]+.63-1.24*shut
    tape = bar(gap, .35)*barrier
    put(rgb, c["scan"], tape*check*(.31+.55*go))
    put(rgb, c["ice"], tape*~check*(.72*np.exp(-snap*2.6)+.46*d["hiss"]))
    if snap < .76:
        put(rgb, c["ice"], d["diagonal"]*d["front"]*(y*d["side"]>0)*(.78-snap))
    # On a heavy kick the coins fly out in arcs. The drop empties all
    # four pockets together, then each of the MCs has a different spill.
    if e.kick and (s.drops or s.opened>64) and d["spill"]>2.4 and go>.5 and (hot or n%4<2):
        d["spill"] = 0.
    age = d["spill"]
    if age < 2.7:
        a = age*(.75+.57*d["lane"])
        height = .05+1.5*a-1.66*a*a
        coins = bar(y-height, .34)*post*(d["fleck"]>.32)
        run = bar(abs(arm)-abs(1.74-a*1.22), .42)*d["floor"]*(d["fleck"]>.28)
        sparks = (coins+run)*min(1., 2.7-age)
        put(rgb, c["cash"], sparks*(.61+.41*hot))
    if hot:
        put(rgb, c["copper"], f.cube.corners*(d["fleck"]>.37)*hot)
        put(rgb, c["cash"], d["floor"]*d["front"]*check*hot*(.77+.21*low))
    rgb *= s.light*min(1., .24+.095*s.togo)*(1-.25*h.level)
    # The flat scanner, brightest edge last. A short negative image
    # on the facing post answers the line as the hand skips sideways.
    speaker = d["voice"]
    lead = (seat%2 == speaker%2)
    same = (seat == speaker) | (lead & d["front"])
    level = max(h.level, np.exp(-d["tick"]*3.8))
    delta = y - np.where(lead | (verse==0), pos, -pos) + d["skew"]
    wide = .215+.115*level+.11*hot
    scan = bar(delta, wide)*post
    echo = np.where(same, 1., np.where(d["front"], .35+.26*go, .08*go+.49*hot))
    put(rgb, c["scan"], scan*echo*(.65+.31*level)*s.hero_light)
    blade = bar(delta+.63*wide, .066+.04*hot)*post
    put(rgb, c["ice"], blade*echo*(.65+.33*level)*s.hero_light)
    # Escape around the elbow whenever the search reaches an end stop.
    ahead = pos+(.53+.21*punch)*(1 if d["target"]>d["previous"] else -1)
    point = abs(d["way"]-ahead)
    runner = d["elbows"] & lead
    # Cut a clean silhouette even where the coin skims a blue cuff.
    rgb *= np.where(runner & (point<.235), .09, 1.).astype("f")[:, None]
    put(rgb, c["cash"], bar(point, .16)*runner*1.1*s.hero_light)
    put(rgb, c["coin"], bar(point, .063)*runner*.63*s.hero_light)
    rgb *= min(1., 3.7*f.energy)*min(1., .48+.07*s.togo)
