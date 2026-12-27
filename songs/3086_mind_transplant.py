"""Two machines with removable minds. Pink talks in stutters, yellow stretches
like gum. Syllables tug them out of their sockets, the kick flexes two knees,
the snare unplugs the cords and the bass bends the bodies. At the drop the
minds cross the brow and plug into the wrong hosts. Next time they travel
through the feet. The last transplant leaves a copy in each socket."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Change Of Mind Ft. Maksim - Original Mix", "artist": "Mefjus/Maksim MC",
        "bpm": 172.0, "seconds": 223}
SWATCHES = {"talk": "#ff007e", "pull": "#ffcd14", "cord": "#ffe7ef"}
KNOBS = {"stretch": Knob(1.,.38,1.6), "memory": Knob(1.,.25,1.5)}
PADS = {"transplant": Pad("fire","cord"), "clone": Pad("hold","pull")}


def setup(cube):
    g = Place(cube)
    # Two continuous paths between sockets. The lower path runs down
    # one spine, across the feet, then all the way up the other spine.
    x,y,z = (v.astype(np.float32) for v in (g.x,g.y,g.z))
    front = z>.74
    flank = cube.rails & (np.abs(x)>.77) & ~front
    post = cube.posts
    upper = front & (y>.74) & ~post
    lower = front & (y<-.74) & ~post
    path = np.where(post | cube.corners, np.sign(x)*(2+y),x)
    cross = np.where(post,z>.90,y>.90)
    return dict(score=Score(), hero=Hero("voice",270,890), x=x,y=y,z=z,
                side=x>0, post=post, front=front, upper=upper, lower=lower,
                down=lower | (post&front) | (cube.corners&front), path=path, flank=flank, cross=cross,
                sockets=cube.corners&front, diag=cube.diagonals, lane=g.lane.astype(np.float32),
                age=99., n=0, trip=0, flip=False, spoke=0, syll=9., k=9., clap=9.,
                t=0., bend=0., pitch=.5, start=0, hop=0., last=-1)


def bar(u,w):
    return np.clip(.5+(w-abs(u))*32,0,1)


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("voice",270,890), age=99., n=0, trip=0, flip=False, spoke=0,
                 syll=9., k=9., clap=9., bend=0., start=0, hop=0., last=-1)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        a["n"] = s.drops
        if f.track and f.track.phrase and f.track.phrase.kind=="chorus":
            a["n"] = sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                         for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
        a.update(start=e.beats, last=0)
    count = max(0,e.beats-a["start"])
    # After the operation they try to swap back, in shorter, rhythmically
    # opposed jumps. Only the start of a chorus opens the full circuit.
    redo = s.storm>.68 and s.since>12 and e.beat and count%16==0 and count!=a["last"]
    if s.drop or f.pad["transplant"].pressed or redo:
        a.update(age=0., trip=(a["n"]-1 if not redo else count//16)%3,
                 flip=not a["flip"], last=count, quick=bool(redo))
    age = a["age"]
    a["age"] += dt
    a["t"] += dt
    a["syll"] += dt
    a["k"] = 0. if e.kick or s.drop else a["k"]+dt
    a["clap"] = 0. if e.snap else a["clap"]+dt
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.19 and a["syll"]>.32):
        a.update(spoke=1-a["spoke"], syll=0., pitch=h.pitch)
    a["bend"] += (e.rumble-a["bend"])*(1-np.exp(-dt/.16))
    a["hop"] += (a["pitch"]-a["hop"])*(1-np.exp(-dt/.085))
    t,k,clap = a["t"],a["k"],a["clap"]
    talk = max(np.exp(-a["syll"]/.39),h.level*.68)
    low = min(1.,a["bend"])
    scene = (s.scene+a["n"])%3
    quick = a.get("quick",False)
    length = (1.8 if quick else 4.)*(1.3 if a["trip"]==1 else 1.)
    travel = min(1.,age/length)
    glide = travel*travel*(3-2*travel)
    arrive = max(0.,1-abs(age-length)/1.2)
    surge = max(0.,min(1.,(10-age)/2)) if not quick else 0.
    go = max(s.drive,surge)
    prep = min(1.,max(0.,1-s.togo/10))
    split = a["trip"]==2 or f.pad["clone"].held
    right = a["side"] ^ (a["flip"] ^ bool(travel<.5))
    x,y,z = a["x"],a["y"],a["z"]
    front,post = a["front"],a["post"]
    pink = np.zeros_like(x)
    gold = np.zeros_like(x)
    pearl = np.zeros_like(x)
    # Body language belongs to the mind, not to its machine. One body
    # ratchets to a new joint on each word while the other bends smoothly.
    bend = .32*np.sin(t*.78)+.42*(low-.45)
    jump = .20*(round(4*a["hop"])-2)
    if count//8%2:
        bend,jump = -bend,-jump
    gap = y-jump
    joints = .28+.14*talk
    teeth = bar(abs(gap)-joints,.083)+bar(gap,.09+.05*talk)
    ribbon = bar(y-bend,.16+(.24*low+.13*talk)*f.knob["stretch"])
    power = np.float32(.38+.48*go+.14*surge)*(front+np.float32(.38)*(~front)*(go>.48))
    pink += teeth*post*~right*power
    gold += ribbon*post*right*power
    # Feet stamp inwards, knees buckle, contacts snap apart on the snare.
    if k<1.28:
        strike = min(1.,k*2.1)
        hit = bar(abs(x)-.83+.73*strike,.21)*a["lower"]
        knee = bar(y+.82-1.12*strike,.15)*post
        step = (hit+knee)*(.26+.74*go)*np.clip(1.28-k,0,1)*(front+.45*(~front))
        pink += step*~right
        gold += step*right
        pearl += hit*.42*go
    port = a["sockets"] & (y<0) & a["diag"]
    pink += port*~right*(.21+.65*low)
    gold += port*right*(.21+.65*low)
    cable = a["flank"]
    if clap<1.36:
        pos = 1.-1.84*min(1.,clap)
        whip = bar(z-pos-.17*a["lane"],.29)*cable*(.28+.72*go)
        pearl += whip*.82
        recoil = bar(abs(x)-.16-.84*min(1.,clap*1.75),.18)*a["upper"]
        pearl += recoil*(.26+.59*go)
    plug = cable * bar(z-.57+.68*low,.135+.093*go)*(y>0)
    pink += plug*~right
    gold += plug*right
    if go>.26:
        memory = bar(z-.34*np.sin(.81*t+3*x),.18+.21*low)*cable*(y<0)
        pink += memory*~right*go*.73
        gold += memory*right*go*.73
    if surge:
        # Sockets spread open and the old minds trail away in depth.
        aperture = bar(y-.69+.63*glide,.29)*post*front
        echo = bar(z+.69*np.cos(1.64*age),.39)*cable
        field = (aperture+echo)*surge
        pink += field*right
        gold += field*~right
    weight = s.light*(1-.82*prep)*(.94-.25*talk)
    pink *= weight
    gold *= weight
    pearl *= weight
    for j,colour in enumerate((pink,gold)):
        sign = 1 if (j==1)^a["flip"] else -1
        speaking = j==a["spoke"]
        # A syllable pulls one plug free. Pink catches on three detents,
        # while yellow slides back into the socket without a pause.
        jerk = max(talk, max(0.,1-a["syll"]/.93))
        draw = jerk if j else round(jerk*3)/3
        tug = (.06+(.36+.20*(1-go))*draw+.18*prep) if speaking else .035
        pull = (.93-tug)*(2*glide-1)
        # Minds have separate tracks at the crossing so neither whites out.
        for bottom in ((False,True) if split else (a["trip"]==1,)):
            route = a["down"] if bottom else a["upper"]
            p = a["path"] if bottom else x
            extent = 3 if bottom else 1
            place = sign*pull*extent if not bottom else sign*(2.87-tug)*(2*glide-1)
            d = p-place
            if abs(place)<.44:
                route = route & (a["cross"]==bool(j))
            scale = (.24+.095*surge+.09*talk*speaking+.13*arrive)
            if j:
                shape = bar(d,scale*f.knob["stretch"])
            else:
                shape = np.maximum(bar(d,.58*scale),bar(abs(d)-scale,.064))
            mind = route*shape*s.hero_light
            colour += mind*(.92+.34*talk)
            pearl += mind*bar(d,.081)*(.66+.34*talk)
            if travel<1 or (speaking and tug>.21):
                lag = -sign*d if travel<1 else sign*d
                tail = (.32+.28*extent) if travel<1 else tug
                cord = (lag>scale)&(lag<scale+f.knob["memory"]*tail)
                colour += route*cord*(.41+.36*surge)
                pearl += route*cord*(a["lane"]>.72)*.44
        # Thoughts spill from the occupied sockets as the MC changes pitch.
        if speaking:
            idea = post*front*((x*sign>0)==bool(travel>=.5))
            pulse = bar(y-.77+1.88*min(1.,a["syll"]),.14+.09*a["hop"])
            colour += idea*pulse*talk*s.hero_light
            pearl += idea*pulse*talk*.60*s.hero_light
    for j in range(3):
        rgb[:,j] = c["talk"][j]*pink+c["pull"][j]*gold+c["cord"][j]*pearl
    rgb *= .12+.88*min(1.,3.55*f.energy)
