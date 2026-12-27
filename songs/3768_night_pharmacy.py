"""Friday. The chemist shuts and a club opens. Four fat lime strokes on
the front rails are the ends of a neon pharmacy cross. A syllable strikes
one tube and repeats a quarter turn away. Bass lifts the blue roller door
slat by slat. On the drop the cross spins free and splits in the glass.
The next time it rocks on one screw, then the two reflections trade places."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Friday - MK Medicine Dub", "artist": "Shadow Child, Takura", "bpm": 122.0, "seconds": 468}
SWATCHES = {"neon": "#bcff08", "night": "#3925ff", "glass": "#f7ffd4", "tube": "#7785ff"}
KNOBS = {"arms": Knob(1., .52, 1.45), "echo": Knob(.75, .32, 1.38)}
PADS = {"unbolt": Pad("fire","neon"), "mirror": Pad("toggle","night")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz.astype(np.float32)/1.30).T
    # Quarter turns in the plane of the sign. The case has depth, so
    # the return along the sides is visible when an arm passes a corner.
    plates = []
    for face in (z>.76,z<-.76):
        i = np.flatnonzero(face)
        plates.append((i, (np.arctan2(y[i],x[i])*(2/np.pi)).astype(np.float32),
                       np.hypot(x[i],y[i]).astype(np.float32),a.corner[i]))
    post = np.flatnonzero(cube.posts)
    rail = np.flatnonzero(cube.rails)
    length = np.where(abs(x[rail])<abs(z[rail]),x[rail],z[rail])
    return dict(hero=Hero("voice",300,815),score=Score(),plates=plates,
                post=post, rail=rail, x=x[post], y=y[post], z=z[post],
                floor=y[rail]<0, near=z[rail]>.76, length=length,
                time=0.,angle=0.,speed=0.,step=0.,kick=8.,crack=8.,note=8.,
                arm=0,events=[],glow=np.zeros(4,np.float32),start=0,
                act=0,spin=99.,pitch=.5,low=0.,roll=0.,slot=-1,clap=1)


def bar(d,w):
    return np.clip((w-np.abs(d))*40+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",300,815),events=[],note=8.,spin=99.,start=0,
                 act=0,kick=8.,crack=8.,angle=0.,speed=0.,roll=0.,step=0.)
        v["glow"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["time"] += b
    if s.drop:
        v.update(start=e.beats,act=s.drops,angle=0.,speed=0.)
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    v["spin"] = 0. if s.drop or f.pad["unbolt"].pressed else v["spin"]+b
    n = e.beats-v["start"]
    flip, double = n//8%2, n//16%2
    scene = (n//32+max(0,v["act"]-1))%4
    free = max(0.,min(1.,(12-v["spin"])/4))
    disco = max(free,s.storm if v["act"] and s.calm<4 else 0.)
    go = max(free,s.drive)
    reverse = -1 if f.pad["mirror"].active else 1
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["crack"] = 0. if e.snap else v["crack"]+b
    if e.snap:
        v["clap"] *= -1
    v["low"] += (max(e.rumble,f.audio.bass)-v["low"])*(1-np.exp(-b/.13))
    low = v["low"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["time"]%1
    # The shutter ratchets open on bass between kicks. It can fall back
    # under its own weight. The shutter and the sign part company at the drop.
    slot = int(phase*4)
    if v["slot"]!=slot:
        v["slot"] = slot
        if slot and low>.17:
            v["step"] += (.07+.23*low)*(-1 if double else 1)
    v["roll"] += (v["step"]-v["roll"])*(1-np.exp(-b/.074))
    i = v["post"]
    y,x,z = v["y"],v["x"],v["z"]
    slats = y*(2.6 if not flip else 3.7)-v["roll"]+.15*x
    door = bar(slats-np.rint(slats),.11+.087*low)
    bottom = -.83+1.12*low+.23*np.sin(v["time"]*.49)
    shutter = door*(y>bottom)*(.31+.63*go)*np.where(z>0,1.,.14)
    rgb[i] += (shutter*(1-.68*disco))[:,None]*c["night"]
    rgb[i] += (bar(y-bottom,.084)*(z>0)*go*(1-disco))[:,None]*c["tube"]

    # The kick rolls the rubber stop apart on the sill. A slap pulls the
    # bracket loose in the opposite direction, hats rattle its screw heads.
    i,u = v["rail"],v["length"]
    k,r = v["kick"],v["crack"]
    floor,near = v["floor"],v["near"]
    foot = bar(abs(u)-min(1.,k*1.35),.19+.052*low)*max(0.,1-k**2)*floor
    clamp = bar(u*v["clap"]+.75-2.16*r,.26)*max(0.,1-r)*~floor
    hat = max(0.,1-abs(phase-.5)*5)*min(1.,e.air*3)
    screw = bar(abs(u)-(.61 if flip else .75),.059)*~floor
    gain = np.where(near,1.,.31+.40*go)*(.21+.79*go)
    rgb[i] += ((foot+clamp)*gain)[:,None]*c["night"]
    rgb[i] += (screw*hat*gain)[:,None]*c["glass"]

    # Voice enters the delay. Keep the original tube address even while
    # the entire sign turns. Each repeat is a fourth of a turn further on.
    v["note"] += b
    v["glow"] *= np.exp(-b/.42)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["note"]>.32):
        v.update(arm=(v["arm"]+(1 if h.pitch>.39 else -1))%4,note=0.,pitch=h.pitch)
        a = v["arm"]
        v["glow"][a] = 1.
        for j in (1,2):
            v["events"].append([f.knob["echo"]*j,(a+j*(1-2*flip))%4,.58**j])
    for event in v["events"]:
        event[0] -= b
        if event[0]<=0:
            v["glow"][event[1]] = max(event[2],v["glow"][event[1]])
    v["events"] = [a for a in v["events"] if a[0]>0]
    v["glow"][v["arm"]] = max(v["glow"][v["arm"]],.55*h.level)

    # Flywheel. Each impulse adds momentum. A surviving bolt on the
    # second drop makes it rock, on the third the reflection gets ahead.
    if e.kick and disco>.1:
        v["speed"] += .17*disco
    target = (.21+.18*low+.13*free)*disco
    v["speed"] += (target-v["speed"])*(1-np.exp(-b/.55))
    v["angle"] += b*v["speed"]*reverse
    turn = v["angle"]
    # A quarter-turn detent catches the loose sign without unwinding
    # every earlier revolution when the music lets go.
    catch = round(turn)
    if scene==1:
        turn = .53*np.sin(turn*2.5)
        catch = 0.
    elif scene==3:
        turn = turn-.074*np.sin(4*np.pi*turn)
    lean = (.06+.12*flip)*np.sin(v["time"]*.5)+.11*e.crack*v["clap"]
    if double:
        lean += .18*(low-.5)*v["clap"]
    turn = turn*disco+(catch+lean)*(1-disco)
    dim = s.light*(.19+.81*min(1.,s.togo/8))
    rgb *= dim*(1-.26*h.shine)
    for j,(i,az,radius,corner) in enumerate(v["plates"]):
        reflected = j==1
        if reflected and disco<.2 and not f.pad["mirror"].active:
            continue
        angle = (.5-turn*(1.4 if scene==2 else 1.)) if reflected else turn
        dist = az-angle
        index = np.rint(dist)
        offset = (dist-index)*radius
        voice = v["glow"][index.astype(int)%4]
        width = (.081+.044*go+.061*free+.077*voice)*f.knob["arms"]
        if not reflected:
            # While the sign is still bolted on, one pair of tubes
            # retracts as the other pair answers the singer.
            long_pair = index.astype(int)%2==flip
            width *= 1-(~long_pair)*(.48-.35*voice)*(1-disco)
        tips = bar(offset,width)
        # Alternating hollow and filled tubes, a dark seam down the middle.
        if double:
            tips *= 1-.89*bar(offset,.046)
        gain = (.48+.36*go+.35*free)*(1-.18*h.shine)
        if reflected:
            gain *= .33*max(disco,float(f.pad["mirror"].active))
        body = c["night"] if reflected else c["neon"]
        if (scene==2 and flip) or (scene==3 and disco>.5):
            body = c["neon"] if reflected else c["night"]
        rgb[i] += (tips*gain*dim)[:,None]*body
        if not reflected:
            # A bright end cap hits instantly, its echo is narrower.
            end = bar(offset,.052+.092*voice)*voice
            rgb[i] += (end*s.hero_light)[:,None]*c["glass"]
            if disco>.1:
                ghost = bar(abs(offset)-.33,.039+.018*free)
                rgb[i] += (ghost*disco*dim)[:,None]*c["night"]
    rgb *= min(1.,.21+3*f.energy)
