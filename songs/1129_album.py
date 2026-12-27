"""I Remember. Four paper triangles hold an empty square. A blue hour
photograph develops from its margins, a shoreline and two amber lights
whose reflections touch on each sung syllable. A kick sends out the tide.
The chorus turns the page on its spine, then two pages fold out together,
then the album fans open in depth. Between verses the print fades away."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "I Remember", "artist": "deadmau5/Kaskade", "bpm": 128.0, "seconds": 593}
SWATCHES = {"paper": "#ffe6bc", "dusk": "#3016da", "slate": "#537af0",
            "shore": "#ff823f", "window": "#ff963b"}
KNOBS = {"tide": Knob(1., .15, 1.65), "distance": Knob(1., .4, 1.65)}
PADS = {"turn page": Pad("fire","paper"), "negative": Pad("toggle","slate")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    j = np.flatnonzero(cube.corners)
    # Only one triangular half of the crossed lacing grips the print.
    paper = (np.abs(x[j])+np.abs(y[j])>1.82) & (np.abs(z[j])>.84)
    post = np.flatnonzero(cube.posts)
    top = np.flatnonzero(cube.rails & (y>0))
    base = np.flatnonzero(cube.rails & (y<0))
    along = np.where(np.abs(x)<np.abs(z),x,z)
    deep = np.abs(x)>np.abs(z)
    return dict(hero=Hero("voice",285,940), score=Score(), x=x,y=y,z=z, top=top, base=base,
                j=j, paper=paper, post=post, line=along, 
                grain=cube.rng.random(cube.n).astype(np.float32), 
                start=0, chapter=0, ink=0., k=9., snap=9., turn=90., pitch=.5,
                words=0, note=9., sea=0., drift=0., wind=1, side=1)


def band(x,w):
    return np.clip(.5+(w-np.abs(x))*36,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",285,940), ink=0., k=9., snap=9., note=9., turn=90.,
                 words=0, start=0, chapter=0, sea=0., drift=0., pitch=.5, side=1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,chapter=s.drops)
        if f.track and f.track.phrase:
            v["chapter"] = sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                               for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    count = e.beats-v["start"]
    flip, reflect = count//8%2, count//16%2
    chapter = v["chapter"]
    view = (chapter+s.scene)%5
    spread = max(0., min(1., (12-s.since)/3))
    drive = max(s.drive,spread)
    # The print takes three phrases to develop. Long quiet passages
    # leave the mounts and the lights in the distance.
    if not s.drops:
        goal = min(.8,.07+s.opened/105)
    else:
        goal = .18+.64*drive+.18*s.storm
    v["ink"] += (goal-v["ink"])*(1-np.exp(-dt/5))
    ink = max(v["ink"],spread)
    v["turn"] += dt
    v["note"] += dt
    if h.note:
        if v["note"]>3 and v["turn"]>12 and s.drops:
            v["turn"] = 0.
            v["side"] *= -1
        v.update(pitch=h.pitch,note=0.,words=v["words"]+1)
    if s.drop or f.pad["turn page"].pressed:
        v.update(turn=0.,side=1 if chapter%2 else -1)
    if e.snap:
        v["wind"] *= -1
    v["k"] = 0. if e.kick or s.drop else v["k"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["drift"] += dt*(.14+.13*drive)
    v["sea"] += (e.rumble-v["sea"])*(1-np.exp(-dt/.28))
    t,low = v["drift"],v["sea"]
    k,snap = v["k"],v["snap"]
    note = max(h.level,np.exp(-v["note"]/.62))
    negative = f.pad["negative"].active
    sea, orange = (c["shore"],c["slate"]) if negative else (c["dusk"],c["shore"])
    x,y,z = v["x"],v["y"],v["z"]
    # A hinge travelling right to left seen edge-on. The next photograph
    # follows the crease on to the side rails. Later pages fan out in depth.
    turn = v["turn"]
    if turn<4.5:
        angle = np.pi*min(1.,turn/4)
        page = x*v["side"]
        if chapter==2:
            page = np.abs(x)*2-1
        if chapter>=3:
            page = .62*page+.38*y
        crease = page-np.cos(angle)+.37*(z-1)*np.sin(angle)
        edge = band(crease,.15)*min(1.,(4.5-turn)*2)
        if chapter>=3:
            edge = np.maximum(edge,.68*band(crease+.48,.11))
    else:
        edge = None
    j = v["j"]
    corners = np.where(z[j]>0,1.,.13*ink*(s.storm>.55)*((x[j]*y[j]>0)==bool(flip)))
    corner = v["paper"]*(.49+.23*note+.18*spread)*corners
    rgb[j] = c["paper"]*corner[:,None]
    # Dark blue washes in from the top of the photograph. Each clap
    # cuts a silver-edged cloud out of the developing emulsion.
    i = v["top"]
    u = v["line"][i]
    cloud = np.abs(u) if reflect else u*v["wind"]
    drift = .38*np.sin(t+.61*view)
    margin = np.abs(u-drift) > 1.-.48*ink
    light = np.where(z[i]>.7,1.,.12*ink)
    cut = cloud-(1.12 if reflect else 2.22)*snap+(0 if reflect else 1)
    sky = c["dusk"]*(margin*(.36+.44*ink))[:,None]
    sky += c["slate"]*(band(cut,.226)*(.38+.62*drive)*max(0.,1-snap*.76))[:,None]
    rgb[i] = sky*light[:,None]
    # The bass floats the shore, angled slightly differently in each print.
    i = v["post"]
    shore = -.21+.27*low+.15*np.sin(t*.63)+(.06+.11*flip)*x[i]*np.cos(t*.29)
    if view==3:
        shore += .28*x[i]*np.sin(t*1.5)
    if view==4:
        shore += .26*np.sign(x[i])*(1-2*reflect)
    d = y[i]-shore
    thickness = .07+.1*low+.14*ink
    side = np.where(z[i]>0,1.,.28*ink*(x[i]*v["side"]>0))
    wash = (d>0.06)*(d<thickness+.11)
    # A pair of warm windows. A syllable brings one forward and its
    # reflection stretches down the water. The other answers on the next.
    call = (x[i]>0)==bool(v["words"]%2)
    height = (.26+.32*v["pitch"])*f.knob["distance"]
    gap = height*np.where(call,1.,.68)-.07*note
    if view in (1,4):
        gap += .10*np.cos(t+x[i])
    pin = band(d-gap,.064+.071*note)*np.where(call,1.,.55)
    ripple = np.sin(35*d+3*t+1.8*x[i])>-.13
    trail = (d<-.07)*(d>-.13-.53*note)*ripple
    picture = sea*(wash*ink*.9)[:,None]+orange*(band(d,.037+.05*low)*(.51+.4*ink))[:,None]
    picture += c["window"]*(trail*note*.67)[:,None]
    tide = np.abs(d) if reflect else -d
    wave = band(tide-.93*k*f.knob["tide"],.105+.06*drive)*max(0.,1-k)
    picture += c["slate"]*(wave*drive)[:,None]
    # A black keyline leaves the windows legible against both the water
    # and the silver crest. Only their reflections break across the lanes.
    picture *= (1-band(d-gap,.109+.074*note))[:,None]
    rgb[i] = picture*side[:,None]
    # The lower edge catches the moon on the hats. Bass pulls the two
    # pools into one, the kick throws them to opposite ends again.
    b = v["base"]
    p = v["line"][b]
    reach = .57-.41*low+.31*e.thump
    q = np.abs(p)-reach if view!=2 else p-reach*v["wind"]
    pool = band(q,.091+.131*ink)
    lower = np.where(z[b]>.70,1.,.13*ink)
    water = sea*(pool*(.45+.45*drive))[:,None]
    glint = (v["grain"][b]>.69)*pool*e.air
    water += c["paper"]*(glint*1.3)[:,None]
    rgb[b] = water*lower[:,None]
    if edge is not None:
        rgb *= (1-.7*edge)[:,None]
        rgb += c["paper"]*(edge*np.where(z>.72,.87,.26))[:,None]
    rgb *= s.light*(.15+.85*min(1.,max(0.,s.togo/8)))
    rgb[i] += c["window"]*(pin*(.53+.65*note)*side*s.hero_light)[:,None]
    rgb *= min(1.,3.5*f.energy)*(.83+.23*spread)
