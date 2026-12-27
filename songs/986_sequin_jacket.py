"""A dancer rolls one gold shoulder at a time. The singer pulls the satin
lapels open, the bass swings the hem against the weight on the heel, and
each clap flicks one silver sequin off a cuff. At the chorus the jacket
flies off, circles the roof and catches on one corner, sleeves dangling.
In the bridge only the shirt and a few beads of sweat catch the light."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Lose Yourself to Dance (feat. Pharrell Williams)", "artist": "Daft Punk, Pharrell Williams", "bpm": 100.41, "seconds": 351}
SWATCHES = {"gold":"#ffb400", "silk":"#008a89", "pearl":"#fffcdc", "hem":"#ff7704"}
KNOBS = {"sway": Knob(1,.25,1.7), "sequins": Knob(1,0,2)}
PADS = {"toss": Pad("fire","gold"), "strut": Pad("toggle","silk")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    # Walk round the top from centre front, one unit per side.
    r = np.maximum(abs(x),abs(z))
    a,b = x/r.clip(.01),z/r.clip(.01)
    around = np.where(b>=abs(a), a*.5, np.where(a>=abs(b),1-.5*b,
                      np.where(b<=-abs(a),2-.5*a,3+.5*b)))%4
    shoulder = np.flatnonzero((y>.78)&~cube.posts)
    shoe = np.flatnonzero((y<-.78)&~cube.posts)
    arms = np.flatnonzero(cube.posts)
    # A diagonal across the four rods of a sleeve.
    slant = 1.1*(r[arms]-.90)+.52*(abs(x[arms])-abs(z[arms]))
    p = np.flatnonzero(z>.80)
    # The sequin flies along the outside of the sleeve, then over the collar.
    flight = np.where(cube.posts[p], .5*(1+y[p]), 1.5+.5*x[p])
    return dict(hero=Hero("voice",315,975), score=Score(), seed=cube.rng.random(cube.n).astype(np.float32),
                arms=arms, side=np.sign(x[arms]), height=y[arms], front=z[arms]>0, slant=slant,
                roof=shoulder, hem=shoe, top=around[shoulder], floor=around[shoe],
                collar=p, flight=flight, x=x[p], y=y[p],
                turn=0., age=90., clap=9., push=9., start=0, step=1, arm=1,
                hip=0., low=0., roll=0., note=9., voice=1, pitch=.5, hang=1)


def add(rgb, i, colour, power):
    j = np.flatnonzero(power>.009)
    if j.size:
        rgb[i[j]] += colour*power[j,None].astype(np.float32)


def gap(x):
    return abs(x-4*np.rint(x*.25))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",315,975), start=0, age=90., note=9., clap=9.,
                 push=9., turn=0., hip=0., low=0., roll=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v["start"] = e.beats
    n = e.beats-v["start"]
    act = (s.scene+2*s.drops)%4
    if s.drop or f.pad["toss"].pressed:
        v.update(age=0., hang=-1 if s.drops%2==0 else 1)
    else:
        v["age"] += dt
    age = v["age"]
    sail = min(1.,max(0.,(12-age)/2))
    go = max(s.drive,sail)
    v["turn"] += dt
    if e.beat:
        v["turn"] = round(v["turn"])
    t = v["turn"]
    v["note"] += dt
    if h.note or (h.on and v["note"]>.28 and abs(h.pitch-v["pitch"])>.2):
        v.update(voice=-v["voice"], note=0., pitch=h.pitch)
    call = max(float(h.level), max(0.,1-v["note"]*2.4))
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["push"] = 0. if e.kick else v["push"]+dt
    if e.snap:
        v["arm"] *= -1
    if e.kick:
        v["step"] *= -1
    v["low"] += (e.rumble-v["low"])*min(1.,dt*5)
    bass = float(v["low"])
    strut = f.pad["strut"].active or n//16%2==1
    # A step is sharp. The shoulders follow late and the hips lead.
    v["hip"] += (v["step"]-v["hip"])*min(1.,dt*4.1)
    v["roll"] += (v["hip"]-v["roll"])*min(1.,dt*2.8)
    sway = f.knob["sway"]
    hip = float(v["hip"])*sway
    roll = float(v["roll"])*sway
    shoulder = .24*roll+.11*float(np.sin(t*np.pi/2))
    kick = max(0.,1-v["push"]*1.45)
    clap = max(0.,1-v["clap"]*1.24)
    bare = s.calm>3 and not sail
    opening_bars = not s.drops and s.opened<16
    # Two broad heel prints. Kick rolls from heel to toe, bass slides a
    # turquoise reflection in the opposite direction on the side rails.
    i,u = v["hem"],v["floor"]
    heel = gap(u-v["step"]*(.46-.29*(1-kick)**2))
    toe = gap(u+v["step"]*(.28+.12*bass))
    floor = .04 if bare else .19+.81*go
    add(rgb,i,c["hem"],(heel<.118+.14*kick)*floor*(.48+.6*kick))
    add(rgb,i,c["gold"],(toe<.105)*floor*(.48+.47*bass))
    skid = gap(u+.2*hip)
    add(rgb,i,c["silk"],(abs(skid-.63)<.075+.24*bass)*floor*(.52+.45*bass))
    if strut:
        add(rgb,i,c["pearl"],(heel<.065)*kick*floor)
    # Bias-cut sleeves. Change the pleat count every eight bars, open the
    # leading cuff on the backbeat. A dim partner answers across the stage.
    i,side,y = v["arms"],v["side"],v["height"]
    facing = v["front"]
    cloth = .12 if bare else .28+.72*go
    lean = y-side*(shoulder-.13*hip*(1-y)) + v["slant"]*(1 if strut else -1)
    fold = lean*(1.45,2.25,1.8,2.7)[act]+.13*float(np.sin(1.57*t))
    if n//8%2:
        fold += side*.18
    if age<4:
        fold = 2.1*(y-.41*t)+v["slant"]
    hang = (side==v["hang"]) & facing
    if 4<=age<12:
        fold = np.where(hang, y*2.5+.29*float(np.cos(4.1*age))+v["slant"], fold)
    seam = abs(fold-np.rint(fold))
    sleeve = (seam<.17+.048*bass+.092*sail)
    cuff = abs(y+.38-.22*side*hip-.54*clap*(side==v["arm"]))
    other = .43 if (strut or sail or act==1) else .05
    weight = np.where(facing,1.,other).astype(np.float32)*cloth
    fabric = 1.
    if age<4:
        # The gold lifts off the body, leaving only the teal shirt.
        fabric = (y>min(.89,1.7*age-.87)) | ~facing
    elif age<12:
        fabric = hang | ~facing
    elif bare:
        fabric = 0.
    elif opening_bars:
        fabric = (side==v["step"]) & facing
    elif act==2:
        fabric = (y*side<.23+.38*hip)
    elif act==3:
        fabric = (abs(y-shoulder)<.43+.2*bass)
    if sail:
        add(rgb,i,c["silk"],(seam<.27)*facing*sail*.89)
    if 4<=age<12:
        fringe = (y>.31+.25*float(np.sin(age*3))+v["slant"]) & hang
        add(rgb,i,c["hem"],fringe*sail)
    add(rgb,i,c["gold"],sleeve*weight*fabric*(.75+.25*sail))
    add(rgb,i,c["silk"],(seam>.35)*weight*(.42+.42*bass))
    add(rgb,i,c["pearl"],(cuff<.067+.11*clap)*weight*(.42+.58*clap))
    glint = (v["seed"][i]<.17*f.knob["sequins"]) & sleeve
    add(rgb,i,c["pearl"],glint*fabric*weight*(.24+.75*e.air))
    # The voice tugs alternately on two lapels and pulls a bright line
    # from collar to cuff on the chosen side.
    i,u = v["roof"],v["top"]
    centre = .16*roll
    lapel = gap(u-centre)
    opening = .055+.17*call
    if act==2:
        opening += .11
    if act==1:
        centre *= 1.55
        lapel = gap(u-centre)
    if bare:
        opening = .025
    tailor = .08 if bare else .13 if age<4 else 1.
    add(rgb,i,c["silk"],(lapel<opening)*(.34+.41*go))
    add(rgb,i,c["gold"],(abs(lapel-opening-.12)<.098)*(.53+.34*go)*tailor)
    if sail:
        # One turn in four beats. The sleeves trail at different distances
        # until both are caught on a nail in the front corner.
        hand = v["hang"]
        spin = hand*(.5+min(age,4.))
        dist = gap(u-spin)
        tail = gap(u-spin+hand*.76)
        add(rgb,i,c["gold"],(dist<.60)*sail)
        add(rgb,i,c["hem"],(dist<.89)*(dist>.67)*sail)
        add(rgb,i,c["silk"],(tail<.38)*sail)
        add(rgb,i,c["pearl"],(dist<.14)*sail)
    if bare:
        # One slow bead of sweat, leaving a line of pinpricks.
        i = v["arms"]
        bead = y-.76+1.55*((t/5)%1)
        add(rgb,i,c["pearl"],facing*(side==v["voice"])*(abs(bead)<.085)*.78)
    rgb *= s.light*(.22+.78*min(1.,s.togo/8))
    pick = v["voice"]
    sung = gap(u-centre-pick*(opening+.11))
    add(rgb,i,c["pearl"],(sung<.07+.08*call)*(.32+.86*call)*s.hero_light)
    i = v["arms"]
    fall = abs(y-.62+.67*min(1.,v["note"]*1.9)-v["slant"])
    add(rgb,i,c["gold"],facing*(side==pick)*(fall<.23)*call*tailor*s.hero_light)
    # A sequin crosses the shoulder in one beat. A short tail leaves the
    # opposite side black even on a run of claps.
    if v["clap"]<1.28:
        i,x,y,d = v["collar"],v["x"],v["y"],v["flight"]
        way = v["arm"]
        pos = np.where(f.cube.posts[i], d, 1.5-way*.5*x)
        delta = .28+1.55*v["clap"]-pos
        hit = (y>-.8)&((x*way>0)|(y>.8))&(delta>-.082)&(delta<.25)
        add(rgb,i,c["pearl"],hit*np.clip(1.-delta*3.9,0,1)*1.23*s.hero_light)
    rgb *= min(1.,.13+3.2*f.energy)
