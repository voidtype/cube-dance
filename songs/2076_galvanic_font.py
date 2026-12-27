"""A black stone font with a skin of gold. Each organ chord pulls the
surface into jagged crests. White sparks jump between their tips and the
opposite rail. The drop cuts the crests square and raises the water in
gilded steps. Later the font tips on its side, then hangs from the ceiling."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Waters of Nazareth - Justice Remix", "artist": "Justice", "bpm": 124.0, "seconds": 308}
SWATCHES = {"stone": "#81500c", "leaf": "#ffbf07", "arc": "#fffbd4", "ochre": "#d78502"}
KNOBS = {"teeth": Knob(1.,.45,1.65), "tide": Knob(0.,-.32,.32)}
PADS = {"strike": Pad("fire","arc"), "tip": Pad("toggle","leaf")}


def setup(cube):
    a = Place(cube)
    x,y,z = a.x,a.y,a.z
    front = np.flatnonzero((z>.73) & ~a.corner)
    turns = []
    for across,up in ((x,y),(y,-x),(-x,-y),(-y,x)):
        # Four different cuts through one relief, one for each chord.
        side = abs(across[front])>abs(up[front])
        i,j = front[side],front[~side]
        cut = (abs(across[i])>.91)*2.+(z[i]>.91)-1.5
        turns.append((i,up[i]/.77,np.sign(across[i]),cut.astype(np.float32),
                      j,across[j]/.77,up[j]<0,(z[j]>.94)))
    depth = np.flatnonzero(cube.rails & (abs(z)<.74))
    rear = np.flatnonzero(a.post & (z<0))
    corner = np.flatnonzero(a.corner & (z>.73))
    return dict(score=Score(),organ=Hero("stab",305,1010),tone=Hero("lead",340,930),a=a,
                turns=turns,depth=depth,rear=rear,corner=corner,age=9.,strike=9.,
                tick=9.,mid=.5,root=1,start=0,chapter=0,phase=0.,clock=0.,level=0.,
                notes=0,shift=0.)


def bar(u,w):
    return np.clip((w-abs(u))*46+.5,0,1)


def render(f,rgb):
    v,c,a = f.state,f.colour,f.state["a"]
    if f.discontinuity:
        v.update(organ=Hero("stab",305,1010),tone=Hero("lead",340,930),age=9.,strike=9.,
                 tick=9.,mid=.5,root=1,start=0,chapter=0,phase=0.,clock=0.,level=0.,
                 notes=0,shift=0.)
    h = v["organ"]
    s = v["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    high = v["tone"].hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats, chapter=s.drops, phase=0., shift=0., notes=0)
        if f.track and f.track.phrase:
            v["chapter"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    ch = v["chapter"]
    count = e.beats-v["start"]
    mirror, duel, act = count//8%2, count//16%2, count//32%4
    crest = min(1.,max(0.,(10-s.since)/2))
    go = max(s.drive,crest)
    cut = max(crest,min(1.,s.storm*1.42)) if ch else 0.
    v["clock"] += db
    t = v["clock"]
    v["tick"] = 0. if e.kick or s.drop else v["tick"]+db
    v["strike"] = 0. if e.snap else v["strike"]+db
    v["age"] += db
    sounded = high.note or (high.on and abs(high.pitch-v["mid"])>.18 and v["age"]>.22)
    if sounded or (h.note and v["age"]>.14) or s.drop or f.pad["strike"].pressed:
        v.update(age=0.,mid=high.pitch if high.on else h.pitch,root=-v["root"],notes=v["notes"]+1)
        v["shift"] += (1-2*mirror)*(.21+.28*v["mid"])
    v["phase"] += (v["shift"]-v["phase"])*(1-np.exp(-db/.09))
    v["level"] += (min(1.,max(f.audio.bass,e.rumble))-v["level"])*(1-np.exp(-db/.12))
    k,snap,age = v["tick"],v["strike"],v["age"]
    bass = v["level"]
    tone = max(.66*h.level,high.level,np.exp(-age/.43))
    accent = max(0.,1-age/.72)
    # The plinth becomes a wall. Hang it upside down on the last drop.
    orientation = ((0,0,1,3,0,1,2)[min(ch,6)]+(act if duel else 0))%4 if cut>.6 else 0
    if f.pad["tip"].active:
        orientation = (orientation+1)%4
    i,y,x,lane,j,u,base,outside = v["turns"][orientation]
    rough = min(1.,(.18+.64*tone+.32*go)*f.knob["teeth"])
    # A slow flat surface at first. Each chord moves the sawtooth by
    # a different interval. On the drop the four crests square off.
    phi = v["phase"]+t*(.044+.105*go)+x*.21+lane*.16
    saw = 2*(phi-np.floor(phi)) - 1
    tooth = saw+cut*(np.sign(saw)-saw)
    line = -.21+.14*np.sin(t*.53)+.22*bass+f.knob["tide"]
    lift = .31*rough*tooth+.18*(v["mid"]-.5)
    if duel:
        lift *= x
    water = np.clip(line+lift,-.77,.77)
    q = y-water
    distance = -q
    # Layers of gold leaf below the waterline. In the storm they
    # separate into black and gold voussoirs, one course for each kick.
    pitch = .49 if act in (0,2) else .36
    step = distance/pitch
    joint = abs(step-np.rint(step))
    under = np.clip(distance*22,0,1)*np.clip((.51+.41*bass+.36*crest-distance)*17,0,1)
    blocks = np.clip((.24-joint)*29,0,1)
    submerged = under*((1-cut)*(.33+.42*blocks)+cut*blocks)
    power = .34+.51*go+.19*crest
    relief = c["ochre"]*(submerged*power)[:,None]
    bevel = bar(joint-.23,.045)*under
    relief += c["leaf"]*(bevel*power)[:,None]
    # Kick goes through the stone from the opposite direction to the
    # water, then drives the reflection back down the rear pillars.
    thud = bar(y+.94-1.53*min(1.,k*1.88),.21+.05*bass)*max(0.,1.18-1.5*k)
    relief += c["leaf"]*(thud*go)[:,None]
    rim = bar(q,.125+.105*go+.05*crest)
    relief += c["leaf"]*(rim*(.59+.42*tone))[:,None]
    # White discharge launches from the tooth that heard the chord.
    aim = (x==v["root"]) | (crest>.1) | (duel & (lane>0))
    bolt = bar(q-.98*min(1.,age*1.64),.105)*aim*accent
    crown = bar(q,.048+.072*accent)*aim
    # Opening the circuit shears black slots right through the remaining
    # gold. The ivory edge stays whole above the last cut.
    if cut>.05:
        clear = bar(joint-.5,.168)*(distance>.19)
        relief *= (1-clear*cut)[:,None]
    arc = bolt+crown*(.48+.87*tone)
    if crest:
        arc += bar(q,.146)*(.52+.36*accent)*crest
    # A clap knocks the opposite cornice loose in two halves.
    run = abs(u) if not mirror else 1-abs(u)
    split = bar(run-1.55*snap,.31)*max(0.,1.2-1.62*snap)
    # A row of organ pipes. New chords select the speaking pipe and
    # its harmonic, marked above with a short ivory bar.
    key = np.floor((u+1)*4)
    spoke = abs(((u+1)*4)%1-.5)
    pipes = bar(spoke,.32)
    chosen = (key==int(7.99*v["mid"])) | (key==(v["notes"]*3)%8)
    on = ((key+count+mirror)%2==0) | chosen
    slab = base*pipes*(.36+.58*bass)*(.25+.75*go)*on
    foot = base*bar(abs(u)-min(1.,1.7*k),.32)*max(0.,1.2-1.31*k)
    stone = c["stone"]*(base*outside*(.39+.54*go)*(1-.81*cut))[:,None]
    stone += c["leaf"]*(slab+foot*go+split*(~base)*power)[:,None]
    stone += c["ochre"]*(pipes*on*(~base)*(.21+.56*cut)*go)[:,None]
    if crest:
        stone += c["leaf"]*(pipes*crest*(~on)*.63)[:,None]
    keys = bar(spoke,.38)*chosen*(~base)*(.26+.91*tone)
    if crest:
        # Three massive gold blocks separate from the plinth. In the
        # inverted font the centre block is suspended from the ceiling.
        crenel = bar(abs(u*1.5-np.rint(u*1.5)),.31)
        stone *= (1-crest*base)[:,None]
        stone += c["leaf"]*(base*crenel*crest)[:,None]
        keys += base*crenel*crest*bar(u,.23)*accent
    # In the grooves a little gold dust is shaken off on the high hats.
    m = v["depth"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = max(0.,1-5*abs(phase-.51))*min(1.,3.6*e.air)
    d = a.z[m]/.77
    pair = (a.x[m]*a.y[m]*(1-2*mirror))>0
    dust = bar(np.abs(d*3-np.rint(d*3)),.13)*hat*(~pair)
    charge = bar(d-.93+min(2.,k*2.74),.29)*pair*max(0.,1-k)
    rgb[m] += c["leaf"]*((dust*.73+charge)*go)[:,None]
    m = v["rear"]
    echo = bar(a.y[m]-.7+min(1.55,k*1.84),.26)*max(0.,1-k)
    rgb[m] += c["ochre"]*(echo*.7*go)[:,None]
    m = v["corner"]
    chiselled = (a.x[m]*a.y[m]*(1-2*int(count//2%2))>0)
    cross = f.cube.diagonals[m]
    corner = np.where(cross, .38+.58*e.crack, .20+.56*e.thump)
    rgb[m] += c["leaf"]*((cross==chiselled)*(corner+.24*crest)*go)[:,None]
    rgb[m] += c["arc"]*(cross*crest*max(0.,1-s.since/1.7)*.83)[:,None]
    shade = s.light*(.14+.86*np.clip(s.togo/8,0,1))*(1-.21*high.shine)
    spark = s.hero_light*(.41+.59*min(1.,max(0.,s.togo/6)))
    rgb *= shade
    rgb[i] += relief*shade+c["arc"]*(arc*spark)[:,None]
    rgb[j] += stone*shade+c["arc"]*(keys*spark)[:,None]
    rgb *= min(1.,.16+3*f.energy)
