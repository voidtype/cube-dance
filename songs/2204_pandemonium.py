"""The palace of Pandemonium. Twelve organ pipes emerge through a coal floor,
each breathing at its own height. A clear note opens a pair of red mouths
and fires a gold tongue through the pipe. The pedals stamp and the valves clap.
All stops out on the drop, the roof comes down blazing. The second roof grows
its own inverted pipes, playing against the ones below across a black gap."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Pandemonium - Original Mix", "artist": "Arkasia", "bpm": 130.0, "seconds": 330}
SWATCHES = {"iron": "#a11000", "eye": "#ff0800", "brass": "#ff7400",
            "gold": "#ffba17", "fire": "#ffeb97"}
KNOBS = {"bellows": Knob(1,.48,1.42), "mouth": Knob(1,.52,1.7)}
PADS = {"all stops": Pad("fire","gold"), "invert": Pad("toggle","eye")}


def setup(cube):
    x,y,z = cube.xyz.T
    post = np.flatnonzero(cube.posts)
    # Three different visible rods per post. The foremost rank has
    # six independently voiced pipes, the rear rank echoes them.
    lane = (np.abs(x[post])>1.15).astype(int)+(np.abs(z[post])<1.15)
    pipe = lane+3*(x[post]>0)+6*(z[post]<0)
    roof = np.flatnonzero(cube.rails & (y>0))
    base = np.flatnonzero(cube.rails & (y<0))
    ends = np.flatnonzero(cube.corners & (z>0))
    across = np.where(np.abs(x)<np.abs(z),x,z)
    return dict(score=Score(), lead=Hero("lead",405,1160), post=post, pipe=pipe,
                height=(y[post]+1)*.5, front=pipe<6, row=np.arange(12),
                roof=roof, r=across[roof], lintel=z[roof]>1., edge=y[roof]>1.15,
                base=base, foot=across[base], near=z[base]>1., outer=y[base]<-1.15,
                ends=ends, high=y[ends]>0, right=x[ends]>0, grille=cube.diagonals[ends],
                grain=cube.rng.random(len(base)).astype(np.float32),
                t=0., lift=np.zeros(12), sung=np.full(12,10.), impact=99., kick=9.,
                snap=9., bass=0., register=0, note=0, last=.5, start=0, second=False,
                period=np.array([8,5,11,7,13,6,9,14,10,12,15,16]))


def paint(rgb,i,c,value):
    j = np.flatnonzero(value>.009)
    rgb[i[j]] += value[j,None]*c


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(lead=Hero("lead",405,1160), t=0., impact=99., kick=9., snap=9.,
                 bass=0., register=0, note=0, last=.5, start=0, second=False)
        v["lift"].fill(0)
        v["sung"].fill(10)
    h = v["lead"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["t"] += dt
    t = v["t"]
    if s.drop:
        v.update(start=e.beats,second=s.drops>=2,register=0)
        if f.track and f.track.phrase:
            v["second"] = any(p.kind=="chorus" and p.time<(f.track.elapsed or 0)-20*s.span
                              for p in f.track.phrases)
    v["impact"] = 0. if s.drop or f.pad["all stops"].pressed else v["impact"]+dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.19))
    if e.kick:
        v["register"] += 1
    age,k,j = v["impact"],v["kick"],v["snap"]
    low = min(1.,v["bass"])
    n = e.beats-v["start"]
    bank = n//8%2
    act = s.scene%4
    fan = min(1.,max(0.,(11-age)/3))
    go = max(s.drive,fan)
    hush = bool(f.track and f.track.phrase and f.track.phrase.kind in ("intro","down","outro"))
    if hush and not fan:
        go *= .42
    if not s.drops and age>11:
        go *= .47+.53*min(1.,s.opened/48)
    build = np.clip(1-s.togo/24,0,1)
    inverted = (v["second"] and go>.48 and act!=3) ^ f.pad["invert"].active
    # Pedals on the front floor. Their hot cores travel sideways in pairs,
    # a new spacing for each kick. Behind come dull, crumbling coals.
    x,b = v["foot"],v["base"]
    reach = min(1.,k*1.68)
    q = np.abs(x)-(.91-.81*reach if bank else .13+.78*reach)
    pedal = np.clip((.22-np.abs(q))*19,0,1)*max(0.,1.08-k)
    paint(rgb,b,c["gold"],pedal*(.19+.82*go)*(v["near"] | (v["outer"] & (go>.68))))
    coals = np.sin(8*x+1.5*t+v["grain"]*2)>.55
    paint(rgb,b,c["iron"],coals*(.47+.59*low)*(v["near"] | (v["grain"]<.2)))
    paint(rgb,b,c["eye"],(np.abs(x)<.115+.41*low)*v["near"]*(.44+.41*go))
    # Six stops, each connected to a front mouth. Separate attacks on
    # the same pitch excite alternating ranks, with a quieter octave behind.
    v["sung"] += dt
    if h.note or (h.on and abs(h.pitch-v["last"])>.17 and v["sung"].min()>.27):
        key = min(5,max(0,int(h.pitch*6)))
        v["note"] += 1
        a = (key%3)+3*((key//3+v["note"]+bank)%2)
        v["sung"][[a,3*(1-a//3)+(a+1)%3,6+a]] = 0.
        v["last"] = h.pitch
    rank = v["row"]
    voice = np.exp(-v["sung"]/.63)
    sway = .5+.5*np.sin(6.283*t/v["period"]+rank*2.27)
    sequence = ((rank*5+v["register"]*(1 if bank else -1))%6)/5
    if act==1:
        sequence = np.where(rank%2,1-sequence,sequence)
    elif act==2:
        sequence = np.abs(sequence-.5)*2
    breath = .14+.43*sway*(1-go)+go*(.17+.38*sequence)+.24*low+.23*voice
    breath *= f.knob["bellows"]
    breath = np.clip(breath*(1-.54*build),.105,.97)
    # The entire organ surges up, and recoils in six successive ranks.
    thrust = np.clip((2.34+sequence*1.8-age)*1.65,0,1)
    want = np.maximum(breath,thrust)
    v["lift"] += (want-v["lift"])*(1-np.exp(-dt/np.where(want>v["lift"],.15,.56)))
    if age<.21:
        v["lift"].fill(1.)
    p,u,y = v["pipe"],v["post"],v["height"]
    face = np.where(v["front"],1.,.38*(bank==((p%3)==0))+.16*fan).astype(np.float32)
    if hush and not fan:
        face *= v["front"]
    height = v["lift"][p]
    width = (.058+.021*go)*f.knob["mouth"]
    if inverted:
        height *= 1-.46*min(1.,max(0.,age-1))
    gap = height-y
    tube = (gap>width) & (gap<.344+.23*fan)
    dark = np.abs(gap-.175)<.027
    power = face*(.36+.37*go+.23*fan)
    paint(rgb,u,c["brass"],tube*(~dark)*power)
    paint(rgb,u,c["eye"],(np.abs(gap)<width)*face*(.72+.36*voice[p]))
    paint(rgb,u,c["gold"],(np.abs(gap-width)<.019)*face)
    if inverted:
        # The returning lung descends from above. Keep visible darkness
        # between the opposed mouths as they close in on the bass.
        ceiling = np.maximum(height+.17,1-.41*v["lift"][(p+4)%12])
        paint(rgb,u,c["iron"],(y>ceiling+.095)*power)
        paint(rgb,u,c["gold"],(np.abs(y-ceiling)<width*.86)*power)
    # The snare snaps the roof shutters open. The first impact fuses
    # the shutters into a single slab before it breaks into black slots.
    roof,r = v["roof"],v["r"]
    shutters = np.cos(r*(7.85+3.14*bank)+v["register"]*1.57+1.7*v["edge"])>.34
    clang = np.clip((.29-np.abs(np.abs(r)-min(1.,1.8*j)))*14,0,1)*max(0.,1.2-j)
    slab = max(0.,min(1.,(2.65-age)*1.1))
    paint(rgb,roof,c["brass"],(v["lintel"] | (v["edge"] & (fan>.2)))*shutters*(.08+.61*go+.29*fan))
    paint(rgb,roof,c["gold"],clang*(.22+.72*go)*(v["lintel"] | (shutters & v["edge"])))
    paint(rgb,roof,c["gold"],(v["lintel"] | v["edge"])*slab)
    paint(rgb,roof,c["eye"],(~shutters)*v["lintel"]*fan*.76)
    high,grille,ends = v["high"],v["grille"],v["ends"]
    valves = (v["right"]==bool(v["register"]%2)) ^ high
    paint(rgb,ends,c["iron"],(~grille)*valves*(high | (go>.64))*(.33+.62*low)*go)
    paint(rgb,ends,c["eye"],grille*np.where(high,e.crack,e.thump)*go)
    paint(rgb,ends,c["gold"],high*(~grille)*max(slab,.44*fan))
    rgb *= s.light*(1-.82*build**2)*(1-.17*h.shine)
    # The tongue is brightest the instant it speaks. Then it falls back
    # through the pipe and dies in the ash.
    age_note = v["sung"][p]
    tongue = np.clip((.18-np.abs(gap-age_note*.85))*19,0,1)*np.clip(1.2-age_note,0,1)
    paint(rgb,u,c["fire"],tongue*face*s.hero_light)
    paint(rgb,u,c["gold"],(gap>width)*(gap<.55)*voice[p]*face*.82*s.hero_light)
    rgb *= min(1.,.28+3.6*f.energy)
