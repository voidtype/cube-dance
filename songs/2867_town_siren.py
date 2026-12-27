"""A hand-cranked siren above the town. Each call pulls the white handle and the iron
rotor gathers speed. Light slashes down the posts through red slots. At full howl they
fuse into one solid hoop which dives to the floor. A searchlight swings up from below.
On later warnings the hoop splits, rebounds and pitches forward over the crowd."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Siren", "artist": "Sub Focus", "bpm": 174.0, "seconds": 255}
SWATCHES = {"rotor": "#fa0714", "iron": "#a00210", "lip": "#ff3d26", "beam": "#ffe1df"}
KNOBS = {"gear": Knob(1., .35, 1.8), "focus": Knob(1., .45, 1.85)}
PADS = {"howl": Pad("fire","rotor"), "twin beams": Pad("toggle","beam")}


def setup(cube):
    x,y,z = p = (cube.xyz/1.3).astype(np.float32).T
    axis = np.abs(p).argmin(axis=0)
    # The beam pivots just below the frame, so an equal turn covers much
    # more of the roof than it does near the lamp at the foot of a post.
    bearing = np.arctan2(x,1.29+y)
    face = (z>.78)
    top = (axis!=1)&(y>0)
    bottom = (axis!=1)&(y<0)
    rail = np.where(axis==0,x,z)
    angle = np.arctan2(y,z)/np.pi
    return dict(hero=Hero("lead",340,550), score=Score(), x=x,y=y,z=z, rail=rail,
                top=top, bottom=bottom, post=axis==1, face=face, bearing=bearing,
                angle=angle, ribs=cube.diagonals, depth=np.where(face,1.,.52).astype(np.float32),
                spin=0., speed=0., handle=0., impulse=0., age=9., lamp=0.,
                call=0, pitch=.5, kick=9., snap=9., start=0, low=0., blast=99.)


def slots(x,width):
    return np.clip(.5+32*(width-np.abs(x-np.rint(x))),0,1)


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",340,550), age=9.,kick=9.,snap=9.,blast=99.,start=0,
                 spin=0.,speed=0.,handle=0.,impulse=0.,call=0,low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop or f.pad["howl"].pressed:
        v.update(blast=0.,start=e.beats)
    else:
        v["blast"] += b
    t = v["blast"]
    n = e.beats-v["start"]
    act = (s.scene+max(0,s.drops-1))%4
    mirror = n//8%2
    cross = n//16%2
    v["age"] += b
    note = h.note or (h.on and v["age"]>.26 and abs(h.pitch-v["pitch"])>.155)
    if note:
        v.update(age=0.,pitch=h.pitch,call=v["call"]+1)
        v["impulse"] += .5
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    k,a = v["kick"],v["snap"]
    if e.kick:
        v["impulse"] += .25
    pull = v["impulse"]*(1-np.exp(-b/.23))
    v["impulse"] -= pull
    v["handle"] += pull
    roar = max(0.,min(1.,(10.-t)/2))
    go = max(s.drive,roar)
    low = min(1.,max(f.audio.bass,e.rumble))
    v["low"] += (low-v["low"])*(1-np.exp(-b/.12))
    low = v["low"]
    # The crank freewheels between calls. A higher pitch opens narrower ports.
    speed = .065+.18*go+.42*h.level*(.26+.74*h.pitch)+.23*e.lift
    v["speed"] += (speed-v["speed"])*(1-np.exp(-b/(.24 if speed>v["speed"] else 2.5)))
    v["spin"] += (b*v["speed"]+.16*pull)*f.knob["gear"]
    spin = v["spin"]
    x,y,z = v["x"],v["y"],v["z"]
    face,top,bottom,post = v["face"],v["top"],v["bottom"],v["post"]
    depth,u = v["depth"],v["rail"]
    # At first only the front drum is turning. Each eight adds a side,
    # then the opposite bank answers during the full break.
    wing = (z>-.72)&((x>0)==bool(mirror))
    banks = face | (wing & (n>=8) & (go>.38))
    if s.storm>.65 and s.drops:
        banks |= (x*y>0 if cross else x*y<0)
    voice = max(h.level,np.exp(-v["age"]/.47))
    # Slots across the drum. The snare opens the end caps, hats show
    # the cross braces. Each crank stroke yanks a bright grip across its axle.
    handle = .81*np.sin(np.pi*2*v["handle"])
    ports = slots((3+cross)*u+spin*np.sign(z),.174-.06*h.pitch)
    lid = top*ports*(.47+.44*go)*depth*banks
    grip = top*face*(np.abs(x-handle)<.108+.125*voice)
    slap = np.abs(np.abs(u)-min(1.,a*1.75))
    caps = top*(z>-.6)*(slap<.195)*max(0.,1.-a)*go
    # The kick drives two counterweights in from opposite ends of the base.
    weight = np.abs(u) if act!=2 else u*np.sign(z)
    strike = bottom*(z>-.6)*(np.abs(weight-(.9-k*1.5))<.26)*go*max(0.,1.-k)
    iron = bottom*banks*slots(u*(1.5+cross*.5)-spin*.45,.06+.14*low)*(.28+.65*low)*go
    # Light from a turning cylinder falls down both front posts. Reverse
    # one bank, then mesh them like gears. Bass controls the dark interval.
    phase = v["angle"]*(4+act%2)
    if cross:
        phase = phase*np.sign(x)
    if act==3:
        phase = np.abs(phase)
    rotor = phase+spin+(.5*mirror+.23*low)*np.sign(x)
    slats = slots(rotor,.13+.119*low-.068*h.pitch)
    opening = post*banks*slats*depth*(.48+.53*go)
    seam = post*banks*slots(rotor+.11,.04)*depth*voice
    # At the drop the rotor locks into a red ring. It hits the floor,
    # bounces back on the note and later splits into two opposing hoops.
    if roar:
        if t<3:
            lid *= .22
            iron *= .18
        p = min(1.,t/1.85)
        height = 1.-2.*p*p
        if t>1.85:
            height = -np.cos((t-1.85)*np.pi/2.6)
        tilt = (0. if s.drops<3 else .37*np.sin(np.pi*t*.5))
        dist = y-height-tilt*z
        if s.drops%2==0:
            dist = np.abs(y)-abs(height)-tilt*x
        band = np.abs(dist)<.21+.07*low
        ring = band*(.63+.37*depth)*roar
        opening *= 1.-.8*roar
        lid *= 1.-.62*roar
        rgb += c["rotor"]*ring[:,None]
        rgb += c["lip"]*(ring*(np.abs(dist)<.061)*.45)[:,None]
    rgb += c["iron"]*iron[:,None]
    rgb += c["rotor"]*(lid+opening)[:,None]
    rgb += c["lip"]*(strike+caps+.73*seam+.55*e.air*v["ribs"]*go*(x*y*(1-2*mirror)>0)*face)[:,None]
    dim = min(1.,.2+.1*max(0.,s.togo))
    rgb *= s.light*dim
    # Each note moves the lamp to a pitch stop. The light lingers on a
    # sustained call, swinging while the wail bends. The snare kicks it back.
    sign = 1-2*((v["call"]+mirror)%2)
    target = sign*(.19+.92*v["pitch"]+.14*e.crack)
    v["lamp"] += (target-v["lamp"])*(1-np.exp(-b/.095))
    turn = v["lamp"] if not roar else 1.26*np.cos(1.58*t)
    diff = np.abs(v["bearing"]-turn)
    if roar or f.pad["twin beams"].active or (act==2 and go>.5):
        diff = np.minimum(diff,np.abs(v["bearing"]+turn))
    cone = np.clip((.125*f.knob["focus"]-diff)*40,0,1)*face*(~bottom)
    beam = cone*(.32+.52*voice+.14*roar)
    light = np.maximum(beam,grip*(.37+.54*voice))
    rgb *= (1.-.76*light)[:,None]
    rgb += c["beam"]*(light*s.hero_light*dim)[:,None]
    rgb *= min(1.,.21+3*f.energy)
