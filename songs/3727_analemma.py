"""A year's worth of noon suns on a single blue photographic plate.
A voice opens the shutter. Each new sun leaves a gold impression, down
one shoulder, across the waist and round the other loop. When the drums
arrive the pictures run together and the sun flies free. At midwinter
it hangs still. Later a blue negative catches up and the two trade paths."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "HALCYON + ON + ON", "artist": "Orbital", "bpm": 126.98, "seconds": 567}
SWATCHES = {"sky": "#217dff", "negative": "#183abc", "noon": "#ff900b",
            "haze": "#a0ddff", "sun": "#fff1b0"}
KNOBS = {"exposure": Knob(1.,.3,1.6), "year": Knob(1.,.4,2.3)}
PADS = {"shutter": Pad("fire","sun"), "winter": Pad("hold","sky")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    # The centre of the eight is empty air. Both posts carry the
    # same instant there, handing the sun across with a dissolve.
    scale = np.maximum(.1,np.maximum(abs(x),abs(y)))
    u,v = x/scale,y/scale
    across = cube.rails & (abs(z)<1.) & (abs(x)>1.)
    i = np.flatnonzero(~across & (z>0))
    upper = v>-.19
    # Noon at 0, descending crossover at 1.095, winter at 2.
    post = np.where((u>0)==upper,1-v*.5,3+v*.5)
    edge = np.where(v>0, u*.5, 2+u*.5)
    loop = np.where(abs(v)>=abs(u),edge,post)[i]%4
    outer = abs(z[i])>1.18
    emulsion = (loop*13+.07*outer)%1
    return dict(score=Score(), voice=Hero("voice",310,950), face=i, loop=loop,
                cell=np.floor(loop*13).astype(int)%52, grain=abs(emulsion-.5),
                outer=outer, diagonal=cube.diagonals[i],
                side=np.flatnonzero(across), depth=.5-.5*z[across], top=y[across]>0,
                origin=0, age=0., phase=0., year=0., kick=9., snap=9., sound=9.,
                film=np.zeros(52,np.float32), pitch=.5, weight=0., act=0, print_at=-1.)


def paint(rgb,i,c,w):
    j = np.flatnonzero(w>.005)
    if j.size:
        rgb[i[j]] += c*w[j,None].astype(np.float32)


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(voice=Hero("voice",310,950), origin=0, age=0., phase=0., year=0.,
                 kick=9., snap=9., sound=9., pitch=.5, weight=0., act=0, print_at=-1.)
        a["film"].fill(0)
    h = a["voice"]
    s = a["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    a["age"] += db
    a["sound"] += db
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+db
    a["snap"] = 0. if e.snap else a["snap"]+db
    if s.drop:
        a.update(origin=e.beats,phase=0.,act=s.drops)
        if f.track and f.track.phrase:
            ph = f.track.phrases
            a["act"] = sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                           for j,p in enumerate(ph) if p.time <= (f.track.elapsed or 0)+.1) or s.drops
        a["film"].fill(1.)
    n = e.beats-a["origin"]
    act = a["act"]
    scene = (s.scene+max(0,act-1))%4
    reverse = n//16%2
    half = n//8%2
    first = np.clip((12-s.since)/3,0,1)
    go = max(s.drive,first)
    a["weight"] += (go-a["weight"])*(1-np.exp(-db/.8))
    flow = max(a["weight"],first)
    moving = act>0 and flow>.32
    manual = f.pad["shutter"].pressed
    if h.note or manual or (h.on and abs(h.pitch-a["pitch"])>.17 and a["sound"]>.36):
        a.update(sound=0.,pitch=h.pitch)
        if not moving:
            a["year"] += .5/52
    speed = f.knob["year"]
    a["year"] += db*speed/196
    # One held breath at the winter solstice. The slide out of it is
    # deliberately slow. The later drops turn the plate over.
    a["phase"] += db*speed/(16 if scene in (0,2) else 12)
    p = a["phase"]%1
    if p<.47:
        sun = 1-np.cos(p*np.pi/.47)
    elif p<.54:
        sun = 2.
    else:
        sun = 3-np.cos((p-.54)*np.pi/.46)
    if moving:
        if act==2 or scene==3:
            sun = 4-sun
        if act>=3 and scene==2:
            sun = (sun+2)%4
    else:
        sun = (int(a["year"]*52)%52+.5)/13
    if f.pad["winter"].held:
        sun = 2.
    a["film"] *= np.exp(-db/(88 if moving else 146))
    cell = int(sun*13)%52
    a["film"][cell] = 1.
    if a["sound"]==0.:
        a["print_at"] = sun
    shot = np.exp(-a["sound"]/.74)
    kick = np.exp(-a["kick"]/.48)
    snap = np.exp(-a["snap"]/.4)
    gain = min(1.,.24+3.7*f.energy)
    build = np.clip(s.togo/9,0,1)
    light = gain*s.light*(.22+.78*build)*(1+.32*first)
    star = gain*s.hero_light*(.53+.47*build)
    bass = e.rumble
    i,u = a["face"],a["loop"]
    outer = a["outer"]
    grain = a["grain"]
    # A sparse powder-blue registration line. A deeper copy comes
    # through the back of the plate as the bass pushes it out of register.
    gap = abs((u-sun+2)%4-2)
    rail = (grain<.115+.05*bass)&outer&~a["diagonal"]&(gap>.28)
    latitude = np.cos(np.pi*(u-.25*a["age"])*2)
    frame = (.32+.19*flow+.28*latitude)*(1-.57*shot)
    seen = a["film"][a["cell"]]
    # The fresh trail replaces the guide marks on the outward strip,
    # where the crowd can see it even at a shallow angle.
    printed = (seen>.87)&((a["cell"]%2==0)|(first>.2))
    paint(rgb,i,c["sky"],rail*~printed*frame*light)
    behind = abs(np.sin(np.pi*(u*2+.32*bass+.2*a["age"])))<.38
    paint(rgb,i,c["negative"],behind*~outer*light*(.22+.46*bass)*flow*(latitude<-.42))
    # The weekly prints form the eight over the course of the long intro.
    disc = (grain<.14+.05*kick)&~a["diagonal"]&(~outer|printed)&(gap>.26)
    expose = f.knob["exposure"]*light*(.39+.21*flow+.10*kick+.17*first)
    paint(rgb,i,c["noon"],disc*seen*expose)
    # The kick sends a double exposure out from the bottom of the plate.
    # A snare peels the top edge back. After sixteen beats they trade.
    distance = abs(u-2)
    if reverse:
        distance = 2-distance
    drum = abs(distance-.1-1.55*a["kick"])<.12+.036*bass
    curl = abs(2-distance-.09-1.7*a["snap"])<.093+.04*snap
    paint(rgb,i,c["sky"],drum*go*light*(.37+.61*kick)*max(0.,1-a["kick"]*.85))
    paint(rgb,i,c["sky"],curl*go*light*(.45+.38*snap)*max(0.,1-a["snap"]))
    j = a["side"]
    d = a["depth"]
    echo = abs(d-.75*bass-.08)<.055+.083*bass
    select = a["top"]==bool(half)
    paint(rgb,j,c["sky"],echo*go*light*(.36+.46*select))
    air = max(0.,1-abs(f.audio.beat-.5)*5)*e.air
    paint(rgb,j,c["sun"],(~select)*((d*5)%1<.22)*air*light)
    # The negative comes alive after the first lap, moving over the old
    # image. A second sun rises in the lower loop on the last chorus.
    if first>0:
        rays = a["diagonal"]&(np.cos(u*np.pi+sun*np.pi)>.0)
        paint(rgb,i,c["noon"],rays*first*light*.64)
    if moving:
        twin = ((4-sun) if scene==1 else (sun+2) if scene==2 else (2-sun) if scene==3 else (sun-.45))%4
        echo = abs((u-twin+2)%4-2)
        paint(rgb,i,c["sky"],(echo<.16+.08*bass)*flow*light*.64*(gap>.35))
        if act>=2:
            paint(rgb,i,c["sun"],(echo<.065)*light*.79)
    # The voice opens a halo. Each syllable leaves a new rim at the
    # instant of exposure while the sun continues underneath it.
    haze = np.clip(1-gap/(.19+.18*h.level+.095*a["pitch"]),0,1)
    paint(rgb,i,c["haze"],haze*star*(.29+.61*h.level)*(gap>.15))
    if shot>.025 and a["print_at"]>=0:
        rim = abs(abs((u-a["print_at"]+2)%4-2)-.13-.29*a["sound"])<.042
        paint(rgb,i,c["noon"],rim*star*shot*.82)
    paint(rgb,i,c["noon"],(gap<.137+.051*h.level)*star*.91)
    paint(rgb,i,c["sun"],(gap<.051+.035*shot)*star*.93)
