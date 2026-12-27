"""Crazy. A bottle-green upright with red felt under the keys. Each
syllable pulls an ivory off the keyboard and hangs it at the singer's pitch.
The bass pedals keep working in the empty case. On the drop the keyboard
breaks loose, turning the corners, folding into duets, stretching and
doubling back. In the quiet it tries to fit into the case again."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Crazy - Nôze Remix Extended Club Version","artist":"Ornette, Nôze","bpm":118.0,"seconds":359}
SWATCHES = {"case":"#008361", "enamel":"#00efbc", "felt":"#f31225", "ivory":"#ffedc3"}
KNOBS = {"octave": Knob(1.,.66,1.42), "swing":Knob(1.,.15,1.9)}
PADS = {"gliss":Pad("fire","ivory"), "duet":Pad("toggle","felt")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    depth = cube.rails & (abs(z)<abs(x))
    face = (z>0)&~depth
    # Distance in edges from the middle of the keybed, positive up the right.
    big = np.maximum(abs(x),abs(y))
    a,b = x/big,y/big
    p = np.where(abs(a)>abs(b),np.sign(a)*(1+.5*b),np.where(b<0,.5*a,2-.5*a))
    i = np.flatnonzero(face)
    j = np.flatnonzero(depth)
    back = np.flatnonzero(cube.posts & (z<0))
    return dict(score=Score(),hero=Hero("voice",312,880),p=p[i],i=i,
                rim=big[i]>.918, depth=j, z=z[j], high=y[j]>0, side=np.sign(x[j]),
                back=back, y=y[back], sign=np.sign(x[back]),spin=0.,base=0,
                note=9.,pitch=.5, count=0, keys=[], kick=9., snare=9., gliss=99.,
                free=0.,point=0.,hand=1)


def ink(rgb, i, tone, power):
    lit = np.flatnonzero(power>.012)
    rgb[i[lit]] += tone*power[lit,None]


def wrap(x):
    return x-4*np.rint(x*.25)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",312,880),spin=0.,base=0,note=9.,count=0,
                  keys=[], kick=9.,snare=9.,gliss=99.,free=0.,point=0.,hand=1)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    for name in ("kick","snare","gliss","note"):
        st[name] += dt
    if s.drop:
        st.update(base=e.beats,free=1.,point=0.,spin=0.,gliss=0.,keys=[])
    n = e.beats-st["base"]
    act = s.scene%6
    repeat = s.scene//6
    eight = n//8%2
    backbeat = n//16%2
    charge = np.clip((11-s.since)/3,0,1)
    go = max(s.drive,charge)
    loose = (s.drops>0 and s.calm<5 and s.storm>.38) or s.drop
    st["free"] += (float(loose)-st["free"])*(1-np.exp(-dt/1.2))
    free = st["free"]
    if f.pad["gliss"].pressed:
        st["gliss"]=0.
    if e.kick or s.drop:
        st.update(kick=0.,hand=-st["hand"])
    if e.snap:
        st["snare"]=0.
    k, clap = st["kick"], st["snare"]
    low = min(1.,e.rumble*.57+.61*f.audio.bass)
    t = n+f.audio.beat
    way = (-1 if repeat%2 else 1)*(-1 if f.reverse else 1)
    st["spin"] += dt*(.28+.29*go)*way*f.knob["swing"]
    spin = st["spin"]
    swing = np.sin(spin)
    # The piano first leaves the floor in a single piece. Each subsequent
    # eight bars uses a different way of making two hands share a keyboard.
    span = (1.02+.18*go+.24*free+.20*charge)*f.knob["octave"]
    centre,split,scale = .0,False,1.
    if free>.015:
        if act==0:
            centre = way*min(1.,s.since/3.)**.77*2 if s.since<3 else 2+1.18*np.sin(spin*.53)
            split = backbeat==1
        elif act==1:
            centre,split = .98+.52*swing,True
        elif act==2:
            centre,scale = (2 if backbeat else 0)+.27*swing, .77+.66*low
        elif act==3:
            centre,split = 1+way*.53*np.sin(np.pi*t/4),True
            scale = .78+.26*h.level
        elif act==4:
            centre = (-1 if eight else 1)*(.8+.26*swing)
            scale = 1.2-.39*e.thump
        else:
            centre = (2 if backbeat else 0)+.8*swing
            split = eight==1
        if repeat%3==1:
            centre += 1.
        if repeat%3==2:
            centre = -centre+.5
    # Keep a continuous hinge across changes of act, including the seam at 2.
    target = centre*free+.105*swing+.11*st["hand"]*e.thump*go
    st["point"] += wrap(target-st["point"])*(1-np.exp(-dt/.28))
    at = st["point"]
    split = bool(split)^f.pad["duet"].active
    span *= scale*(.67 if split else 1.)
    # A note steals one of ten keys. The empty socket stays red for the
    # whole flight. Pitch determines both the missing key and where it hangs.
    if h.note or (h.on and st["note"]>.24 and abs(h.pitch-st["pitch"])>.15) or s.drop:
        st.update(note=0.,pitch=h.pitch,count=st["count"]+1)
        sign = 1 if (st["count"]+eight)%2 else -1
        slot = min(9,int(10*h.pitch))
        src = at+(slot-4.5)*span/10
        dest = sign*(.64+.75*h.pitch)
        if abs(wrap(dest-src))<.48:
            dest = -dest
        st["keys"] = st["keys"][-3:]+[[src,wrap(dest-src),0.,slot]]
    # Green lacquer lies under the ten slabs of ivory. Black accidentals
    # take bites out of the inner chord in groups of two and three.
    i,p = st["i"],st["p"]
    velocity = max(h.level,np.exp(-st["note"]/.42))
    missing = np.zeros(10,np.float32)
    for key in st["keys"]:
        key[2] += dt
        missing[key[3]] = min(1.,max(0.,(2.35-key[2])*1.5))
    st["keys"] = [key for key in st["keys"] if key[2]<2.35]
    under = np.zeros_like(p)
    white = np.zeros_like(p)
    red = np.zeros_like(p)
    for copy in range(1+int(split)):
        q = wrap(p-at-2*copy)*(-1 if copy else 1)
        if act==3 and loose:
            q = q+.048*np.sin(10*q+spin*3)
        u = (q/span+.5)*10
        ix = np.clip(u.astype(int),0,9)
        frac = u-np.floor(u)
        sharp = ((ix%7!=2)&(ix%7!=6)) & ~st["rim"] & (frac>.62)
        inside = (u>=0)&(u<10)
        cap = inside & (frac<.72) & ~sharp
        gap = missing[ix]
        finger = abs(ix-(n*3+2*eight)%10)<1.1
        weight = .14+.15*go+.13*charge+.32*finger*e.thump
        under = np.maximum(under,inside*(frac<.77)*(.68+.48*low))
        white = np.maximum(white,cap*(1-gap)*weight*(.96 if not copy else .68))
        red = np.maximum(red,cap*gap*(.84+.32*velocity))
    ink(rgb,i,c["case"],under*(1-.83*red))
    ink(rgb,i,c["ivory"],white)
    ink(rgb,i,c["felt"],red)
    # A glissando splits outwards from middle C at the drop, leaving two
    # red ribbons running behind the hands. The snare answers from the lid.
    g = st["gliss"]
    if g<3:
        lag = min(2.,g*.97)-abs(wrap(p))
        ink(rgb,i,c["felt"],(lag>0)*(lag<.51)*np.clip(3-g,0,1))
        ink(rgb,i,c["ivory"],(abs(lag)<.114)*np.clip(3-g,0,1))
    lid = abs(wrap(p-2))
    edge = abs(lid-.15-.98*clap)
    ink(rgb,i,c["enamel"],(edge<.155)*(clap<1.)*go*.83)
    ink(rgb,i,c["ivory"],(edge<.055)*(clap<.84)*go*.88)
    # Bass rocks the two pedals in opposition. Each kick drives the red
    # hammers from the back out to the keys. Offbeat hats catch the hinges.
    j,z = st["depth"],st["z"]
    high,side = st["high"],st["side"]
    foot = side==st["hand"]
    toe = .51-.73*low*foot-.22*e.thump
    ink(rgb,j,c["enamel"],(~high)*(abs(z-toe)<.19+.17*low)*(.41+.56*go))
    pulse = abs(z+.77-min(1.,k*1.8)*1.6)
    ink(rgb,j,c["felt"],(pulse<.265)*(k<.79)*(foot|high)*go)
    hat = np.clip(1-abs(f.audio.beat-.52)*5,0,1)*min(1.,3*e.air)
    ink(rgb,j,c["ivory"],high*(abs(z-.32*side)<.18)*hat*go)
    j,y = st["back"],st["y"]
    end = st["sign"]*swing*.49
    ink(rgb,j,c["case"],(abs(y-end)<.125+.20*low)*go)
    ink(rgb,j,c["felt"],(abs(y+end)<.14)*max(charge,.64*e.crack)*go)
    rgb *= s.light*(.13+.87*np.clip(s.togo/9,0,1))*(.88+.23*charge)
    # Detached keys turn end over end. A little black border keeps each
    # key readable even as it crosses the keyboard or a lit corner.
    for src,dist,age,slot in st["keys"]:
        travel = min(1.,age/.62)
        pos = src+dist*(1-(1-travel)**2)+.052*np.sin(age*6+slot)
        d = abs(wrap(p-pos))
        width = .047+.051*abs(np.cos(5*age))
        glow = min(1.,max(0.,(2.35-age)/1.4))*(.75+.4*velocity)*s.hero_light
        rgb[i[d<width+.047]] *= 1-.9*min(1.,glow)
        rgb[i[(d<width+.02)&(d>=width)]] += c["enamel"]*glow
        rgb[i[d<width]] += c["ivory"]*(glow*1.25)
    rgb *= min(1.,.13+3.6*f.energy)
