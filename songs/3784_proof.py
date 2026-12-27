"""Fact. A water proof of 9 + 16 = 25 on a wire frame. The two little
graduated tanks fold over the front shoulders. Bar by bar they tip until
their contents fall into one big square, exactly to the rim. The two
colours stay separate, so the join shows the sum. Later the whole proof
rolls onto its side, runs upside down, then rocks end to end.
The bass moves the join, kicks slap the water up the walls, claps throw
off the lids and the pitched pip strikes a mark on the glass."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Fact", "artist": "Stefano Noferini", "bpm": 127.0, "seconds": 411}
SWATCHES = {"nine": "#142aff", "sixteen": "#ff0b04", "glass": "#d6eaff", "rim": "#ffccc3"}
KNOBS = {"tilt": Knob(1.,0.,1.8), "slosh": Knob(1.,.15,1.65)}
PADS = {"pour": Pad("fire","sixteen"), "exchange": Pad("toggle","nine")}


def setup(cube):
    x,y,z = cube.xyz.T
    # Equal length coordinates around the glass. Zero is bottom centre.
    r = np.maximum(abs(x),abs(y))
    u,v = x/r.clip(.01),y/r.clip(.01)
    perimeter = np.where(abs(y)>abs(x),np.where(y<0,u,4-u),np.where(x>0,2+v,6-v))
    i = np.flatnonzero(z>.95)
    # The little tanks run from the roof centre, round the bend and
    # down to mid-post. Each has a return down the side of the cube.
    j = np.flatnonzero((y>0)&(z>-.89)&((z>.95)|(y>.96)))
    along = np.where(z[j]<.95, 1+(1-z[j])/2, abs(perimeter[j]-4))
    depth = np.flatnonzero(cube.rails & (abs(z)<.99))
    return dict(score=Score(), h=Hero("lead",310,700), i=i, p=(perimeter[i]/8).astype(np.float32),
                j=j, left=x[j]<0, along=along.astype(np.float32), side=z[j]<.95,
                depth=depth, d=z[depth], high=y[depth]>0, right=x[depth]>0,
                t=0., roll=0., kick=9., slap=9., tap=9., pour=99., zero=0, turn=0, step=0,
                amount=.0, origin=.0, pivot=1, pitch=.5, wave=0., low=0., dot=.25)


def add(rgb,i,tone,v):
    k = np.flatnonzero(v>.008)
    rgb[i[k]] += v[k,None]*tone


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(kick=9.,slap=9.,tap=9.,pour=99.,t=0.,zero=0,turn=0,amount=0.,
                  roll=0.,wave=0.,low=0.,step=0,h=Hero("lead",310,700))
    h = st["h"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["t"] += b
    if s.drop or f.pad["pour"].pressed:
        st.update(pour=0.,zero=e.beats,origin=st["amount"],turn=s.drops)
        if f.track and f.track.phrase:
            st["turn"] = sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                             for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    else:
        st["pour"] += b
    t,age,n = st["t"],st["pour"],e.beats-st["zero"]
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["slap"] = 0. if e.snap else st["slap"]+b
    if e.snap:
        st["pivot"] *= -1
    k,clap = st["kick"],st["slap"]
    big = max(0.,min(1.,(10-age)/2))
    power = max(big,s.drive)
    mirror = n//8%2
    act = (s.scene+max(0,st["turn"]-1))%4
    beat = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    st["low"] += (min(1.,.65*e.rumble+.55*f.audio.bass)-st["low"])*(1-np.exp(-b/.14))
    low = st["low"]
    # On successive bars transfer a measure. A quiet passage rights both
    # jugs. At the drop the last measure pours in all at once.
    if age<1.25:
        st["amount"] = 1-(1-st["origin"])*(1-age/1.25)**2
    else:
        amount = (.17+.078*(n//4%8)) if not st["turn"] else (.27+.095*(n//4%8))
        if act in (1,3) and n//16%2:
            amount = 1.12-amount
        aim = 1. if age<9 else .12 if s.calm>4 else amount
        st["amount"] += (aim-st["amount"])*(1-np.exp(-b/.78))
    fill = st["amount"]
    # In the later proofs the entire scale rolls a quarter or a half turn.
    tip = (0.,.25,.5,-.25)[act] if st["turn"] and power>.3 else 0.
    if act==3 and mirror:
        tip = -tip
    st["roll"] += (tip-st["roll"])*(1-np.exp(-b/.72))
    pump = np.sin(np.pi*min(1.,k/.88))*np.exp(-k*1.8)
    tilt = (.012*(n//4%4-1.5)+.019*np.sin(t*1.57))*f.knob["tilt"]
    st["wave"] += ((low-.5)*.17*(1-2*mirror)-st["wave"])*(1-np.exp(-b/.21))
    seam = st["wave"]*f.knob["slosh"] + tilt + st["roll"]
    blue,red = (c["sixteen"],c["nine"]) if f.pad["exchange"].active else (c["nine"],c["sixteen"])
    # Small vessels. Dark cuts between large measures leave fixed points
    # against which the waterline can be read.
    j,u,left = st["j"],st["along"],st["left"]
    mark = np.where(left,9,16)*u*.5
    rest = 1-fill
    spill = .055*np.sin(6*u-2*t)*low + np.where(left,tilt,-tilt)*2
    line = rest + spill - u*.5
    fluid = (line>0)&(mark%1<.53)&(rest>.01)
    strength = np.where(st["side"],.16+.43*power,.47+.29*power)
    add(rgb,j,blue,fluid*left*strength)
    add(rgb,j,red,fluid*(~left)*strength)
    add(rgb,j,c["glass"],(abs(line)<.022)*strength*(rest>.01))
    # Filled from the bottom, split at the 9th graduation. The low drum
    # sends two crests up the outside of the columns, past the surface.
    i,p = st["i"],st["p"]
    q = (p-seam+.5)%1-.5
    reach = .5*fill
    surface = abs(q)-reach
    cuts = ((q+.5)*25)%1
    liquid = (surface<0)&(cuts<(.54+.29*big))
    cold = q < -.14*fill
    light = (.51+.27*power+.23*big)*(.84+.16*low)
    add(rgb,i,blue,liquid*cold*light)
    add(rgb,i,red,liquid*(~cold)*light)
    add(rgb,i,c["glass"],(abs(q+.14*fill)<.008+.013*low)*(.49+.43*low))
    crest = abs(surface-.19*pump*f.knob["slosh"])
    add(rgb,i,c["rim"],(crest<.014+.029*pump)*(.37+.63*power))
    # Each clap splits one column. The dark notch reflects off the
    # surface, leaving a sliver of glass on the moving edge.
    if clap<.72:
        crack = (q*st["pivot"]-.43+.47*clap)
        rgb[i[abs(crack)<.051]] *= .06
        add(rgb,i,c["glass"],(abs(crack+.053)<.011)*power*max(0.,1-1.38*clap))
    # The inverted jug is visible from the side too. Kick slugs run up
    # into it from below. A clap knocks the lids straight out towards us.
    j,d = st["depth"],st["d"]
    top = st["high"] ^ (st["turn"]==3)
    slug = (abs(d-.95+2.85*k)<.29)&(~top)
    cap = (abs(d+.90-3.4*clap)<.29)&top
    select = st["right"] == (st["pivot"]>0)
    add(rgb,j,red,slug*power*(.36+.59*select))
    add(rgb,j,blue,cap*power*(.53+.46*select))
    hat = max(0.,1-abs(beat-.51)*5)*min(1.,3*e.air)
    add(rgb,j,c["glass"],top*(abs(4*d-np.rint(4*d))<.13)*hat*.71)
    if big:
        # At the instant of inversion both streams race for the seam.
        cascade = abs(abs(q)-.5*max(0.,1-age/1.25)) < .085
        add(rgb,i,c["glass"],cascade*big*max(0.,1-age/1.45))
        add(rgb,j,blue,(~st["right"])*(abs(d)<.65)*big*.65)
        add(rgb,j,red,st["right"]*(abs(d)<.65)*big*.65)
    rgb *= s.light*(.12+.88*min(1.,max(0.,s.togo/8)))
    # Every distinct pitched pip rings a new graduation on the front.
    st["tap"] += b
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.15 and st["tap"]>.23):
        st.update(tap=0.,pitch=h.pitch,step=st["step"]+1)
        st["dot"] = (1 if st["step"]%2 else -1)*(.095+.32*h.pitch)
    age = st["tap"]
    gap = abs((p-st["dot"]-st["roll"]+.5)%1-.5)
    ring = np.maximum((gap<.037)*max(np.exp(-age/.42),h.level*.77),
                      (abs(gap-.16*age)<.014)*max(0.,.85-age))
    add(rgb,i,c["glass"],ring*s.hero_light*1.22)
    rgb *= min(1.,.16+3*f.energy)
