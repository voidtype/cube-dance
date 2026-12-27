"""A fern exposed on sun paper. Paired black leaves get smaller and closer towards
the curled tips, each syllable picking out one more pair in gold. Bass swells the
leaves and a snare shakes pollen across the glass. At the drop the paper plunges
into the bath. Glare runs off, revealing a white fern on Prussian blue. The next
rinse runs from both ends and the two tips unfurl in opposite directions."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Blinding - Hybrid Minds Remix", "artist": "Jakwob", "bpm": 174., "seconds": 313}
SWATCHES = {"paper": "#d2e986", "sun": "#ffae0e", "print": "#0963ff",
            "deep": "#042497", "milk": "#ecfffc"}
KNOBS = {"fronds": Knob(1., .65, 1.28), "sway": Knob(1., 0., 2.1)}
PADS = {"rinse": Pad("fire","print"), "negative": Pad("toggle","paper")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype('f').T
    # Two stems rooted in the front feet curl over towards one another on
    # the lintel. Offset each row of LEDs to rake the pinnae towards the tip.
    top = cube.rails & (y>0)
    bottom = cube.rails & (y<0)
    frond = np.flatnonzero((z>.74) & ~bottom)
    root = np.flatnonzero(bottom & (z>-.35))
    rear = np.flatnonzero((cube.posts & (z<0)) | (top & (z<.74)))
    length = np.where(top,2. + 1-abs(x),1+y)[frond]
    lane = np.where(top,abs(y),abs(x))[frond]-.885
    return dict(score=Score(), hero=Hero("voice",395,870), x=x,y=y,z=z,leaf=frond,
                root=root,rear=rear,side=np.sign(x[frond]),length=length,
                rake=lane*.73+.23*(z[frond]-.88),outside=lane>0,
                grain=cube.rng.random(cube.n).astype('f'),diag=cube.diagonals,
                start=0,time=0.,note=9.,height=.8,call=1,wind=0.,bass=0.,
                kick=9.,snap=9.,rinse=99.,wet=0.,batch=0,exposure=0.)


def dye(rgb,i,power,colour):
    on = np.flatnonzero(power>.012)
    if on.size:
        rgb[i[on]] += power[on,None]*colour


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",395,870),start=0,time=0.,note=9.,call=1,
                  wind=0.,bass=0.,kick=9.,snap=9.,rinse=99.,wet=0.,batch=0,exposure=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop or f.pad["rinse"].pressed:
        st.update(rinse=0.,batch=st["batch"]+1,start=e.beats,wet=1.,exposure=0.)
        if s.drop and f.track and f.track.phrase and f.track.elapsed is not None:
            st["batch"] = max(1,sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                                    for k,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed))
    else:
        st["rinse"] += dt
    n = e.beats-st["start"]
    age = st["rinse"]
    opening = min(1.,max(0.,(10-age)/2))
    st["time"] += dt
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    if e.snap:
        st["wind"] += .21*(-1 if n//8%2 else 1)
    st["wind"] *= np.exp(-dt/.83)
    st["note"] += dt
    if h.note or (h.on and st["note"]>.42 and abs(.29+2.44*h.pitch-st["height"])>.46):
        st.update(note=0.,height=.29+2.44*h.pitch,call=-st["call"])
    voice = max(h.level,np.exp(-st["note"]/.58))
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.14))
    bass = min(1.,st["bass"])
    # Keep the hard first verse in sunlight until the chorus. When the
    # bridge takes the low end away, hang a fresh sheet on the glass.
    if age>18 and s.calm>6:
        st["wet"] *= np.exp(-dt/3)
    st["exposure"] = min(1.,st["exposure"]+dt/64.)
    wet = st["wet"] if not f.pad["negative"].active else 1-st["wet"]
    go = max(opening,s.drive)
    split = st["batch"]>=2
    t = st["time"]
    dry = c["paper"]+(c["sun"]-c["paper"])*(.82*st["exposure"])
    ink = dry*(1-wet)+c["print"]*wet
    sun = c["sun"]*(1-wet)+c["milk"]*wet

    # Broad beat in the developing tray. Every kick sloshes a curved
    # meniscus from the centre to the two feet. Bass opens the blue pools.
    i = st["root"]
    x,z = st["x"][i],st["z"][i]
    d = abs(x)+.71*(1-z)
    if n//16%2:
        d = abs(d-.96)
    k = st["kick"]
    pool = abs(d-.77-.23*np.sin(t*.61+x))<.11+.29*bass
    dye(rgb,i,pool*(.22+.42*go),c["deep"] if wet>.5 else dry)
    if k<1.4:
        spill = d-1.7*k
        dye(rgb,i,(abs(spill)<.29)*(.36+.41*go)*min(1.,(1.4-k)*3),ink)
        dye(rgb,i,(abs(spill)<.066)*go*.75,c["milk"])
    # The upper sheet in the bath catches a thin reflection of each wave.
    i = st["rear"]
    u = st["y"][i]+.48*st["z"][i]-.32*st["x"][i]
    ripple = np.sin(u*5.4+t*.73+2.8*bass)
    dye(rgb,i,((ripple>.93) & (st["x"][i]*st["call"]>0))*(.13+.21*go)*(.38+.62*go),ink)
    j = st["snap"]
    if j<1.25:
        shake = abs(st["x"][i]+1.23-2.2*j)<.32
        dye(rgb,i,shake*(st["y"][i]>.78)*(.21+.42*go),sun)

    # A real negative. Distance along the stem is quadratic, so the curled
    # end has twice as many leaves per metre. A dark channel separates rows.
    i = st["leaf"]
    side,L = st["side"],st["length"]
    sway = (.08+.08*go)*np.sin(t*(.29+.12*go)+L*2.1+side*1.4)
    bend = f.knob["sway"]*(sway*L*.44+st["wind"]*side)
    u = L + bend
    if split and n//8%2:
        u = np.where(side<0,3-u,u)
    unroll = min(1.,st["time"]/20)
    tip = 1.03+.96*unroll+.41*bass+.25*voice+.4*opening
    tip += side*.23*np.sin(t*.38)
    if s.scene%3==1:
        tip += .28*side
    along = (1.36*u+.265*u*u)+st["rake"]
    gap = abs(along-np.rint(along))
    width = (.13+.054*bass+.019*go-.024*L+.035*st["outside"])*f.knob["fronds"]
    leaf = (gap<width)&(L<tip)
    margin = (gap>width+.162)
    # The rinse starts at the two feet, then drains out of the glaze.
    # In the second bath two fronts meet halfway up each stem.
    distance = np.minimum(L,3-L)*1.7 if split else L
    edge = distance-age*1.57
    developed = wet*np.clip(.65-3.4*edge,0,1)
    shine = (.35+.26*st["exposure"]+.14*go)*(.76+.24*st["outside"])
    paper = (L<tip+.12)&margin
    dry_side = .64+.36*(side==st["call"])
    dye(rgb,i,paper*shine*dry_side*(1-developed),dry)
    dye(rgb,i,paper*developed*(.45+.43*go)*(.08+.92*st["outside"]),c["print"])
    dye(rgb,i,leaf*developed*(.50+.20*opening+.12*bass),c["milk"])
    if age<2.4:
        dye(rgb,i,(abs(edge)<.26)*.95,c["milk"])
    if opening:
        dye(rgb,i,st["diag"][i]*opening*.73,c["print"])
    # The dry cutout throws gold dust from one curled tip on each backbeat.
    if j<1.4:
        pollen = abs(L-(2.92-1.26*j))<.38
        dye(rgb,i,pollen*(st["grain"][i]>.42)*(.34+.42*go)*(1-.6*j),sun)
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    # A single pair of lit leaves sings through the silhouette, stepping
    # to the pitch of the voice and alternating stems at every onset.
    near = abs(L-st["height"]-.085*min(1.,st["note"]))
    answered = np.where(side==st["call"],1.,.24+.38*go)
    selected = (near<.24+.15*voice)&(gap<width+.05)
    dye(rgb,i,selected*answered*(.48+.55*voice)*s.hero_light,sun)
    dye(rgb,i,(abs(L-tip)<.074)*(.42+.44*voice)*s.hero_light,c["milk"])
    rgb *= .24+.76*min(1.,3.4*f.energy)
