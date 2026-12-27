"""Mouth to Mouth. The two halves of the doorway share one breath at the
centre of the lintel. Red climbs from the left foot. A buzz parts the lips,
a grey rib swells and subsides. Each attempt puts more blood in the right.
The first cough throws the breath back. Then the two breathe in canon, fight
over one lungful, breathe in unison and finally exchange sides at full speed."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Mouth to Mouth", "artist": "Audion", "bpm": 125.0, "seconds": 774}
SWATCHES = {"brick":"#b00a05","blood":"#ff1508","ash":"#845f62",
            "salmon":"#ff584e","air":"#ffded3"}
KNOBS = {"lung":Knob(1,.55,1.35),"buzz":Knob(1,.45,1.7)}
PADS = {"cough":Pad("fire","salmon"),"exchange":Pad("toggle","blood")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    rib = cube.rails & (abs(x)>.77) & (abs(z)<.77)
    i = np.flatnonzero((z>.77)&~rib)
    j = np.flatnonzero(rib)
    # From either mouth to either foot, a little over half way round,
    # with a gap between the feet. Each surface of a post is a rib.
    a,b = abs(x[i]),y[i]
    d = np.where(a>abs(b), 2-b, np.where(b>0,a,4-a))*.25
    return dict(score=Score(), buzz=Hero("lead",291,565), i=i, d=d, right=x[i]>0,
                outside=z[i]>.94, lace=cube.diagonals[i], j=j, deep=z[j], upper=y[j]>0,
                half=x[j]>0, zero=0, act=0, age=99., kick=9., snap=9., t=0.,
                pitch=.5, note=9., chirp=0, pulse=0., low=0., side=1, step=-1,
                ratchet=0., compression=0.)


def put(rgb,i,col,value):
    on = np.flatnonzero(value>.02)
    if on.size:
        rgb[i[on]] += value[on,None]*col


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(buzz=Hero("lead",291,565), zero=0,act=0,age=99.,kick=9.,snap=9.,note=9.,
                  t=0.,pulse=0.,low=0.,step=-1,ratchet=0.,compression=0.,exhale=0.,recoil=0.)
    h = st["buzz"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        st.update(zero=e.beats,act=s.drops,ratchet=0.,compression=0.)
        if f.track and f.track.phrase:
            st["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    st["age"] = 0. if s.drop or f.pad["cough"].pressed else st["age"]+b
    st["t"] += b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    if e.snap:
        st["side"] *= -1
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.145))
    bass = st["low"]
    if getattr(f.audio,"beat_confidence",0.)>.4:
        phase = f.audio.beat%1.
        clock = e.beats-st["zero"]+phase
    else:
        phase = st["kick"]%1.
        clock = st["t"] if not st["act"] else s.since
    n = int(clock)
    eight,sixteen = n//8%2,n//16%2
    act,age = st["act"],st["age"]
    blow = min(1.,max(0.,(10-age)/2))
    go = max(blow,s.drive)
    recovered = bool(blow or (s.storm>.59 and act))
    scene = (s.scene+2*act)%6
    flip = bool(f.pad["exchange"].active) ^ bool(recovered and sixteen and act in (2,5))
    right = st["right"] ^ flip
    i,d = st["i"],st["d"]
    # A buzz with a continuous envelope can bend through several pitches.
    # Re-articulate on a bend as well as on a fresh attack.
    st["note"] += b
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.14 and st["note"]>.19):
        st.update(note=0.,pitch=h.pitch,chirp=st["chirp"]+1)
    note = np.exp(-st["note"]/.36)
    st["pulse"] += (max(h.level,note)-st["pulse"])*(1-np.exp(-b/.09))
    buzz = st["pulse"]
    # Each actual bass subdivision compresses the next pair of ribs.
    slot = int(phase*4)
    if slot!=st["step"]:
        st["step"] = slot
        if slot and f.audio.bass>.17:
            st["ratchet"] += (1-2*eight)*(.095+.23*min(1.,f.audio.bass))
    st["compression"] += (st["ratchet"]-st["compression"])*(1-np.exp(-b/.085))
    offset = st["compression"]
    # Long breaths, short gasps, double breaths with a held pause.
    period = (16,8,16,8,4,8)[scene] if go>.35 else 16
    if recovered:
        period = (8,8,4,8,4)[(act-1)%5]
    cycle = (clock/period)%1.
    if scene==2:
        cycle = min(1.,cycle*1.32)
    if s.togo<8:
        cycle = .48*(1-max(0.,s.togo/8))
    # First the foot fills, then the chest and mouth. The other body
    # starts empty, takes what crosses the seal, then loses it again.
    inhale = min(1.,cycle*2.45)
    release = max(0.,min(1.,(cycle-.425)*2.2))
    donor = max(0.,inhale-release)
    receiver = max(0.,1-abs(cycle-.706)*3.77)
    tint = min(1.,s.opened/360.) if not act else .63
    if recovered:
        if act==1:
            donor,receiver = receiver,donor
        elif act==2:
            receiver = .5-.5*np.cos(2*np.pi*(cycle-.24))
        elif act==3:
            receiver = 1-donor
        elif act==4:
            receiver = donor
        else:
            donor,receiver = abs(2*cycle-1),1-abs(2*cycle-1)
    strength = f.knob["lung"]
    l = (.17+.68*donor+.15*bass)*strength
    r = (.12+(.32+.29*tint)*receiver+.12*bass)*strength
    if recovered:
        r = (.23+.64*receiver+.14*bass)*strength
    if blow:
        # Two expulsions, the second weaker. The first starts in the
        # previously grey lung and the return hits the left foot.
        cough = np.exp(-age/.55)+.74*np.exp(-abs(age-1.1)/.27)
        r = max(r,.59*blow+.4*cough)
        l = max(l,.47*blow+.42*np.exp(-abs(age-.68)/.43))
    depth = np.where(right,r,l)
    dist = np.where(right,d,1.-d)
    if recovered and act in (1,3,5):
        dist = 1.-dist
    if scene==4 and not blow:
        dist = abs(d-.47)*1.92
    edge = depth-dist
    form = (edge>0)&(d<.957)
    # Red muscle is solid near the pressure front. Behind it the black
    # gaps articulate into ribs with changing spacing each eight bars.
    p = (d*(5+scene%3)+np.where(right,-offset,offset)+.5*sixteen)
    rib = abs(p-np.rint(p))<.20+.105*bass
    strip = st["outside"] if not eight else ~st["outside"]
    flesh = form & (rib | (edge<.135) | strip | (blow>.6))
    resp = .42+.35*go+.2*blow
    hue = c["salmon"] if recovered else c["ash"]*(1-tint)+c["brick"]*tint
    put(rgb,i,c["blood"],flesh*~right*resp)
    put(rgb,i,hue,flesh*right*resp)
    # Pressure front and grey ribs stay legible when the drums stop.
    put(rgb,i,c["salmon"],(abs(edge)<.042)*(d<.96)*(.42+.4*go))
    put(rgb,i,c["ash"],right*~form*strip*rib*(d<.93)*(.39+.16*go))
    # Kick hits the soles, sending a compression up both shins. The
    # clap separates two ribs sharply and lets a salmon edge snap back.
    k,snap = st["kick"],st["snap"]
    heel = abs(d-(.85-.53*min(1.,1.35*k)))<(.104+.044*blow)
    put(rgb,i,c["blood"],heel*(.27+.85*go)*max(0.,1-k))
    centre = .34+.28*min(1.,snap*2.1)
    slash = abs(d-centre)
    selected = (right==(st["side"]>0)) | bool(sixteen)
    if snap<.78:
        rgb[i[selected & (slash<.069)]] *= .16
        put(rgb,i,c["salmon"],selected*(abs(slash-.085)<.038)*go*(1-snap))
    # The four ribs going into depth. Lower ribs piston on the kick,
    # upper ribs dilate on the bass between kicks. Hats run the sutures.
    j,z,up = st["j"],st["deep"],st["upper"]
    select = st["half"] ^ bool(eight)
    pist = abs(z-.64+min(1.,k*1.7)*1.24)<.19+.16*bass
    bellows = abs(z-.49*np.sin(offset*3.14+select*2.5))<.145+.26*bass
    put(rgb,j,c["brick"],np.where(up,bellows,pist)*(.24+.76*go))
    hat = min(1.,e.air*2.8)*max(0.,1-abs(phase-.5)*5.1)
    pin = abs(z*3.5+.5*select-np.rint(z*3.5+.5*select))<.135
    put(rgb,j,c["air"],pin*up*hat*go*.78)
    put(rgb,i,c["air"],st["lace"]*(d<.45)*hat*(.35+.44*go))
    if blow:
        # The first cough goes from the feet to the mouth. Later ones
        # split into echoes and the last steals alternate ribs.
        shock = abs(d-abs(1.-(age*.94)%2))<.143
        if act==2:
            shock = abs(d-np.where(right,age%1,1-age%1))<.145
        elif act==3:
            shock = abs(abs(d-.5)*2-(age*.78)%1)<.19
        elif act==4:
            shock = abs(d-(age*.66)%1)<.24
        elif act>=5:
            band = d*4.5 + np.where(right,.5,-.04) + .5*n + .24*phase
            window = abs(band-np.rint(band))
            rgb[i[window>.345]] *= .035
            shock = (window<.097)
            put(rgb,i,c["blood"],(window<.29)*blow*.71)
        put(rgb,i,c["salmon"],shock*blow*.85)
        put(rgb,j,c["salmon"],~pist*(select==up)*blow*.72)
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*(1-.17*buzz)
    # The seal is always on the front. Each note opens a different
    # aperture and launches a white bubble from one mouth to the other.
    gap = .012+.054*buzz*f.knob["buzz"]
    jaw = (d>gap)&(d<gap+.061+.072*buzz)
    air = d*np.where(right,1.,-1.)
    tip = (1-2*(st["chirp"]%2))*(.103+.19*st["pitch"])
    rush = tip*(2*min(1.,st["note"]/.54)-1)
    rgb[i[d<gap+.033]] *= .07
    # Let a dark notch travel either side of the air bubble.
    if note>.12 or h.on:
        rgb[i[abs(air-rush)<.089+.025*note]] *= .09
    put(rgb,i,c["salmon"],jaw*(abs(air-rush)>.088)*(.61+.31*buzz)*s.hero_light)
    put(rgb,i,c["air"],(abs(air-rush)<.026+.046*note)*max(note,h.level)*1.24*s.hero_light)
    rgb *= min(1.,.2+f.energy*3.4)
