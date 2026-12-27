"""The bouquet lies. Each clear syllable opens a cut-glass lily with an ivory heart,
a pink lip and a single travelling bead of dew. The tips chime on the snare. On the
drop the necks break, the heads fall and the floor explodes into rose-coloured shards.
The lead now plays the splinters like a glass harmonica. Only one living lily bends
on a green stalk. Each return changes the survivor and the direction of the break.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "17. B-Complex - Beautiful Lies (VIP)", "artist": "", "bpm": 174.0, "seconds": 416}
SWATCHES = {"stem": "#57bd22", "leaf": "#b0ec39", "ivory": "#fff1d3", "blush": "#ff6fae",
            "rose": "#ee0856", "prism": "#b178ff"}
KNOBS = {"bloom": Knob(1,.52,1.5), "bounce": Knob(1,.34,1.55)}
PADS = {"chime": Pad("fire","ivory"), "break": Pad("fire","rose")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Perimeter in edge lengths, zero at the left of the front rail.
    u,v = x/np.maximum(abs(x),abs(z)),z/np.maximum(abs(x),abs(z))
    ring = .5*np.where(v>=abs(u),1+u,np.where(u>=abs(v),3-v,np.where(-v>=abs(u),5-u,7+v)))
    rings = []
    for top in (True,False):
        i = np.flatnonzero((~cube.posts)&((y>0)==top))
        d = ring[i].astype(np.float32)
        slot = np.rint(4*d).astype(int)%16
        # Eleven blossoms round the vase, five along the edge nearest the crowd.
        centre = np.where((d<1.13)|(d>3.87),np.rint(d*4)*.25,np.rint(d*2)*.5)
        rings.append((i,d,slot,(centre*4).astype(int)%16,d-centre,
                      np.where(z[i]>.62,1.,.134).astype(np.float32),
                      cube.diagonals[i],cube.rng.random(len(i)).astype(np.float32)))
    j = np.flatnonzero(cube.posts)
    stem = abs(x[j])+abs(z[j])>1.93
    index = ((x[j]>0)+2*(z[j]<0)).astype(int)
    return dict(score=Score(),lead=Hero("lead",510,1260),rings=rings,posts=j,
                stem=stem,side=index,y=y[j],grain=cube.rng.random(len(j)).astype(np.float32),
                open=np.zeros(16,np.float32),voices=np.zeros(16,np.float32),
                time=0.,kick=9.,clap=9.,note=9.,pitch=.4,focus=2,low=0.,
                breakage=999.,passage=0,live=0,clock=0.,cut=1)


def lay(buf,tone,w):
    for q in range(3):
        buf[:,q] += tone[q]*w


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(lead=Hero("lead",510,1260),time=0.,kick=9.,clap=9.,note=9.,
                  pitch=.4,focus=2,low=0.,breakage=999.,passage=0,live=0,clock=0.,cut=1)
        st["open"][:] = st["voices"][:] = 0
    h = st["lead"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["time"] += dt
    st["breakage"] += dt
    st["kick"] = 0. if e.kick else st["kick"]+dt
    st["clap"] = 0. if e.snap else st["clap"]+dt
    if e.snap:
        st["cut"] *= -1
    st["note"] += dt
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.16))
    if s.drop or f.pad["break"].pressed:
        st.update(breakage=0.,kick=0.,clap=0.,passage=st["passage"]+1)
        if s.drop and f.track and f.track.phrase:
            st["passage"] = sum(p.kind=="chorus" and (not n or f.track.phrases[n-1].kind!="chorus")
                                for n,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.2)
        st["live"] = int(st["passage"]%2==0)
    if s.calm>6 and st["breakage"]>16:
        st["breakage"] = 999.
    age, t = st["breakage"],st["time"]
    # Let the next bouquet grow back in the break, even after a loud chorus.
    broken = age<900 and (age<16 or (s.storm>.48 and s.togo>16))
    burst = min(1.,max(0.,(11-age)/3))
    go = max(float(s.drive),burst)
    n = int(age) if broken else e.beats
    act = (n//32+max(0,st["passage"]-1))%4
    way = 1-2*(n//8%2)
    second = st["passage"]%2==0
    third = st["passage"]>=3
    if third:
        way *= -1
    low = float(st["low"])
    st["clock"] += dt*(.38+.77*go+.39*low)
    clock = float(st["clock"])
    k,slap = st["kick"],st["clap"]
    st["voices"] *= np.exp(-dt/.56)
    new = h.note or (h.on and abs(h.pitch-st["pitch"])>.16 and st["note"]>.26)
    if new or f.pad["chime"].pressed:
        key = int(round(h.pitch*4))
        if key==st["focus"]:
            key = (key+way)%5
        st.update(note=0.,focus=key,pitch=h.pitch)
        st["voices"][key] = 1.
        st["open"][key] = 1.
    if h.on:
        st["voices"][st["focus"]] = max(st["voices"][st["focus"]],.73*h.level)
    st["open"] += (1-st["open"])*(1-np.exp(-dt/15))
    fade = s.light*min(1.,.22+.78*s.togo/8)
    pulse = float(np.exp(-st["note"]/.34))
    # Four stems. The real one loses its height slowly and never splinters.
    j,y,side = st["posts"],st["y"],st["side"]
    real = side==st["live"]
    front = side<2
    weight = np.where(front,1.,.11+.29*burst).astype(np.float32)
    g = st["grain"]
    buf = np.zeros((len(j),3),np.float32)
    bend = float(.12*np.sin(.35*t))
    neck = .75+bend if not broken else .60-.91*min(1.,age/56)+bend
    top = np.where(real,neck,-.74 if broken else .78)
    # Unwrap the first two stems from the neck down as the bouquet appears.
    length = np.minimum(1.,(.17+t/22)+.11*(side==0))
    stalk = st["stem"]&(y<top)&(y>1-2.1*length)
    lay(buf,c["stem"],stalk*weight*(.56+.38*low))
    leaf = abs(y-(top-.44-.26*low))
    lay(buf,c["leaf"],(leaf<.095+.08*low)*weight*(.42+.46*go))
    sap = abs(y+.90-2.63*k)
    lay(buf,c["leaf"],(sap<.17)*weight*max(0.,1-k)*(.38+.62*go))
    if broken:
        # Staggered free fall. In the reprise the back pair hit first.
        delay = np.where(front,.0 if not second else .53,.57 if not second else 0.)
        if third:
            delay = np.where(front,.06,.85)
        b = np.maximum(0.,age-delay)
        behind = y-(.95-.92*b*b)
        drop = (~real)*(behind>-.22)*(behind<.62)*weight
        lay(buf,c["blush"],drop*(.66+.30*g))
        lay(buf,c["ivory"],drop*(abs(behind)<.15))
        # Splinters spring back to different heights, then rain down in groups.
        rate = (1.6,2.4,1.3,2.)[act]
        phase = clock/rate+.21*side*way
        r = phase-np.floor(phase)
        apex = (.78+.88*low)*f.knob["bounce"]
        fall = y+.91-apex*4*r*(1-r)
        if third or act==3:
            # Now the reflected shards fall from both ends towards each other.
            fall = abs(y)-.94+.56*apex*4*r*(1-r)
        chips = (abs(fall)<(.17 if third or act==3 else .24+.08*go))*weight*(~real)
        lay(buf,c["rose"],chips*(.88+.12*g))
        lay(buf,c["ivory"],chips*(g>.69-.22*e.air)*(.42+.45*pulse))
        shiver = abs(abs(y)-.94+1.65*slap)
        lay(buf,c["prism"],(shiver<.16)*weight*max(0.,1-slap)*(.34+.66*go))
        bloom = real*(abs(y-neck)<.16+.08*h.level)
        lay(buf,c["rose"],bloom*.88)
        lay(buf,c["blush"],bloom*(abs(y-neck)<.055)*.84)
    else:
        # The glint descends both stems in drops of dew.
        dew = y*1.58+clock*.41+side*.22
        lay(buf,c["ivory"],(abs(dew-np.rint(dew))<.056)*weight*(.44+.51*pulse))
        lay(buf,c["blush"],(abs(y-.68+1.84*slap)<.17)*weight*max(0.,1-slap))
    rgb[j] = buf*fade

    for number,(i,d,slot,flower,dx,view,cross,g) in enumerate(st["rings"]):
        roof = number==0
        buf = np.zeros((len(i),3),np.float32)
        tap = st["voices"][flower]
        if roof:
            # Five-petalled cuts. Each note fills one cup from its heart out.
            # Open in pairs from the centre. Sustained notes turn the facets.
            growing = np.clip((t-6*abs(flower.astype(np.float32)-2))/7,.19,1)
            if t>32:
                growing = 1.
            lean = .016*np.sin(.63*t+flower.astype(np.float32)*1.6)
            dx = dx+lean*(1-tap)
            reach = (.048+.037*st["open"][flower]+.024*tap)*f.knob["bloom"]*growing
            edge = abs(dx)/reach
            petal = ((edge>.26)&(edge<.82)) | (cross&(edge<.87))
            glass = (edge<1)&(edge>.81)
            glint = abs(edge-(slap*1.33))<.18
            if broken:
                # A few pieces still hang on the rim. The melody knocks them loose.
                intact = max(0.,1-age/.83)
                remain = (act==2 or n//16%2) & (slot%2==1)
                petal = petal & ((g<intact)|remain)
                glass = glass & (g<intact)
            lay(buf,c["blush"],petal*view*(.47+.38*low))
            lay(buf,c["ivory"],glass*view*(.44+.41*e.air))
            lay(buf,c["prism"],glint*view*(.39+.52*go))
            if broken:
                chink = abs(d-.5+.78*st["cut"]*(1-2*min(1.,slap*1.6)))
                lay(buf,c["rose"],(chink<.18)*view*max(0.,1-slap))
            buf *= fade
            if third and broken:
                # On the final break a high glass note splinters into its two neighbours.
                ghost = abs(abs(d-.25*st["focus"])-min(.62,st["note"]*.72))
                lay(buf,c["prism"],(ghost<.087)*view*pulse)
            lay(buf,c["ivory"],(edge<.94)*tap*view*s.hero_light)
            lay(buf,c["rose"],(edge<.24)*view*(.32+.66*tap)*s.hero_light)
        else:
            # Foot of the vase. A bass note pushes its two lips apart. After
            # impact the halves of each flower skid in opposite directions.
            gap = abs(abs(d-.5)-.33*low)
            lay(buf,c["stem"],(gap<.105)*view*(.46+.39*go))
            ripple = abs(abs(d-.5)-k*.94)
            lay(buf,c["blush"],(ripple<.135)*view*max(0.,1-k)*(.37+.59*go))
            if broken:
                shards = (d*4+way*clock*(.47+.16*act))
                teeth = abs(shards-np.rint(shards))
                lay(buf,c["rose"],(teeth<.20+.11*low)*view*.88)
                lay(buf,c["prism"],(teeth<.075)*view*(.48+.43*go))
                at = abs(d-np.rint(d))
                spray = abs(at-.55*(age-1.12))<.23
                lay(buf,c["ivory"],spray*(.35+.65*g))
                lay(buf,c["blush"],(g<.39)*burst*view*.42)
                answer = st["voices"][4-slot%5] if second or third else st["voices"][slot]
                lay(buf,c["ivory"],answer*view*(.52+.50*g))
            buf *= fade
        rgb[i] = buf
    rgb *= min(1.,.18+4*f.energy)
