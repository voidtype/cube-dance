"""A battery-powered singing salmon screwed to walnut. Pink scales along
the lintel, a forked tail kicking at the left, one staring eye at the right.
Each syllable separates two rubber lips. At the drop the fish bends off
its plaque and slaps head then tail down the posts. The next one flips it
belly up, singing from the bottom of the frame."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Salmon Dance", "artist": "The Chemical Brothers", "bpm": 123.98, "seconds": 220}
SWATCHES = {"salmon":"#ff467e", "lip":"#ff144f", "belly":"#ffb4ba", "eye":"#ecff3e",
            "walnut":"#8d340d", "plaque":"#df8130", "bubble":"#50e7d5"}
KNOBS = {"jaw":Knob(1,.3,1.5), "tail":Knob(1,.35,1.42)}
PADS = {"gulp":Pad("fire","lip"), "belly up":Pad("toggle","salmon")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # From the middle of the back to the tip of either bent end, in half-edges.
    i = np.flatnonzero(z>.79)
    a,b = x[i],y[i]
    arcs = []
    for v in (b,-b):
        arcs.append(np.where(abs(a)>abs(v),2-v,np.where(v>0,abs(a),4-abs(a))))
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.uniform(-1.,1.)
    # The scale pattern travels in short displacements with the low end.
    r = np.flatnonzero(cube.rails & (abs(z)<=.79))
    j = np.flatnonzero(cube.posts & (z<0))
    return dict(hero=Hero("voice",270,820),score=Score(),front=i,arcs=arcs,
                side=a>0,lane=lane[i],diag=cube.diagonals[i],depth=r,
                z=z[r],upper=y[r]>0,rear=j,y=y[j],left=x[j]<0,
                time=0.,kick=9.,snap=9.,syllable=9.,gulp=9.,jaw=0.,pitch=.5,low=0.,
                count=0,start=0,stroke=0,swish=0.,slap=9.)


def put(rgb,i,col,level):
    j = np.flatnonzero(level>.012)
    rgb[i[j]] += col*level[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",270,820),kick=9.,snap=9.,syllable=9.,gulp=9.,
                  jaw=0.,low=0.,count=0,start=0,stroke=0,swish=0.,slap=9.,time=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    for key in ("time","kick","snap","syllable","gulp","slap"):
        st[key] += dt
    if s.drop:
        st.update(start=e.beats,count=s.drops,stroke=0,kick=0.,slap=0.,gulp=0.)
        if f.track and f.track.phrase:
            st["count"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    if e.kick:
        st["kick"] = 0.
    if e.snap:
        st["snap"] = 0.
    if e.beat or e.kick and st["slap"]>.55:
        st["slap"] = 0.
        st["stroke"] += 1
    if h.note or (h.on and st["syllable"]>.32 and abs(st["pitch"]-h.pitch)>.2):
        st.update(syllable=0.,pitch=h.pitch)
    if f.pad["gulp"].pressed:
        st["gulp"] = 0.
    n = e.beats-st["start"]
    swap, answer, act = n//16%2,n//8%2,n//32%3
    wild = max(0.,min(1.,(12-s.since)/3))
    go = max(s.drive,wild)
    motor = max(wild,s.storm if st["count"] else .14*go)
    t,kick,snap = st["time"],st["kick"],st["snap"]
    low = min(1.,e.rumble)
    st["low"] += (low-st["low"])*(1-np.exp(-dt/.095))
    bass = st["low"]
    shout = max(np.exp(-st["syllable"]/.32),h.level*.84,np.exp(-st["gulp"]/.68))
    st["jaw"] += (shout-st["jaw"])*(1-np.exp(-dt/(.045 if shout>st["jaw"] else .135)))
    jaw = st["jaw"]
    # The hinge hits a stop and rebounds. The snare tugs on the jaw
    # independently, leaving the syllables free to open the mouth.
    slap = min(1.,st["slap"])
    bounce = (1-slap)**2*(.68+.32*np.cos(9*slap))
    biting = (st["stroke"]+answer)%2
    head = 1.53+.33*motor+.68*motor*bounce*biting+.39*np.exp(-snap/.34)
    # Keep both lips clear of the corner screws, even at full extension.
    opening = .028+(.29+.12*motor)*jaw*f.knob["jaw"]
    head = min(head,2.69-opening)
    wag = np.exp(-kick/.41)*(.77+.23*np.cos(13*kick))
    tail = 1.37+(.67*wag+.77*motor*bounce*(1-biting)+.14*bass)*f.knob["tail"]
    if act==1:
        head += .26*np.sin(t*2.2)*go
    elif act==2:
        tail += .28*go*np.sin(t*3.1)
    upside = (st["count"]>=2 and (s.since<16 or swap)) ^ f.pad["belly up"].active
    i = st["front"]
    u = st["arcs"][int(upside)]
    right = st["side"] ^ bool(swap and not wild)
    lane = st["lane"]
    # Walnut showing beneath the fish, a brass name plate and two screws.
    mount = u>3.22
    grain = .65+.26*np.sin(19*u+lane*6)
    put(rgb,i,c["walnut"],mount*grain*(.43+.34*go))
    put(rgb,i,c["plaque"],(u>3.66-.19*bass)*(abs(lane)<.8)*(.34+.30*bass))
    rings = abs(u-3.09-.57*min(1.,kick))
    put(rgb,i,c["salmon"],(rings<.082)*go*(.98-min(.98,kick)))
    put(rgb,i,c["plaque"],st["diag"]*(u>2.78)*(.33+.54*e.thump))
    # The kick rattles the mounting screws loose in spreading pairs.
    rattle = abs(u-3.06-1.19*kick)
    put(rgb,i,c["plaque"],(rattle<.18)*(.48+.48*go))
    # A slap squirts bubbles down the rails, then the bubbles surface behind.
    r,z = st["depth"],st["z"]
    crest = .8-1.75*snap
    air = abs(z-crest)
    jet = (air<.29) & (air>.069)
    put(rgb,r,c["bubble"],jet*(.42+.43*go)*np.where(st["upper"]^upside,1.,.57))
    tremor = abs(z-.76+2*kick)
    put(rgb,r,c["lip"],(tremor<.28)*(~st["upper"]^upside)*(.43+.48*go))
    if wild:
        put(rgb,r,c["salmon"],(abs(z-.45+.82*bass)<.38)*wild*.76)
    r,y = st["rear"],st["y"]
    st["swish"] += dt*(.32+.62*bass)
    bubbles = abs((y*1.58-st["swish"]+st["left"]*.45)%1-.5)
    put(rgb,r,c["bubble"],(bubbles<.088)*(go*(.27+.44*e.air)+.31*wild))
    # The two rows of scales shift in opposite directions. Bass opens
    # the pink plates wider, exposing a pale seam along the belly.
    scale = (u*(3.5+answer*.72)+.21*lane+np.where(right,1.,-1.)*.46*bass)%1
    body = (u<1.12) & (scale<.54+.29*bass+.13*wild)
    put(rgb,i,c["salmon"],body*(.66+.21*go+.22*wild))
    put(rgb,i,c["belly"],body*(scale<.097+.078*bass)*(.38+.32*go))
    # Forked caudal fin. The two lobes fan apart on the kick.
    thick = .19+.08*go+.07*wild
    gap = abs(u-tail-lane*(.24+.26*wag))
    fin = (~right) & (gap<thick) & (gap>.078)
    put(rgb,i,c["salmon"],fin*(.72+.38*go))
    put(rgb,i,c["belly"],fin*(gap>thick-.083)*(.68+.27*wild))
    put(rgb,i,c["lip"],(~right)*(u>.95)*(u<tail-.24)*(abs(lane)>.49)*(.57+.39*wag))
    rgb *= s.light
    # Eye, gill, then two fat pink lips around a completely black opening.
    throat = right & (u>1.02) & (u<head-.16)
    put(rgb,i,c["salmon"],throat*(.61+.21*go+.25*wild)*s.hero_light)
    pupil = abs(u-head+.37)
    eye = right & (pupil<.184)
    rgb[i[eye]] = 0.
    put(rgb,i,c["eye"],eye*(pupil>.052)*(pupil<.156)*(.78+.24*shout)*s.hero_light)
    mouth = u-head
    lips = right & (mouth>-.155) & (mouth<opening+.21)
    rgb[i[lips]] = 0.
    flesh = lips & ((mouth<0) | ((mouth>opening) & (mouth<opening+.178)))
    put(rgb,i,c["lip"],flesh*(.84+.31*jaw)*s.hero_light)
    put(rgb,i,c["belly"],flesh*((mouth<-.092)|(mouth>opening+.105))*(.55+.54*shout)*s.hero_light)
    if st["gulp"]<1.5 or st["syllable"]<.9:
        spit = abs(mouth-opening-.31-min(st["gulp"],st["syllable"])*.95)
        put(rgb,i,c["bubble"],right*(spit<.105)*s.hero_light*(.54+.39*shout))
    rgb *= min(1.,.24+3*f.energy)*(.19+.81*min(1.,s.togo/8))
