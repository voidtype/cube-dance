"""The fall of the morning star. Two fans of red flight feathers, one quill
lit on each note of the synth. The sub folds them in little steps, the clap
rips them apart. In the hush only the star and its barbs remain. It falls
on the drop, burning the wings away behind it. The next pair grow back
inverted, one folding against the other like shears."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Lucifer","artist":"Rezz","bpm":126.0,"seconds":307}
SWATCHES = {"blood":"#a0000a","wing":"#ff0904","quill":"#ff4232","star":"#ffd3c6"}
KNOBS = {"span":Knob(1,.65,1.33), "barbs":Knob(1,.55,1.4)}
PADS = {"fall":Pad("fire","star"), "reverse wing":Pad("toggle","wing")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # Fans seen straight on. The roots sit either side of centre so
    # their tips move at an even angular velocity around the front.
    near = (z>.75) & (cube.posts | cube.corners | (abs(x)<.77))
    i = np.flatnonzero(near)
    theta = np.arctan2(np.abs(x[i])-.09,y[i])/np.pi
    fold = (np.hypot(x[i],y[i])-.96)*.14
    roof = np.flatnonzero(cube.rails & (y>0) & ~near)
    floor = np.flatnonzero(cube.rails & (y<0) & ~near)
    rear = np.flatnonzero(cube.posts & (z<0))
    rail = np.where(abs(x)<abs(z),x,z)
    return dict(score=Score(),tone=Hero("lead",285,650),sub=Hero("bass",52,195),
                i=i,angle=theta,fold=fold,sign=np.sign(x[i]),diag=cube.diagonals[i],inner=(z[i]<.9),
                top=roof,floor=floor,u=rail[roof],v=rail[floor],back=rear,y=y[rear],
                bank=np.sign(x[roof]),time=0.,start=0,drop=0,kick=9.,clap=9.,note=9.,
                pitch=.44,side=1,slot=-1,bite=0.,joint=0.,manual=9.,tail=[],claw=1)


def strike(rgb,i,tone,w):
    k = np.flatnonzero(w>.006)
    if k.size:
        ids = i[k]
        amount = w[k].astype(np.float32,copy=False)
        for ch in range(3):
            rgb[ids,ch] += tone[ch]*amount


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(tone=Hero("lead",285,650),sub=Hero("bass",52,195),start=0,drop=0,time=0.,
                  kick=9.,clap=9.,note=9.,slot=-1,bite=0.,joint=0.,manual=9.,tail=[],claw=1)
    h,sub = st['tone'],st['sub']
    s = st['score'].follow(f,h)
    e,b = s.ear,f.dt/s.span
    sub.hear(f.audio,e,f.dt,s.span)
    if s.drop:
        st.update(start=e.beats,drop=s.drops,tail=[],joint=0.,bite=0.)
        if f.track and f.track.phrase:
            ph = f.track.phrases
            st['drop'] = max(1,sum(p.kind=='chorus' and (not k or ph[k-1].kind!='chorus')
                                   for k,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.1))
    n = e.beats-st['start']
    answer,scissors,scene = n//8%2,n//16%2,n//32%4
    second = st['drop']>=2
    st['time'] += b
    t = st['time']
    st['manual'] = 0. if f.pad['fall'].pressed else st['manual']+b
    age = min(st['manual'],s.since)
    fall = np.clip((11-age)/3,0.,1.)
    go = max(s.drive,fall)
    build = np.clip(1-s.togo/12,0,1)
    st['kick'] = 0. if e.kick or s.drop else st['kick']+b
    st['clap'] = 0. if e.snap else st['clap']+b
    if e.snap:
        st['claw'] *= -1
    st['note'] += b
    if h.note or (h.on and abs(h.pitch-st['pitch'])>.14 and st['note']>.24):
        st['tail'] = st['tail'][-2:]+[[st['side'],st['pitch'],0.]]
        st.update(note=0.,pitch=h.pitch,side=-st['side'])
    for a in st['tail']:
        a[2] += b
    st['tail'] = [a for a in st['tail'] if a[2]<1.2]
    note = max(h.level,np.exp(-st['note']/.38))
    # The bass articulation ratchets the shoulder. Between the kicks
    # sample the actual low line at sixteenths, with a separate tooth
    # for an attack in the middle of a slot.
    phase = f.audio.beat if getattr(f.audio,'beat_confidence',0.)>.4 else st['kick']%1
    slot = int(4*phase)
    if sub.note or slot!=st['slot']:
        st['slot'] = slot
        if sub.note or (slot and sub.level>.28):
            st['bite'] = (.28+.72*sub.level)*(-1 if (slot%2==0)^bool(answer) else 1)
        else:
            st['bite'] *= .34
    st['joint'] += (st['bite']-st['joint'])*(1-np.exp(-b/.082))
    joint = st['joint']
    # A talon closes around the floor on the kick. A snare tears a
    # strip right off the roof. The offbeat hat catches its serrations.
    k,clap = st['kick'],st['clap']
    i,u = st['floor'],st['v']
    talon = np.abs(np.abs(u)-max(0.,.79-1.6*k))
    strike(rgb,i,c['wing'],(talon<.19+.08*fall)*max(0.,1.1-k)*(.16+.79*go))
    rake = np.abs(u*2.8+.25*joint-np.rint(u*2.8+.25*joint))
    strike(rgb,i,c['blood'],(rake<.1+.11*sub.level)*go*(.54+.46*sub.level))
    i,u = st['top'],st['u']
    rip = u*st['claw'] if not scissors else abs(u)*2-.76
    strike(rgb,i,c['wing'],(np.abs(rip+.78-2.65*clap)<.29)*(.19+.8*go))
    tooth = u*(4 if answer else 3)+.17*st['bank']
    hat = max(0.,1-abs(phase-.53)*6)*min(1.,3.5*e.air)
    strike(rgb,i,c['quill'],(abs(tooth-np.rint(tooth))<.135)*hat*.86)
    # Shadow of a wing on the back posts.
    i = st['back']
    y = st['y']
    strike(rgb,i,c['blood'],(abs(y-.54*joint)<.18+.19*sub.level)*(.32*go+.47*fall))
    # Feather tips radiate from the two shoulders. As the wings extend
    # the gaps widen as well. Over the build the two hands draw together.
    i,side = st['i'],st['sign']
    theta = st['angle']
    if (second and age>=1.8) ^ f.pad['reverse wing'].active:
        theta = 1-theta
    if scissors or (second and age>3):
        theta = np.where(side==1-2*answer,1-theta,theta)
    lean = .06*np.sin(t*np.pi/(4 if scene==1 else 8))*(1-build)
    width = (.29+.27*go+.19*s.storm+.1*fall+.12*e.crack)*f.knob['span']
    width *= (1-.64*build)
    wing = min(1.,width)
    pitch = st['pitch']
    centre = .42+.16*joint*go+lean+.09*(pitch-.5)
    if scene==2:
        centre += .105*side*np.cos(t*1.57)
    elif scene==3:
        centre = .5+side*(centre-.5)
    count = (5,4,6,3)[scene]
    pivot = np.clip(centre-.07*side*st['claw']*e.crack,.41*wing,1-.41*wing)
    arc = theta-pivot+st['fold']
    quills = arc*count/wing
    feather = np.abs(quills-np.rint(quills))
    edge = np.clip((wing*.5-abs(arc))*28,0,1)
    tips = np.clip((f.knob['barbs']*(.173+.066*sub.level+.027*fall)-feather)*24,0,1)
    active = np.where(side==1-2*answer,1.,.5+.46*go)
    # A falling star strips the fans from crown to floor, and a new
    # set springs open below it. The second fall starts from both ends.
    plunging = age<1.8
    path = st['angle']
    if plunging:
        tip = min(1.,.025+.26*age+.19*age**2)
        if second:
            path = np.where(side>0,1-path,path)
        edge = np.maximum(edge, .88*(path>tip))
        edge *= np.clip((path-tip+.04)*16,0,1)+.9*np.clip((tip-path-.19)*12,0,1)
    body = edge*tips*active*(.57+.43*go+.23*fall)
    strike(rgb,i,c['wing'],body)
    strike(rgb,i,c['blood'],(feather>.445)*edge*st['inner']*active*(.12+.41*go+.17*fall))
    # A real kick catches the outside pair of primaries at their roots.
    root = abs(theta-.94+min(.6,k*.95))
    strike(rgb,i,c['wing'],(root<.095)*go*max(0.,1.12-k))
    cut = np.abs(theta-.09-1.28*clap)
    strike(rgb,i,c['quill'],(cut<.064)*(side==st['claw'])*go*.76)
    strike(rgb,i,c['wing'],st['diag']*(side*st['claw']*(theta-.5)>0)*(.2+.52*sub.level+.38*fall)*go)
    rgb *= s.light*(1-.84*build)*(1-.24*note)
    # Pitch picks a feather, snapped to its actual moving centre.
    for hand,key,elapsed in st['tail']:
        delta = abs(quills-round((key-.5)*(count-1)))
        strike(rgb,i,c['quill'],(delta<.23)*(side==hand)*max(0.,.68-elapsed*.62)*s.hero_light)
    q = np.abs(quills-round((pitch-.5)*(count-1)))
    shine = np.where(side==st['side'],1.,.22+.47*fall)*s.hero_light
    strike(rgb,i,c['quill'],(q<.39+.34*(1-go))*shine*(.58+.49*note))
    strike(rgb,i,c['star'],(q<.17+.19*(1-go))*shine*(.51+.55*note))
    if plunging:
        gap = tip-path
        rgb[i[(gap>.09)&(gap<.26)]] *= .09
        strike(rgb,i,c['quill'],np.clip(1-gap/.28,0,1)*(gap>0))
        strike(rgb,i,c['star'],(abs(gap)<.065)*1.04)
    rgb *= min(1.,.22+3.8*f.energy)
