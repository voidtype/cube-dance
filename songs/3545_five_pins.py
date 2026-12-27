"""Ain't No Other Man. Every horn stab tries a new cut in a brass lock.
A violet, silver or lime key barges across the front and five steel pins
jump. The snare throws the wrong key over the shoulder. A plain iron one
slips in during the build and the pins line up, one after another.
The barrel rolls a quarter turn and the slot pours gold. The second
time the tumblers turn backwards and the key breaks into five dancing bits.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Ain't No Other Man", "artist": "Christina Aguilera", "bpm": 128.0, "seconds": 228}
SWATCHES = {"brass": "#d87514", "gold": "#ffbc10", "silver": "#c4e8ff",
            "iron": "#4883a6", "lime": "#adff15", "violet": "#9328ff", "glint": "#fff5af"}
KNOBS = {"spring": Knob(1.,.35,1.5), "teeth": Knob(1.,.45,1.6)}
PADS = {"next key": Pad("fire","lime"), "unlock": Pad("fire","gold")}
CUTS = np.array([[.31,-.16,.14,-.45,.0],[-.44,.25,-.11,.35,-.23],
                 [.24,-.45,.27,-.21,.18],[-.18,.14,-.46,.26,.04],
                 [.35,-.22,.04,-.41,.25]],np.float32)


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    # Turn the lock by sliding the virtual truss round the front square.
    # One unit is one side. Corners stay separate as the key bows.
    i = np.flatnonzero(cube.edges & (z>.99) & (cube.posts | (abs(x)<1.01)))
    slot = np.where(cube.posts[i],np.where(x[i]>0,1-y[i]*.5,3+y[i]*.5),
                    np.where(y[i]>0,x[i]*.5,2-x[i]*.5))
    outer = np.maximum(abs(x[i]),abs(y[i]))>1.16
    # Two pins either side and a split fifth pin on the inside chords.
    rear = np.flatnonzero(cube.posts & (z<0))
    j = np.flatnonzero(cube.rails & (abs(x)>.99) & (abs(z)<1.01))
    k = np.flatnonzero(cube.corners)
    return dict(score=Score(),horn=Hero("stab",480,1700),belt=Hero("voice",600,1200),
                face=(i,slot,outer,z[i]>1.16),rear=(rear,y[rear],x[rear]>0),
                side=(j,z[j],x[j]>0,y[j]>0),ends=(k,x[k]>0,y[k]>0,z[k]>0,cube.diagonals[k]),
                pins=CUTS[0].copy(),force=np.zeros(5,np.float32),goal=CUTS[0].copy(),
                pick=0,key=0,hit=9.,note=9.,out=9.,low=0.,age=99.,first=0,
                last=0,second=False,count=0,hand=False,t=0.,angle=0.,pitch=.5)


def paint(rgb,i,c,a):
    k = np.flatnonzero(a>.01)
    rgb[i[k]] += c*a[k,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(horn=Hero("stab",480,1700),belt=Hero("voice",600,1200),hit=9.,note=9.,
                  out=9.,low=0.,age=99.,first=0,second=False,count=0,angle=0.,hand=False)
        st["force"][:] = 0
        st["pins"][:] = st["goal"][:] = CUTS[0]
    h,v = st["horn"],st["belt"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v.hear(f.audio,e,f.dt,s.span)
    if s.drop:
        st.update(first=e.beats,second=s.drops>=2,angle=0.)
        if f.track and f.track.phrase:
            st["second"] = sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                               for i,p in enumerate(f.track.phrases) if p.time <= f.track.elapsed)>1
    st["t"] += b
    n = e.beats-st["first"]
    age = st["age"] = 0. if s.drop or f.pad["unlock"].pressed else st["age"]+b
    second = st["second"]
    blast = min(1.,max(0.,(10-age)/2))
    go = max(s.drive,blast)
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.13))
    low = st["low"]
    st["hit"] = 0. if e.kick or s.drop else st["hit"]+b
    st["out"] = 0. if e.snap else st["out"]+b
    if e.snap:
        st["last"] = st["key"]
        st["hand"] = not st["hand"]
    st["note"] += b
    if h.note or f.pad["next key"].pressed:
        st["count"] += 1
        st["pick"] = (st["pick"]+1+int(3*v.pitch))%5
        st["key"] = (st["key"]+1+(n//16)%2)%3
        st["goal"][:] = np.roll(CUTS[st["pick"]],n//8%5)
        st["force"] += 1.55*st["goal"]
        st.update(note=0.,pitch=v.pitch)
    t = st["t"]
    good = min(1.,max(0.,1-s.togo/12))
    caught = np.clip(6*good-np.arange(5),0,1)
    voice = max(v.level,np.exp(-v.since/s.span/.42))
    thump = np.exp(-st["hit"]/.34)
    speak = max(h.level,np.exp(-st["note"]/.55))
    # Damped spring for each tumbler. The last iron key brings the
    # split pins up level and the vocal holds them against the stops.
    target = st["goal"]*f.knob["spring"]*(1-caught)
    target += (.23*thump+.16*voice-.11)*(1-caught)
    target += .71*caught
    if blast:
        target = .44-.5*min(1.,age)*(.5+.5*np.cos(np.arange(5)*1.26-3.14*age))
    steps = max(1,int(np.ceil(b/.065)))
    delta = b/steps
    for _ in range(steps):
        st["force"] += delta*(88*(target-st["pins"])-12*st["force"])
        st["pins"] += delta*st["force"]
    levels = np.clip(st["pins"],-.72,.73)
    # On the turn, the bitted shaft becomes a post, the posts become
    # horizontal banks of pins. Recut the barrel every eight beats.
    if age<10:
        u = min(1.,age/.91)
        angle = (u*u*(3-2*u))*(-1 if second else 1)
        if second:
            angle -= min(1.,max(0.,(age-4)*1.3))
        st["angle"] = angle
    else:
        aim = 0 if s.togo<14 else (n//8%4 if s.storm>.6 else (0,0,-1,0,1)[s.scene%5])
        diff = (aim-st["angle"]+2)%4-2
        st["angle"] += diff*(1-np.exp(-b/.19))
    alive = min(1.,.22+3*f.energy)
    dim = alive*s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    hero = alive*s.hero_light*(1-.53*good)
    colours = (c["lime"],c["violet"],c["silver"])
    key = c["iron"] if good>.12 else c["gold"] if blast else colours[st["key"]]
    i,slot,outer,close = st["face"]
    q = slot-st["angle"]
    face = np.floor(q+.5).astype(int)
    pos = (q-face)*2
    face %= 4
    post = (face%2)==1
    shaft = face==0
    base = face==2
    pin = np.where(~close,2,np.where(face==1,3+outer,1-outer))
    y = np.where(face==1,-pos,pos)
    d = y-levels[pin]
    stem = (d>.04) & (d<.53+.26*voice)
    paint(rgb,i,c["iron"],post*stem*(.43+.34*go)*dim)
    paint(rgb,i,c["silver"],post*(abs(d)<.104+.044*voice)*(.58+.44*voice)*hero)
    spring = post & (d>.55) & (((d-.55)*5.3)%1<.39)
    paint(rgb,i,c["brass"],spring*(.35+.52*go)*dim)

    # On the bass a pair of brass jaws close over a black keyhole.
    # A kick drives the lower bolt home, leaving the centre clear.
    r = abs(pos)
    aperture = .72-.48*low+.1*np.sin(.78*t)
    jaw = base & (r>aperture) & (r<aperture+.45)
    paint(rgb,i,c["brass"],jaw*(.57+.41*low)*dim)
    tip = abs(r-min(.96,st["hit"]*1.84))
    paint(rgb,i,c["gold"],base*(tip<.27)*max(0.,1-st["hit"])*dim)
    if blast:
        cut = abs((pos*1.72-t*.64)%1-.5)
        paint(rgb,i,c["gold"],(post | base)*(cut<.25)*blast*dim)
        paint(rgb,i,c["glint"],(post | base)*(cut<.07)*blast*dim)

    # Five cuts. The pitch sets how far the key gets before it jams.
    flip = (bool(st["count"]%2) ^ bool(n//8%2)) if not (blast or good) else second
    along = -pos if flip else pos
    advance = min(1.,.26+st["note"]*3.5)
    reach = (.71+.29*st["pitch"])*advance if not (blast or good) else 1.
    u = (along+1)*.5+1-reach
    tooth = np.clip((5*u).astype(int),0,4)
    metal = (5*u)%1 < np.clip((.51+.42*st["goal"][tooth])*f.knob["teeth"],.18,.87)
    if second and blast:
        metal = abs((5*u+.25*np.sin(4*t+tooth))%1-.5)<.28
    edge = shaft & (u<=1)
    spine = edge & outer & close & (not (second and blast))
    paint(rgb,i,key,(spine | (edge & metal))*(.59+.45*speak)*hero)
    paint(rgb,i,c["glint"],edge*(abs(u-.93)<.073)*hero*1.03)
    if good:
        paint(rgb,i,c["silver"],shaft*outer*good*hero*1.34)
    # The wrong key flips away on the snare. Gold pours through the
    # vacated slot on both sides as soon as the lock opens.
    j,z,right,up = st["side"]
    fly = 1-z-3.06*st["out"]
    toss = (right==st["hand"]) & (abs(fly)<.45) & (up | (go>.7))
    paint(rgb,j,colours[st["last"]],toss*max(0.,1-st["out"])*dim)
    paint(rgb,j,c["brass"],(up & (z>.62-.97*low) & ((z*3)%1<.63))*go*dim*.73)
    if blast:
        pour = (z*1.27+1.11*age+.48*right)%1
        paint(rgb,j,c["gold"],(pour<.56)*blast*dim)
        paint(rgb,j,c["glint"],(pour<.13)*blast*dim)
    j,y,right = st["rear"]
    echo = y-levels[np.where(right,1,3)]
    paint(rgb,j,c["iron"],(abs(echo)<.21)*dim*go*.66)
    if blast:
        paint(rgb,j,c["gold"],(abs(y-.62*np.cos(np.pi*age))<.34)*dim*blast)
    k,right,up,front,cross = st["ends"]
    # The bow sits at the entry corner, even with the lock on its side.
    corner = (round(st["angle"])+int(flip))%4
    bow = (right==(corner in (1,2))) & (up==(corner in (0,1))) & front & ~cross
    paint(rgb,k,key,bow*hero*(.43+.55*speak))
    # The latch on the other side kicks out as the old key goes by.
    collar = front & ~cross & up & (right==st["hand"]) & ~bow
    paint(rgb,k,colours[st["last"]],collar*dim*max(0.,.84-st["out"]*1.7))
    paint(rgb,k,c["brass"],front*cross*(right==up)*dim*(.53+.47*low))
    paint(rgb,k,c["gold"],front*(~up)*(~cross)*(right==st["hand"])*dim*(.23+.77*thump))
    if blast:
        paint(rgb,k,c["glint"],(front & cross & (right!=up))*blast*dim*.8)
