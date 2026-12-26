"""Kinshasa, 1974. One big orange heavyweight takes the strain as the bass
bends four green ropes. The kick is footwork, the clap a shower of sweat,
the riff a combination of white punches. At the bell the ropes spring back
and he goes down diagonally across the canvas. In later rounds he ducks,
reverses the combination and comes back from the other corner."""
import numpy as np
from cube_dance.songkit import Place, Hero, Score

API = 1
SONG = {"title": "2730615_Rumble_In_The_Jungle_Original_Mix", "artist": "", "bpm": 136.0, "seconds": 232}
SWATCHES = {"glove": "#ff5000", "orange": "#ff9205", "rope": "#93ee09",
            "sweat": "#daff76", "tape": "#fffbe4"}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    rail = np.flatnonzero(g.post)
    canvas = np.flatnonzero(cube.rails & (y<0))
    top = np.flatnonzero(cube.rails & (y>0))
    front = np.flatnonzero((z>.79) & (g.edge!=3) & (g.edge!=9) & (g.edge!=7) & (g.edge!=11))
    stitch = np.flatnonzero(g.corner & (z>0))
    # Two possible punching paths on the near square. Chin, temple, then cross.
    punch = []
    for hand in (-1,1):
        r = np.flatnonzero(((np.sign(x)==hand) & g.post & (z>0)) | (g.edge==10))
        path = np.where(g.post[r],.5*(y[r]+1),1.5-.5*hand*x[r])
        punch.append((r,path))
    return dict(score=Score(),hero=Hero("lead",270,565),clock=0.,base=0,side=1.,
                kick=9.,snap=9.,hand=0,shots=[],bass=0.,hat=0.,high=0.,count=0,
                rail=rail,y=(y[rail]+1)*.5,handed=np.sign(x[rail]),near=z[rail]>0,
                out=(np.abs(x[rail])-.96)*.49,canvas=canvas,x=x[canvas],z=z[canvas],
                front=front,across=x[front],up=y[front],
                top=top, reach=x[top],depth=z[top],stitch=stitch,
                corner=np.sign(x[stitch]),height=np.sign(y[stitch]),lacing=cube.diagonals[stitch],
                path=punch,grain=g.grain[stitch])


def block(d,w):
    return np.clip(.5+64*(w-np.abs(d)),0,1)


def hit(rgb,i,c,v):
    j = np.flatnonzero(v>.005)
    if j.size:
        p,l = i[j],v[j]
        for k in range(3):
            rgb[p,k] += c[k]*l


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",270,565),clock=0.,base=0,side=1.,kick=9.,snap=9.,
                  shots=[],bass=0.,hat=0.,high=0.,count=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["clock"] += dt
    if s.drop:
        st["base"],st["count"] = e.beats,0
        st["shots"].clear()
    n = e.beats-st["base"]
    swap = (n//8)%2
    corner = -1 if (n//16+s.drops)%2 else 1
    move = (s.scene+max(0,s.drops-1))%4
    t = st["clock"]
    st["side"] += (corner-st["side"])*(1-np.exp(-dt/1.2))
    if e.kick or s.drop:
        st["kick"] = 0.
        st["hand"] = 1-st["hand"]
    else:
        st["kick"] += dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.13))
    treble = f.audio.treble
    st["hat"] = max(st["hat"]*np.exp(-dt/.21),min(1.,5*max(0.,treble-st["high"])))
    st["high"] = treble
    k,a,b = st["kick"],st["snap"],st["bass"]
    live = min(1.,f.energy*3.7)
    release = np.clip((12-s.since)*.25,0,1)
    go = max(s.drive*min(1.,.4+t/16),s.storm,release)
    intro = bool(f.track and f.track.phrase and f.track.phrase.kind=="intro")
    if intro:
        go *= .20+.56*min(1.,t/50)
    tension = min(1.,.12+.88*max(0.,s.togo)/8)
    second = s.drops%2==0 and s.drops>0
    side = st["side"]
    # One shoulder against the ropes. The outside edge of the tilted block
    # ducks and rises, then rolls over its lower corner at the bell.
    x,y = st["across"], st["up"]
    recoil = np.exp(-k*2.8)*np.sin(6.3*k)
    rock = .22*np.sin(np.pi*t/4)+.34*recoil
    knocked = max(0.,min(1.,(7-s.since)/2))
    turn = min(1.,s.since/2.2)**1.75
    theta = (rock+.18*side)*(1-knocked)+corner*turn*1.49*knocked
    cx = side*(.89-.54*turn*knocked)
    cy = -.92*knocked*turn+(1-knocked*turn)*(.28*np.sin(np.pi*t/8)+.28*b)
    if move==2 and not knocked:
        cy -= .51*b
    if move==3 and not knocked:
        cy = -cy
    co,si = np.cos(theta),np.sin(theta)
    across = co*(x-cx)-si*(y-cy)
    high = si*(x-cx)+co*(y-cy)
    shape = block(across,.33+.13*b)*block(high,.45+.31*go)
    belt = block(high+.22,.047)
    hit(rgb,st["front"],c["glove"],shape*(1-.87*belt)*(.76+.24*b))
    hit(rgb,st["front"],c["orange"],shape*(belt+block(high-.43,.081)))
    # Four taut ropes bow in sequence. The initial displacement is a bass
    # hit, then an underdamped vibration travels to the opposite upright.
    hand,near = st["handed"],st["near"]
    delay = .15*(hand!=corner)+.12*(~near)
    lag = np.maximum(0.,k-delay)
    strain = b*(.62+.38*hand*side)
    spring = np.exp(-lag*2.9)*np.sin(lag*10)*go
    bow = (.125*strain+.10*spring)*(1-release*.79)
    y = st["y"]
    offset = y + (bow*4*y*(1-y)+st["out"]*strain)*(1 if swap else -1)
    rope = np.abs((offset-.18)*4.7-np.rint((offset-.18)*4.7))/4.7
    green = block(rope,.023+.019*strain+.011*release)
    active = np.where(near,1.,.50*go*(hand==corner))
    hit(rgb,st["rail"],c["rope"],green*active*(.35+.28*b+.19*go))
    # The front foot stamps toward the loaded side. At the eighth beat the
    # other foot steps through. Every other round the rear feet answer too.
    x,z = st["x"],st["z"]
    lead = 1 if st["hand"] else -1
    along = lead*x if not swap else -lead*x
    foot = along+.32*(1-z)
    stamp = block(foot-1.14+2.6*k,.31+.11*b)
    hit(rgb,st["canvas"],c["orange"],stamp*go*.79*np.where(z>0,1.,.54))
    heel = block(x-.57*side+.25*recoil,.22+.12*b)
    hit(rgb,st["canvas"],c["glove"],heel*(z>.8)*(.49+.48*b))
    # Knockdown cuts diagonally through the canvas, turning at the count of four.
    if release>0:
        flat = x*corner+.60*z
        speed = (s.since%4)*.25
        if second:
            flat = np.abs(flat)*2-1.4
        d = flat-1.6+3.2*(1-(1-speed)**2)
        hit(rgb,st["canvas"],c["glove"],block(d,.78)*release)
        hit(rgb,st["canvas"],c["orange"],block(d+.49,.125)*release)
    # A slap on the ropes shakes loose sweat in a fan above the gloves.
    ceiling = st["reach"]*lead+.49*(1-st["depth"])
    spread = block(ceiling+1-2.76*a,.30)
    hit(rgb,st["top"],c["sweat"],spread*go*.73)
    mark = (st["corner"]==lead) & (st["height"]==(1 if not swap else -1))
    fleck = (.46+.54*(st["grain"]>.42))*mark
    hit(rgb,st["stitch"],c["sweat"],fleck*go*.75*np.exp(-a*2.2))
    # The hat catches the laces of the glove opposite the last blow.
    lace = st["lacing"] & (st["corner"]!=lead)
    hit(rgb,st["stitch"],c["rope"],lace*go*(.20+.54*st["hat"]))
    rgb *= s.light*tension*(1-.19*h.level)

    # Notes, including repeated pitches, throw a left, left, right or an
    # uppercut. The head is white tape. The glove retracts along the same line.
    if h.note or s.drop:
        choice = (0,0,1,0,1,1,0,1)[st["count"]%8] ^ swap ^ int(second)
        st["count"] += 1
        st["shots"] = st["shots"][-2:]+[[choice,0.,1.90 if s.drop else .66+1.18*h.pitch]]
    for i,shot in enumerate(reversed(st["shots"])):
        choice,age,length = shot
        shot[1] += dt
        if age>1.35:
            continue
        idx,u = st["path"][choice]
        phase = min(1.,age/.42)
        tip = .18+(length-.18)*(1-(1-phase)**3)
        tip -= max(0.,age-.56)*1.2
        d = u-tip
        power = min(1.,(1.35-age)*1.48)*(.48**i)*s.hero_light*(.35+.65*tension)
        hit(rgb,idx,c["glove"],block(d+.24,.18)*power)
        hit(rgb,idx,c["tape"],block(d,.118+.036*release)*power*1.18)
    rgb *= live*(1+.22*release)*(.68 if intro else 1.)
