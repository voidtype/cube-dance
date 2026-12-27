"""Washing the steps in Salvador. Two white skirts climb to the claps,
one tread apart. A high call tosses the little pool inside each clay jar.
Bonfim ribbons stream from the rail behind them. On the drop the jars tip,
the hems spin out over the roof and blue water tumbles down the steps to
our feet. Next time it rebounds from the floor in two crossing waves."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Baianá", "artist": "Bakermat", "bpm": 122.0, "seconds": 180}
SWATCHES = {"cotton":"#fff8df","blue":"#0071ff","foam":"#43eaff","clay":"#ed5323",
            "sun":"#ffbc02","leaf":"#00cb61","rose":"#ff1260"}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    front = np.flatnonzero(cube.posts & (z>0))
    back = np.flatnonzero(cube.posts & (z<0))
    upper = np.flatnonzero(cube.rails & (y>0))
    lower = np.flatnonzero(cube.rails & (y<0))
    d = np.where(np.abs(x)<np.abs(z),x,z)
    # Unfold the two horizontal hoops, with zero halfway along the front.
    arc = np.where(np.abs(x)<np.abs(z),np.where(z>0,x,4-x),
                   np.where(x>0,2-z,6+z))%8
    pots = [np.flatnonzero(cube.corners & (y>0) & (z>0) & (x*sign>0)) for sign in (-1,1)]
    return dict(score=Score(),hero=Hero("lead",505,1250),
                dancers=(front,y[front],np.sign(x[front]),z[front]>.99,x[front]),
                stairs=(back,y[back],np.sign(x[back])),
                roof=(upper,arc[upper],z[upper]>.81,d[upper]),
                floor=(lower,d[lower],z[lower]>.83,z[lower]<-.83),
                feet=np.flatnonzero(cube.corners & (y<0) & (z>0)),pots=pots,
                diag=cube.diagonals,clock=0.,kick=9.,clap=9.,call=9.,bass=0.,
                height=-.6,step=0,lift=0.,turn=0.,lean=-1,who=-1,start=0,verse=0,pitch=.5)


def add(rgb,i,c,a):
    j = np.flatnonzero(a>.009)
    if j.size:
        rgb[i[j]] += a[j,None]*c


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(kick=9.,clap=9.,call=9.,bass=0.,height=-.6,step=0,lift=0.,clock=0.,start=0,verse=0,
                  hero=Hero("lead",505,1250))
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    st["clock"] += db
    t = st["clock"]
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+db
    st["clap"] += db
    st["call"] += db
    if s.drop:
        st.update(start=e.beats,verse=s.drops,turn=0.,step=0)
        if f.track and f.track.phrase:
            st["verse"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.18)
    if e.snap:
        st.update(lean=-st["lean"],clap=0.)
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.17 and st["call"]>.32):
        st.update(who=-st["who"],pitch=h.pitch,call=0.)
    n = e.beats-st["start"]
    phrase = n//8
    second = st["verse"]>=2
    fan = min(1.,max(0.,(10-s.since)/2))
    go = max(s.drive,fan)
    if e.beat and (go>.45 or n%2==0):
        st["step"] = (st["step"]+1)%16
    # The steps reverse on the return trip. Both pots climb to the rim
    # in the last bar, even when the beat has gone away.
    tread = min(st["step"],16-st["step"])
    target = -.61+.119*tread
    if s.togo<8:
        target = max(target,.35-.12*s.togo)
    st["height"] += (target-st["height"])*(1-np.exp(-db/.15))
    st["bass"] += (min(1.,e.rumble)-st["bass"])*(1-np.exp(-db/.13))
    low = st["bass"]
    wet = fan or (s.drops and s.storm>.63 and s.calm<3)
    st["lift"] += (bool(wet)-st["lift"])*(1-np.exp(-db/(.14 if wet else 1.3)))
    lifted = st["lift"]
    swing = st["lean"]*np.exp(-st["clap"]/.51)
    st["turn"] += db*(.23+.56*go+.36*low+abs(swing)*.74)*(-1 if phrase%2 else 1)
    k = st["kick"]
    call = max(h.level,np.exp(-st["call"]/.38))
    # Stairs seen behind the dancers, each clap exposes a new white edge.
    i,y,side = st["stairs"]
    u = (y+.8)*4.2+.14*side
    tread = (u%1<.155+.08*abs(swing))&(y<st["height"]+.44)
    add(rgb,i,c["cotton"],tread*(.26+.22*go)*(1-lifted))
    add(rgb,i,c["blue"],(u%1<.34)*(y>.62-1.57*(s.since%2))*lifted*.72)
    # Kick stamps. The bass spreads a blue pool to either side of the foot.
    i,d,front,back = st["floor"]
    off = d-(.37*st["lean"] if phrase%2 else -.29*st["lean"])
    radius = np.abs(off)
    ring = np.abs(radius-.06-1.47*k)
    add(rgb,i,c["foam"],(ring<.19)*max(0.,1-k)*go*(~back))
    add(rgb,i,c["blue"],(radius<.13+.49*low+.23*lifted)*(.31+.51*go)
        *(front|((~back)&(d>.43-.58*lifted))))
    if wet:
        ripple = np.abs((3*d-st["turn"])%1-.5)
        add(rgb,i,c["foam"],(ripple<.14)*(~front)*(.34+.5*fan))
    i = st["feet"]
    add(rgb,i,c["cotton"],st["diag"][i]*go*np.exp(-k/.36))
    # Knots on the outside strips. Unequal tails flutter behind the hem.
    i,y,side,outer,x = st["dancers"]
    flutter = .075*np.sin(t*2.1+side*4+7*x)+.103*swing*side
    u = y+flutter-.13*np.sin(t*.73+side)
    for j,key in enumerate(("sun","leaf","rose")):
        tail = .60-.51*j-u
        ribbon = (tail>0)&(tail<.24+.12*np.sin(t+side+j))
        knot = np.abs(tail+.049)<.039
        add(rgb,i,c[key],((ribbon&outer)|knot)*(.62+.21*go)*(1-lifted)**2)
    # Pleated skirts catch the air. The far side lags one tread.
    hem = st["height"]+.095*side+.15*side*swing+.05*np.sin(t*1.5+10*x)
    dist = y-np.minimum(hem,.215)
    cotton = (np.abs(dist)<.074+.056*abs(swing))|((dist>.12)&(dist<.24)&outer)
    pot = (dist>.31)&(dist<.50)
    dry = 1-lifted
    present = np.where(side<0,1.,min(1.,max(0.,(t-7)/2))) if not st["verse"] else 1.
    rgb[i] *= (1-.86*dry*(cotton|pot))[:,None]
    add(rgb,i,c["cotton"],cotton*dry*present*(.75+.23*abs(swing)))
    add(rgb,i,c["clay"],pot*dry*present*.93)
    # The water falls one tread at a time. Its leading lip foams across
    # all four strips and the drops behind it separate into rivulets.
    if lifted>.01:
        fall = (s.since*2.0+.38*side*(1-fan))%4
        stair = np.floor(2*fall)+np.minimum(1.,(2*fall%1)*3)**2 + .82
        water = (.83-y)*4.7
        if second:
            water = np.where(side>0,water,8.2-water)
        gap = (stair-water+8)%8 if s.since>1.8 else stair-water
        gap = np.where(gap<0,9.,gap)
        add(rgb,i,c["blue"],(gap<2.4+1.38*low)*lifted*.98)
        add(rgb,i,c["foam"],((gap<.72)|((gap>4)&(gap<5)&outer))*lifted)
    rgb *= s.light*(.20+.80*min(1.,max(0.,s.togo/8)))
    # Calling back and forth. Water flicks out above the jar on each note.
    high = .54+.23*st["pitch"]*call
    hit = side==st["who"]
    add(rgb,i,c["foam"],(np.abs(dist-np.where(hit,high,.54))<.073+.056*call)
        *dry*present*(.44+.76*call*hit)*s.hero_light)
    i,arc,front,d = st["roof"]
    # Clay rims, then two spinning discs of white cotton on the landing.
    wink = np.abs(d-(.38+.22*st["pitch"])*st["who"])
    add(rgb,i,c["clay"],front*(wink<.32)*(wink>.165)*dry*(.36+.48*call))
    add(rgb,i,c["blue"],front*(wink<.165)*(.64+.54*call))
    add(rgb,i,c["foam"],front*(wink<.079)*call)
    add(rgb,i,c["sun"],front*(np.abs(d+.48*swing)<.18)*abs(swing)*dry)
    if lifted>.01:
        u = (arc-st["turn"])%4
        if second:
            u = np.where(arc>4,(arc+st["turn"])%4,u)
        lace = (u<.98+.47*fan+.43*abs(swing))|((u>1.62)&(u<1.84))
        add(rgb,i,c["cotton"],lace*lifted*(.66+.28*fan))
        add(rgb,i,c["blue"],(~lace)*front*lifted*low*.44)
        for j,i in enumerate(st["pots"]):
            rgb[i] += c["blue"]*lifted*(.54+.46*low)
            if (2*j-1)==st["who"]:
                rgb[i[st["diag"][i]]] += c["foam"]*(call*lifted)
    rgb *= s.hero_light*min(1.,.2+3*f.energy)
