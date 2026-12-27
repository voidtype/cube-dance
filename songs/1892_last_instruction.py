"""The Meaning Of Life, run on a roomful of valve computers. A guitar
chord punches a new card, and the paired tape reels above the cabinets
stutter in opposite directions. Kicks drive the feed rollers, the snare
slams the reader back. Red hot valves spread up the steel racks.
First chorus the reels run away, second they rewind against each other.
Eight beats into the last one, the whole calculation stops. The printer
opens, returns a single full stop and promptly begins all over again."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "The Meaning Of Life", "artist": "The Offspring", "bpm": 169.4, "seconds": 176}
SWATCHES = {"steel": "#7795a5", "valve": "#ff1003", "paper": "#fff3db", "alarm": "#ff4530"}
KNOBS = {"spool": Knob(1.,.25,2.), "heat": Knob(1.,.45,1.45)}
PADS = {"print": Pad("fire","paper"), "rewind": Pad("hold","valve")}


def setup(cube):
    x,y,z = (cube.xyz/1.30).T
    front = z>.79
    i = np.flatnonzero(cube.posts)
    row = (y[i]+.82)*5.5
    j = np.flatnonzero(front & cube.rails & (abs(x)<.8))
    pos = np.clip((x[j]+.8)*10,0,15.99)
    # Each reel turns on the diagonal braces of a high corner.
    k = np.flatnonzero(front & cube.corners & (y>0))
    angle = np.arctan2(y[k]-.91,abs(x[k])-.91)
    r = np.hypot(y[k]-.91,abs(x[k])-.91)
    l = np.flatnonzero((cube.rails & (abs(x)>.81)) | (cube.corners & (y<0)&front))
    depth = np.where(cube.corners[l],0.,1-z[l])
    q = np.flatnonzero((y<-.79) & (front | (x>.82)))
    path = np.where(cube.corners[q], x[q]+1-z[q], np.where(front[q],x[q],2-z[q]))
    # The two rows of card holes hold the present and preceding chord.
    cards = np.zeros((2,16),np.float32)
    return dict(score=Score(), hero=Hero("stab",355,1260),
                rack=(i,row,front[i],np.sign(x[i]),abs(x[i])+abs(z[i])>1.86),
                reader=(j,pos.astype(int),pos%1,y[j]>0,x[j]),
                reel=(k,angle,r,np.sign(x[k]),cube.diagonals[k]),
                tape=(l,depth,np.sign(x[l]),y[l]>0),
                tray=(q,path,front[q]), cards=cards, cell=np.arange(16),
                word=0, phase=0., turn=0., speed=0., click=9., kick=9., snare=9.,
                heat=0., act=0, start=0, answer=99., pitch=.5, t=0.)


def put(rgb,i,tone,v):
    a = np.flatnonzero(v>.012)
    rgb[i[a]] += tone*v[a,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("stab",355,1260),click=9.,kick=9.,snare=9.,heat=0.,
                  speed=0.,turn=0.,act=0,start=0,answer=99.,word=0)
        st["cards"].fill(0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["t"] += b
    st["answer"] += b
    if s.drop:
        st.update(start=e.beats,act=s.drops,turn=0.,answer=99.)
        if f.track and f.track.phrase:
            st["act"] = max(1,sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                                  for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.08))
        if st["act"]>=3:
            st["answer"] = -8.
    if f.pad["print"].pressed and st["answer"]>5:
        st["answer"] = 0.
    a = st["answer"]
    n = e.beats-st["start"]
    jam = min(1.,max(0.,(11-s.since)/2))
    go = max(s.drive,jam)
    on = min(1.,.2+3*f.energy)
    whir = max(jam,s.storm*.8)
    st["click"] += b
    st["kick"] = 0. if e.kick else st["kick"]+b
    st["snare"] = 0. if e.snap else st["snare"]+b
    # A wide guitar attack punches the card. A sustained chord can
    # change colour without going silent between the two attacks.
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.15 and st["click"]>.34) or s.drop:
        st.update(click=0.,word=st["word"]+1,pitch=h.pitch)
        word = (int(h.pitch*509)+st["word"]*79+int(61*e.rumble))%256
        bits = (word >> (st["cell"]//2)) & 1
        st["cards"][1] = st["cards"][0]
        st["cards"][0] = (bits==st["cell"]%2)
        st["turn"] += 1.08 if st["word"]%3!=2 else -1.41
    strike = max(np.exp(-st["click"]/.50),.39*h.level)
    st["heat"] += (min(1.,e.rumble*.84+whir*.47)-st["heat"])*(1-np.exp(-b/.36))
    heat = min(1.,st["heat"]*f.knob["heat"])
    if 0<=a<4.5:
        # Two shutters unlock, the drum types a period, then gravity
        # pulls it along the sill, over the lip and away from the crowd.
        i,path,front = st["tray"]
        gap = .14+.57*min(1.,a*2)
        edge = (abs(abs(path)-gap)<.09)&front
        put(rgb,i,c["steel"],edge*min(1.,max(0.,(2.1-a)*2))*.87)
        if a>.55:
            u = max(0.,a-1.5)
            place = .215*u*u
            dot = np.clip((.135-abs(path-place))*32,0,1)
            put(rgb,i,c["paper"],dot*1.4)
            put(rgb,i,c["valve"],(abs(path-place)<.17)*.6)
        return
    resume = min(1.,max(0.,a-4.5)) if a>=0 else 1.
    way = -1 if f.pad["rewind"].held or st["act"]==2 else 1
    step = st["turn"]*(1-np.exp(-b/.14))
    st["turn"] -= step
    st["speed"] += ((.14+.67*whir+.23*e.crack)*way-st["speed"])*(1-np.exp(-b/.18))
    st["phase"] += (b*st["speed"]+way*step)*f.knob["spool"]
    spin = st["phase"]
    # The cabinets. A bank of hot valves expands from the bass end
    # of each column, broken by the handles of the steel drawers.
    i,row,front,x,outer = st["rack"]
    bank = row if n//16%2==0 else np.where(x>0,9-row,row)
    depth = np.where(front,1.,.28+.20*whir)
    handle = (row%1<.22)&outer
    hot = (bank<1.1+heat*6.3+1.5*jam)&(row%1>.37)
    lit = hot & (outer | (front & (whir>.55)))
    put(rgb,i,c["steel"],handle*depth*(.44+.34*go))
    put(rgb,i,c["valve"],lit*depth*(.32+.44*heat+.3*jam))
    # The feed rollers have visible teeth. Snare brings the carriage
    # back from the other end, one cabinet at a time.
    roll = np.clip(1.52-abs(row-10*st["kick"])*.84,0,1)
    back = np.clip(1.45-abs(9-row-13*st["snare"])*.78,0,1)
    chosen = (x>0)==bool(n//2%2)
    put(rgb,i,c["alarm"],roll*depth*go)
    put(rgb,i,c["paper"],back*depth*go*(.28+.64*chosen))
    # Tape comes off the upper reels at a different speed to the
    # return loop. A snare tightens the slack in the lower pair.
    i,d,x,top = st["tape"]
    tape = np.cos(8*d+np.where(top,spin*2,-spin)*x)>.43
    pull = np.where(top,e.thump,e.crack)
    put(rgb,i,c["steel"],tape*(d<.42+heat+.4*jam)*(.27+.42*go))
    put(rgb,i,c["valve"],(d<.12+1.45*pull)*(~tape)*(.38+.59*go))
    rgb *= 1-.19*strike
    # Stamped wheels. The spokes slip against each other on rewind.
    i,angle,r,x,cross = st["reel"]
    phase = spin*x if st["act"]!=2 else np.where(x>0,spin,-spin*.54)
    spoke = np.cos(2*angle+phase)>.08
    vane = np.cos(angle+phase*.5)>.66
    rim = (r>.096)&~cross
    put(rgb,i,c["steel"],rim*(.26+.19*heat))
    put(rgb,i,c["valve"],spoke*(.84+.46*whir))
    put(rgb,i,c["paper"],(vane | (cross & (r<.024)))*(.46+.63*strike))
    build = .14+.86*min(1.,max(0.,s.togo/8))
    rgb *= s.light*build*(1+.35*jam)
    # Lamps. The accented white pins turn red as the
    # punched card is fed down into the register for the next chord.
    i,col,u,top,x = st["reader"]
    holes = st["cards"][(~top).astype(int),col]
    slot = (u>.11)&(u<.84)
    # The read head steps between four banks with the guitar.
    # Leave a bank empty behind it, so the change reads at a distance.
    bank = col//4
    head = (st["word"]*(1 if n//8%2 else -1))%4
    if jam<.1:
        slot &= (bank!=(head+1)%4) | top
    pin = (col%4==st["word"]%4)
    put(rgb,i,c["valve"],slot*holes*(.66+.38*go)*s.hero_light)
    put(rgb,i,c["paper"],slot*(pin | ((holes>0)&top))*strike*s.hero_light)
    put(rgb,i,c["paper"],(bank==head)*top*strike*.95*s.hero_light)
    put(rgb,i,c["alarm"],(~slot)*jam*(.48+.44*heat))
    rgb *= on*(.28+.72*resume)
