"""An eight-bit tape reader spits back the lead in poison-green punches across the
front. The kick slams two red jaws, bass pulls a length of old yellow paper through
them, and the snare knocks black scraps into the hopper. At the drop four rows jam
in the teeth until the paper tears. The loose ends whip around the posts. The next
jam reads in reverse, then the reader tries both ends of the tape at once."""
import numpy as np
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title": "8 Bit Bitch - Spor remix", "artist": "Evol Intent/Spor", "bpm": 173, "seconds": 365}
SWATCHES = {"paper": "#d38620", "edge": "#ffce54", "bit": "#93ff00",
            "jaw": "#ff0936", "jam": "#ff39a5", "spark": "#e6ffc0"}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    reader = []
    for k in (3,1,2,0):
        i = cube.paths[k]
        track = np.clip((x[i]+.887)*8/1.774,0,7.999)
        reader.append((i,track.astype(int),track%1))
    i = np.concatenate([cube.paths[k] for k in (4,5,6,7)])
    # The two front sides are the infeed and outfeed. The rear carries torn ends.
    reel = (i,x[i],y[i],z[i],g.lane[i].astype(np.float32))
    i = np.concatenate([cube.paths[k] for k in (8,9,10,11)])
    chute = (i,x[i],y[i],z[i],g.lane[i].astype(np.float32))
    i = np.flatnonzero(cube.corners)
    die = (i,x[i],y[i],z[i],cube.diagonals[i])
    return dict(score=Score(),lead=Hero("lead",280,1470),motor=Hero("bass",43,215),
                reel=reel,chute=chute,die=die,reader=reader,
                words=np.array([((n>>np.arange(8))&1) for n in range(256)],np.float32),
                rows=[0x89,0x51,0xa4,0x4a],clock=0.,kick=9.,snap=9.,note=9.,bass=9.,
                tooth=0,feed=0.,turn=0,hit=0,first=0,code=0x89,pin=1,jam=[],cursor=0,
                detent=0.,loose=9.,voice=0.)


def ink(rgb,i,c,mask,gain):
    j = i[mask]
    for k in range(3):
        rgb[j,k] += c[k]*gain


def render(f,rgb):
    st,c = f.state,f.colour
    h,b = st["lead"],st["motor"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    b.hear(f.audio,e,f.dt,s.span)
    if f.discontinuity:
        st.update(clock=0.,kick=9.,snap=9.,note=9.,bass=9.,first=0,detent=0.,feed=0.,
                  jam=[],cursor=0,loose=9.,rows=[0x89,0x51,0xa4,0x4a])
    st["clock"] += dt
    if s.drop:
        st.update(first=e.beats,jam=st["rows"][:4],cursor=0,loose=0.,kick=0.,snap=0.)
    beat = e.beats-st["first"]
    block = beat//8
    act = (s.scene+s.drops)%4
    # The second roll goes through backwards. A fresh snarl every other phrase
    # in the hardest stretch lasts only a pair of beats.
    backwards = (s.drops==2) ^ (block%2==1)
    if e.beat and beat%64==48 and s.storm>.7 and s.drive>.7:
        st.update(jam=st["rows"][:4],cursor=0,loose=2.)
    st["loose"] += dt
    jam = st["loose"]<4
    rip = np.clip((st["loose"]-4)/2,0,1)*np.clip((12-st["loose"])/4,0,1)
    burst = np.clip((12-s.since)/3,0,1)
    go = max(s.drive,burst)
    live = min(1.,3.7*f.energy)
    for key,on in (("kick",e.kick),("snap",e.snap),("bass",b.note),("note",h.note)):
        st[key] = 0. if on else st[key]+dt
    if e.kick:
        st["tooth"] ^= 1
    if e.snap:
        st["turn"] ^= 1
    step = h.note or b.note or e.kick or e.snap
    if step:
        st["hit"] += 1
        st["detent"] += -.29 if backwards else .29
        # Convert the pitch, jaw and tooth positions to a byte with three or four
        # open holes. Never feed an identical pair of rows into the reader.
        pin = min(7,int(8*h.pitch))
        if h.note and pin==st["pin"]:
            pin ^= 1
        if h.note or not h.on:
            st["pin"] = pin
        other = (pin+2+int(b.pitch*3))%8
        code = (1<<pin) | (1<<other) | (1<<((pin+5+st["turn"])%8))
        code |= 1<<((st["hit"]*3+st["tooth"])%8)
        if code==st["rows"][0]:
            code ^= 1<<((pin+1)%8)
        if jam:
            st["cursor"] += 1
        else:
            st["rows"] = [code]+st["rows"][:3]
    if jam:
        row = (0,1,2,3,2,1)[st["cursor"]%6]
        st["code"] = st["jam"][row]
        st["feed"] = row*.28
        st["detent"] = st["feed"]
    else:
        st["code"] = st["rows"][0]
        st["feed"] += (st["detent"]-st["feed"])*(1-np.exp(-dt/.084))
    st["voice"] += (max(b.level,e.rumble)-st["voice"])*(1-np.exp(-dt/.21))
    pull = st["voice"]
    t,kick,snap = st["clock"],st["kick"],st["snap"]
    # Dark, moving sprocket holes on two ribbons. The tear travels down one
    # side first, leaving its opposite number to curl up and lash back.
    i,x,y,z,lane = st["reel"]
    side = x if act%2 else -x
    whip = rip*np.sin(st["loose"]*3.35+side*1.9)
    along = y*side + .16*lane + .59*whip
    row = ((along+st["feed"])/.29)%1
    length = .29+.36*pull+.32*go+.38*burst
    centre = .36*np.sin(t*.59+side)+.17*(1-go)
    tape = (np.abs(along-centre)<length*.5) & ((z>0) | ((side>0)&(go>.55)&(block%2==1)) | (rip>.22))
    gap = (row>.27)&(row<.64)&(lane<.65)
    ink(rgb,i,c["paper"],tape&~gap,.51+.27*pull)
    ink(rgb,i,c["edge"],tape&(row<.11),.42+.32*go)
    if st["bass"]<.87:
        slit = np.abs(along-1.78*st["bass"]+.75)<.176
        ink(rgb,i,c["bit"],slit&gap,.82*go)
        ink(rgb,i,c["jaw"],slit&~gap,(.78-.61*st["bass"])*go)
    # Jaws close from the floor on alternate diagonals.
    if kick<1.05:
        height = -.65+1.28*np.sin(kick*2.95)
        jaw_side = x if st["tooth"] else -x
        die = (np.abs(y-height)<.22)&((jaw_side*z>0) | ((z>0)&(burst>.1)))
        ink(rgb,i,c["jaw"],die,(.47+.53*go)*(1-.65*kick))
    if snap<1.:
        shred = (np.abs(y-.86+1.74*snap+.23*lane)<.144)&(z>0)
        ink(rgb,i,c["jam"],shred,(.42+.48*go)*(1-.57*snap))
        rgb[i[shred&gap]] = 0
    # Outboard rollers take up the slack. The upper and lower rollers trade
    # jobs at the turn of a phrase. Black scraps tumble down the feed.
    i,x,y,z,lane = st["chute"]
    active = (y>0) if block%4<2 else (y<0)
    if burst or jam:
        active = (y>0) | (x>0)
    blade = np.abs(z-.69+.88*snap+.23*lane)<.26
    belt = ((z+st["feed"]*np.sign(x))%.56<.125)&active
    ink(rgb,i,c["jaw"],belt,(.31+.41*go))
    ink(rgb,i,c["jam"],blade&active&~belt,(.42+.34*go)*max(0.,1-.65*snap))
    if burst:
        ink(rgb,i,c["edge"],active&(np.abs(z-.55*np.sin(2*t+x))<.24),burst*.76)
    i,x,y,z,lace = st["die"]
    near = z>0
    latch = (x>0)==bool(st["tooth"])
    ink(rgb,i,c["jaw"],near&~lace&latch&((y<0)|(go>.5)),(.34+.49*e.thump)*(.55+.45*go))
    ink(rgb,i,c["jam"],near&lace&~latch,(.36+.57*e.crack)*go)
    if jam:
        ink(rgb,i,c["jam"],~lace&(near | (y>0)),.72)
    rgb *= live*s.light*min(1.,.18+.092*max(0.,s.togo))*(1-.19*h.shine)
    # Eight separate windows. The lead punches through one with a white core,
    # the snare ejects the previous row into the red hopper beneath it.
    pin = st["pin"]
    note = max(h.level,1-st["note"]*3.3)
    for j,(i,bit,u) in enumerate(st["reader"]):
        if j>=2 and not (burst or go>.6 and (j==2 or act==3)):
            continue
        slot = 7-bit if backwards ^ (j%2==1) else bit
        word = st["code"] if j==0 or jam else st["rows"][j]
        hole = st["words"][word,slot]>.5
        lip = (u>.18)&(u<.82)
        if j==0:
            torn = (np.abs(bit-3.5)<2.1*rip)&(slot!=pin)
            ink(rgb,i,c["paper"],~hole&lip&~torn,(.22+.13*go)*s.light*live)
            ink(rgb,i,c["bit"],hole&lip&~torn,(.61+.24*go+.17*burst)*live*s.hero_light)
            ink(rgb,i,c["spark"],(slot==pin)&lip,(.51+.49*note)*live*s.hero_light)
        elif j==1:
            ink(rgb,i,c["jaw"],~hole&lip&((slot%2==st["turn"])|(burst>.15)),(.36+.45*e.thump)*live*s.light)
            ink(rgb,i,c["bit"],hole&lip,(.73 if jam or s.drops>=3 and block%2 else .47*e.crack)*live*s.light)
        else:
            ink(rgb,i,c["jam" if jam else "paper"],hole&lip,(.43+.27*burst)*live*s.light)
    np.minimum(rgb,.92,out=rgb)
