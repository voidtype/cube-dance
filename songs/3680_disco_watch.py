"""A disco watch with a stuck pink hand. Twelve sapphires tick in the dark,
then the hook plays them like keys. The bass pulls the bracelet tight.
The kick breaks the clasp and the stones skate away from their settings.
In the break they click back in. The last drop gives each a mirror twin."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Hung Up", "artist": "Madonna", "bpm": 125.0, "seconds": 337}
SWATCHES = {"silk": "#ff0089", "stone": "#106aff", "ice": "#75edff", "diamond": "#fff0ff"}
KNOBS = {"wind": Knob(1.,.35,1.7), "carats": Knob(1.,.55,1.42)}
PADS = {"unclasp": Pad("fire","silk"), "mirror": Pad("toggle","ice")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    band=cube.rails & (abs(x)>abs(z))
    face=np.flatnonzero(~band&(z>0))
    links=np.flatnonzero(band)
    back=np.flatnonzero((z<0)&~band&~cube.corners)
    # Equal angles put twelve at the top, three halfway up the right post.
    hour=(np.arctan2(x,y)*(6/np.pi)).astype(np.float32)
    radius=np.maximum(abs(x),abs(y))
    return dict(score=Score(),hero=Hero("lead",300,1220),face=face,dial=hour[face],
                outer=radius[face]>.88,glass=z[face]>.89,facet=cube.diagonals[face],
                links=links,u=(.5-.65*z[links]),side=np.sign(x[links]),top=y[links]>0,
                back=back,reflection=hour[back],clock=0.,tick=9.,kick=9.,snap=9.,
                sweep=0.,stone=0,shimmer=np.zeros(12,np.float32),pitch=.5,note=9.,
                flip=1,turn=0,start=0,burst=99.,low=0.,spin=0.,hand=0.,jewels=0.)


def put(buf,col,amount):
    for row,ch in zip(buf,col):
        row+=ch*amount


def wrap(a):
    return a-12*np.rint(a/12)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",300,1220),clock=0.,tick=9.,kick=9.,snap=9.,sweep=0.,
                 stone=0,pitch=.5,note=9.,flip=1,turn=0,start=0,burst=99.,low=0.,
                 spin=0.,hand=0.,jewels=0.)
        v["shimmer"].fill(0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,dt=s.ear,f.dt/s.span
    if s.drop:
        v.update(turn=s.drops,start=e.beats,clock=0.,sweep=0.,spin=0.,hand=0.)
        if f.track and f.track.phrase:
            v["turn"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                          for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.25*s.span)
    v["clock"]+=dt
    v["burst"]=0. if s.drop or f.pad["unclasp"].pressed else v["burst"]+dt
    v["kick"]=0. if e.kick or s.drop else v["kick"]+dt
    v["snap"]=0. if e.snap else v["snap"]+dt
    v["tick"]=0. if e.beat else v["tick"]+dt
    if e.snap:
        v["flip"]*=-1
    t,k,q=v["clock"],v["kick"],v["snap"]
    n=e.beats-v["start"]
    swap=n//8%2
    double=n//16%2
    scene=s.scene%4
    age=v["burst"]
    open_=max(0.,min(1.,(10-age)/2))
    dance=max(open_,s.storm if v["turn"] else 0.)
    mirror=f.pad["mirror"].active ^ (v["turn"]>=2 or bool(double and scene==2))
    go=max(open_,s.drive)
    v["low"]+=(min(1.,e.rumble)-v["low"])*(1-np.exp(-dt/.10))
    low=v["low"]
    # Tick against the stop for the last two beats of each bar before
    # the release. After it, the hand takes the whole bar in one stroke.
    way=-1 if mirror else 1
    if e.beat and not s.drop:
        v["sweep"]+=way*(3 if dance>.59 else (1,1,1,-3)[n%4])*f.knob["wind"]
    v["hand"]+=(v["sweep"]-v["hand"])*(1-np.exp(-dt/(.13+.23*dance)))
    hand=v["hand"]+.27*np.sin(16*v["tick"])*np.exp(-4*v["tick"])
    v["spin"]+=dt*way*(.17+.68*low+.76*open_)*dance*f.knob["wind"]
    v["jewels"]+=(dance-v["jewels"])*(1-np.exp(-dt/.44))
    loose=v["jewels"]
    dial=v["dial"]
    # A held tone can turn a corner in pitch without a silent gap.
    # Latch one new setting on each attack, even on a repeated pitch.
    v["note"]+=dt
    shine=v["shimmer"]
    shine*=np.exp(-dt/.44)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.135 and v["note"]>.21) or s.drop:
        stone=int(round(10*h.pitch))+1
        if swap:
            stone=12-stone
        if stone==v["stone"]:
            stone=(stone+way)%12
        v.update(stone=stone,pitch=h.pitch,note=0.)
        shine[stone]=1.
    shine[v["stone"]]=max(shine[v["stone"]],h.level*.82)
    # The strap: opening links on the bass, pins out on a clap, a pair
    # of loose ends recoiling all the way to the rear on every downbeat.
    u,side,top=v["u"],v["side"],v["top"]
    strap=np.zeros((3,u.size),np.float32)
    length=4.2-1.18*low+.49*double
    link=u*length+.32*side*e.thump+.5*top
    dist=abs(link-np.rint(link))
    spans=(dist<.20)&(dist>.052)&((side>0)^top^bool(swap))
    put(strap,c["stone"],spans*(u<.56)*(.09+.67*go))
    recoil=np.where(top,q,k)
    tail=u-np.minimum(1.,recoil*1.47)
    loose_end=np.clip((.106+.06*open_-abs(tail))*20,0,1)*np.clip((.93-recoil)*3,0,1)
    put(strap,c["silk"],loose_end*(.26+.61*go))
    put(strap,c["ice"],loose_end*(abs(tail)<.043)*.78*go)
    hat=min(1.,3*e.air)*max(0.,1.-abs(f.audio.beat-.5)*5)
    put(strap,c["diamond"],(dist>.432)*hat*go*.52)
    rgb[v["links"]]=strap.T*(.29+.71*dance)
    # A reversed print in the glass, out of phase with the real hands.
    r=v["reflection"]
    ghost=abs(wrap(r+hand+1.1*low))
    echo=((ghost<.45+.43*low) | ((ghost>5.43)&mirror)) & (dance>.48)
    rgb[v["back"]]=c["stone"]*(echo*(.12+.43*go+.19*open_))[:,None]

    # The twelve stones lift off the dial in two strands. Sometimes
    # the inside strand winds back while the outside keeps going.
    watch=np.zeros((3,dial.size),np.float32)
    outer=v["outer"]
    drift=-v["spin"]
    if scene==1:
        drift=1.25*np.sin(t*1.57)*loose
    elif scene==2:
        drift=-2.5*loose*np.sin(t*.79)
    elif scene==3:
        drift=-v["spin"]+.62*low
    offset=dial-np.where(outer|bool(not (double or mirror)),drift,-drift)
    position=np.rint(offset)
    cell=position.astype(np.int32)%12
    d=abs(offset-position)
    size=(.093+.022*go+.061*open_)*f.knob["carats"]
    gem=np.clip((size-d)*20+.5,0,1)
    put(watch,c["stone"],gem*(.52+.20*go+.21*open_))
    put(watch,c["ice"],(d<.068)*v["glass"]*(.27+.32*e.thump))
    # The second hand has a broad ribbon tail. The clap cuts a fan of
    # pink facets from the other side and the kick splits the clasp at six.
    behind=wrap((hand-dial)*way)
    ribbon=np.clip((1.13+.86*go+.7*open_-behind)*1.6,0,1)*(behind>-.12)
    put(watch,c["silk"],ribbon*(outer|bool(dance>.61))*(.68+.29*go))
    put(watch,c["diamond"],(abs(behind)<.17)*(.52+.29*go))
    if mirror or scene==3:
        reflected=abs(wrap(dial+hand-6))
        put(watch,c["ice"],(reflected<.75+.78*low)*(.35+.44*dance)*~outer)
    radius=abs(dial)
    kick=abs(6-radius-2.55*min(1.,k*1.72))
    split=np.clip((.42+.31*low-kick)*8,0,1)*max(0.,1.-k)
    put(watch,c["silk"],split*go)
    fan=abs(wrap(dial-v["flip"]*(.23+3.2*q)))
    put(watch,c["ice"],(fan<.49+.24*e.crack)*go*max(0.,.87-q))
    put(watch,c["silk"],v["facet"]*(np.sign(dial)==v["flip"])*(.10+.63*low)*go*dance)
    if open_:
        flying=abs(wrap(dial+way*min(4.,age)*1.5))
        put(watch,c["silk"],((flying<1.32)|(flying>4.85))*open_*.7*~v["glass"])
    rgb[v["face"]]=watch.T
    rgb*=s.light*(.23+.77*min(1.,max(0.,s.togo/8)))*(1-.17*h.shine)
    # Hero goes last, casting a pale core with a large hot pink surround.
    jewel=shine[cell]*np.clip((.375-d)*13,0,1)*s.hero_light
    j=np.flatnonzero(jewel>.05)
    rgb[v["face"][j]]+=jewel[j,None]*(c["silk"]+(d[j]<.23)[:,None]*c["ice"])
    rgb*=min(.89,.32+3.1*f.energy)
    np.minimum(rgb,1.,out=rgb)
