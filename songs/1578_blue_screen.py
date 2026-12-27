"""Out The Blue, a live chroma-key trick. Against a studio blue backing a top
hat hops on the snare, a match strikes on the kick and a brass teapot pours
to the bass. Alice's syllables move the invisible hand between the props.
The first chorus keys in a moving orange sky, exposing the operator in blue
from hat to boots. On the second take the hat jumps to the other hand and
a second blue glove reaches out of the sunset to steal the pot."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Out The Blue - Radio Edit","artist":"Sub Focus, Alice Gold","bpm":174.0,"seconds":198}
SWATCHES = {"studio":"#063bff","sky":"#ff5403","brass":"#ffb926",
            "silk":"#ffedf2","felt":"#fc1d57","glove":"#09bcff"}
KNOBS = {"pour":Knob(1,.25,1.6),"reach":Knob(1,.4,1.45)}
PADS = {"swap":Pad("fire","brass"),"reveal":Pad("hold","sky")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    rear = np.flatnonzero(z<-.98)
    sides = np.flatnonzero(cube.rails & (np.abs(z)<.98))
    posts = np.flatnonzero(cube.posts & (z>0))
    corners = np.flatnonzero(cube.corners & (z>0))
    rails = np.flatnonzero(cube.rails & (z>.98))
    # Each front chord can draw a different part of a prop.
    return dict(score=Score(),hero=Hero("voice",340,1120),rear=rear,sides=sides,
                top=rails[y[rails]>0],base=rails[y[rails]<0],p=posts,cap=corners,
                x=x,y=y,z=z,lace=cube.diagonals[corners],
                skyline=y[rear]+.44*x[rear],rim=(np.abs(x[rear])>1.19)|(np.abs(y[rear])>1.19),
                clock=0.,start=0,take=0,step=0,pitch=.45,voice=9.,slap=9.,kick=9.,
                hat=0.,hand=-.2,low=0.,key=0.,steam=0.,flip=1)


def ink(rgb,i,tone,amount):
    j = np.flatnonzero(amount>.01)
    rgb[i[j]] += amount[j,None]*tone


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",340,1120),clock=0.,start=0,take=0,step=0,voice=9.,
                  slap=9.,kick=9.,hat=0.,hand=-.2,low=0.,key=0.,steam=0.,flip=1)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    st["clock"] += db
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+db
    st["slap"] = 0. if e.snap else st["slap"]+db
    st["voice"] += db
    st["low"] += (min(1.,e.rumble)-st["low"])*(1-np.exp(-db/.18))
    if s.drop:
        st.update(start=e.beats,take=s.drops,key=1.,step=0)
        if f.track and f.track.phrase:
            st["take"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-st["start"]
    act,reverse,duet = n//32%3,n//8%2,n//16%2
    if f.pad["swap"].pressed:
        st["flip"] *= -1
    if h.note or (h.on and st["voice"]>.34 and abs(st["pitch"]-h.pitch)>.19):
        st.update(voice=0.,pitch=h.pitch,step=st["step"]+1)
    t,k,slap,low = st["clock"],st["kick"],st["slap"],st["low"]
    second = st["take"]>=2
    side = st["flip"]*(-1 if second ^ bool(duet) else 1)
    catch = st["step"]%3
    loud = np.exp(-st["voice"]/.58)
    voice = max(loud,.86*h.level)
    fan = np.clip((12-s.since)/4,0,1)
    go = max(s.drive,fan)
    # The key stays in while the drums run after the short first chorus.
    target = max(fan,float(f.pad["reveal"].held),
                 float(s.drops>0 and s.calm<4 and s.togo>12)*(.62+.38*s.storm))
    st["key"] += (target-st["key"])*(1-np.exp(-db/.68))
    key = st["key"]
    x,y,z = st["x"],st["y"],st["z"]
    # Flat blue cyclorama. Moving slits of burnt orange sky cross it after
    # the cut. The second sky folds inwards from the upper corners.
    i = st["rear"]
    sky = st["skyline"] if not second else np.abs(st["skyline"])-.52
    cloud = np.sin(4.1*sky+t*(.62+.24*act))
    ink(rgb,i,c["studio"],(.066+.047*st["rim"])*(1-key))
    ink(rgb,i,c["sky"],(cloud>.74)*key*(.26+.27*fan))
    i = st["sides"]
    wings = np.abs(z[i]-.48*np.sin(t*.76+x[i]+.6*y[i]))
    ink(rgb,i,c["studio"],(wings<.18)*(.25+.21*go)*(1-key))
    ink(rgb,i,c["sky"],(wings<.24+.26*fan)*key*(.58+.31*fan))

    # Silk hat, narrow crown on the top chord, broad brim underneath.
    # The snare flips the brim and kicks the hat across the set.
    i = st["top"]
    toss = np.sin(np.pi*min(1.,slap))
    aim = side*(.38*np.sin(t*.42)+.21*(1-2*reverse))+.25*toss*(1-2*reverse)
    st["hat"] += (aim-st["hat"])*(1-np.exp(-db/.15))
    d = np.abs(x[i]-st["hat"])
    brim = (y[i]<1.15) ^ bool(toss>.62)
    hat = d<np.where(brim,.53+.16*toss,.28)
    ink(rgb,i,c["studio"],hat*(.92+.08*go))
    ink(rgb,i,c["silk"],(d<.30)*(z[i]<1.15)*(.23+.53*e.crack))
    ink(rgb,i,c["brass"],(d<.08)*(.52+voice*(catch==0)))
    ink(rgb,i,c["sky"],(d>.68)*key*(.53+.36*e.crack))
    # The match is struck along the floor. Its head drags a strip of
    # burning phosphorus backwards. The stick itself lags the flame.
    i = st["base"]
    way = side*(1-2*reverse)
    travel = min(1.,k*1.39)
    tip = -.72+1.38*(1-(1-travel)**2)-.31*(1-np.exp(-k))
    behind = tip-way*x[i]
    flame = .13+.25*e.thump+.12*voice*(catch==2)
    ink(rgb,i,c["brass"],(behind>.19)*(behind<.89)*(y[i]<-1.15)*.80)
    ink(rgb,i,c["felt"],(behind>0)*(behind<.34+.48*e.thump)*(.52+.37*go))
    ink(rgb,i,c["sky"],(np.abs(behind)<flame+.12)*(.58+.37*go))
    ink(rgb,i,c["silk"],(np.abs(behind)<.68*flame)*(.44+.49*go))

    # The pot has a separate lid, hollow handle on the outside chord and a
    # rising spout on the inside. The longer the bass holds, the further
    # the stream reaches and the lower the operator has to catch it.
    i = st["p"]
    pot = x[i]*side>0
    outer = np.abs(x[i])>1.15
    height = .29+.28*np.sin(.64*t)+.18*voice-.20*low
    v = y[i]-height
    bowl = (np.abs(v)<.23) & (~outer | (np.abs(v)>.14))
    spout = (~outer) & (v>.17) & (v<.35+.18*low)
    lid = (v>.29) & (v<.36) & outer
    ink(rgb,i,c["brass"],pot*(bowl|spout|lid)*.94)
    st["steam"] += db*(.65+1.9*low)
    stream = (v<-.33) & (v>-.4-1.12*low*f.knob["pour"]) & ~outer
    drops = np.sin(v*16+st["steam"]*4)>-.14
    ink(rgb,i,c["felt"],pot*stream*drops*(.55+.4*go))
    ink(rgb,i,c["silk"],pot*lid*(.43+.55*voice))

    # A head, a coat with a split hem and two boots emerge in the negative
    # space left by the orange sky. Each syllable throws the cuff towards
    # the chosen prop. Higher notes lift the hand a little further.
    target = (.70,height,-.72)[catch]+.35*(st["pitch"]-.5)
    st["hand"] += (target*f.knob["reach"]-st["hand"])*(1-np.exp(-db/.16))
    hand = np.clip(st["hand"],-.86,.86)
    bob = .17*e.thump-.12*e.crack
    body = y[i]-bob
    person = ((body>.53)&(body<.88)) | ((body<.33)&(body>-.25)) | ((body<-.49)&outer)
    sky = (~person) & (~pot) & (np.abs(y[i]-hand)>.25)
    ink(rgb,i,c["sky"],sky*key*.96)
    ink(rgb,i,c["studio"],(~pot)*person*(.095+.90*key))
    i = st["cap"]
    upper,lace = y[i]>0,st["lace"]
    ink(rgb,i,c["sky"],(~lace)*key*(.57+.31*fan))
    ink(rgb,i,c["felt"],lace*upper*(x[i]*way>0)*(.16+.81*e.crack))
    ink(rgb,i,c["brass"],lace*(~upper)*(.09+.75*e.thump))
    build = .22+.78*np.clip(s.togo/8,0,1)
    rgb *= s.light*build
    i = st["p"]
    grasp = np.abs(y[i]-hand)
    hold = (~pot) | (pot & outer & (second or act==1))
    ink(rgb,i,c["glove"],hold*(grasp<.16+.14*voice)*(.32+.65*voice)*s.hero_light)
    ink(rgb,i,c["silk"],hold*(np.abs(y[i]-hand+.19)<.058)*voice*s.hero_light)
    rgb *= min(1.,.19+3*f.energy)
