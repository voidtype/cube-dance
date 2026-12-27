"""Looking through a frosted rear window. Nine orange heater wires show
at their two ends, the voice clears a slot and the snare spits sleet
against the top seal. At the drop the ice slips down, leaving two red
tail lamps shrinking away. They overtake on the next drop, pass through
a bend on the third, and separate into two cars on the last one."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Make It Clear", "artist":"Ivy Lab/Hydro/Frank H. Carter III./Lucy Annika",
        "bpm":174.0, "seconds":305}
SWATCHES = {"rime":"#adc9de","rain":"#41629d","wire":"#ff6909","brake":"#ff0612","glint":"#f9fcff"}
KNOBS = {"heater":Knob(1,.25,1.7), "distance":Knob(1,.56,1.36)}
PADS = {"defrost":Pad("fire","rime"), "brake":Pad("hold","brake")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    r=cube.rng
    post=np.flatnonzero(cube.posts & (z>0))
    hi=np.flatnonzero((~cube.posts)&(y>0)&(z>.76))
    lo=np.flatnonzero((~cube.posts)&(y<0)&(z>.76))
    road=np.flatnonzero((~cube.posts)&(abs(z)<=.76))
    # Ice clings in little clumps. Wires are equally spaced across the
    # glass, from the top of the front posts to the bottom.
    m=r.random(cube.n).astype(np.float32)
    level=(.77-y[post])*9/1.54
    ragged=.07*np.sin(35*y[post]+3*x[post])+.09*(m[post]-.5)
    return dict(rear=np.flatnonzero(cube.posts & (z<0)),score=Score(),hero=Hero("voice",310,980),post=post,hi=hi,lo=lo,road=road,
                x=x,y=y,z=z,m=m,level=level,rim=ragged,front=z>.76,
                clock=0.,start=0,count=0,slip=99.,heat=np.zeros(9,np.float32),
                row=4,pitch=.5,syllable=9.,kick=9.,slap=9.,low=0.,frost=1.,spray=0.,
                bend=0.,glide=0.,hand=1)


def add(rgb,i,tone,w):
    j=np.flatnonzero(w>.008)
    if j.size:
        idx=i[j]
        vals=w[j].astype(np.float32)
        for channel in range(3):
            rgb[idx,channel]+=vals*tone[channel]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,980),start=0,count=0,slip=99.,row=4,
                 syllable=9.,kick=9.,slap=9.,low=0.,frost=1.,spray=0.,glide=0.)
        v["heat"].fill(0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["clock"]+=b
    t=v["clock"]
    v["slip"]+=b
    if s.drop or f.pad["defrost"].pressed:
        v.update(start=e.beats,count=v["count"]+1,slip=0.,frost=1.,glide=0.)
        if s.drop and f.track and f.track.phrase:
            v["count"]=max(v["count"],sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.25*s.span))
    n=e.beats-v["start"]
    a=v["slip"]
    thaw=max(0.,min(1.,(15-a)/5))
    go=max(thaw,s.drive)
    night=max(thaw,min(1.,s.storm*1.4)) if v["count"] else 0.
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["slap"]=0. if e.snap else v["slap"]+b
    if e.snap:
        v["hand"]*=-1
    v["syllable"]+=b
    if h.note or (h.on and v["syllable"]>.39 and abs(h.pitch-v["pitch"])>.16):
        v.update(row=round(8*(1-h.pitch)),pitch=h.pitch,syllable=0.)
    word=max(h.level,np.exp(-v["syllable"]/.54))
    v["heat"]*=np.exp(-b/6)
    v["heat"][v["row"]]=max(word,v["heat"][v["row"]])
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.17))
    low=v["low"]
    k,slap=v["kick"],v["slap"]
    v["glide"]+=b*(.28+.55*go+.48*low)
    drift=v["glide"]
    if 3.5<a<=3.6+b:
        v["frost"]=0.
    elif a>3.6:
        goal=1-.91*night
        v["frost"]+=(goal-v["frost"])*(1-np.exp(-b/5))
    # A common leading edge to the slipping sheet. On successive
    # drops peel one edge first, then shear the sheet through a bend.
    i=v["post"]
    x,z=v["x"][i],v["z"][i]
    tilt=(0.,.58,-.51,.82)[(v["count"]-1)%4]
    fall=min(11.,.91*a*a) if a<3.6 else 0.
    line=v["level"]-fall+tilt*x*min(fall,1.)
    row=np.clip(np.floor(line),0,8).astype(int)
    d=line-row-.5
    slot=v["heat"][row]
    before=max(0.,min(1.,(24-s.togo)/24))
    opening=(.051+.19*slot+.10*low+.10*before)*f.knob["heater"]
    ice=(abs(d+v["rim"])>opening)&(line>=0)&(line<9)
    weight=np.where((z>.91)|(thaw>.1),1.,.11)
    clump=.54+.40*v["m"][i]
    level=(.39+.24*go+.19*thaw)*weight
    add(rgb,i,c["rime"],ice*clump*level*v["frost"])
    heated=(abs(d)<.052+.043*slot)&(line>=0)&(line<9)
    add(rgb,i,c["wire"],heated*(.29+.62*slot+.19*low)*weight*v["frost"])
    if a<3.6:
        add(rgb,i,c["glint"],(abs(line-.56)<.83)*weight*.75)
    # Long streaks of tail light caught in the wet edges of the glass.
    # The bass works the reflections up and down, leaving a dark gap.
    wet=(9-v["level"])+.29*x*np.sin(t*1.57)
    length=(.55+3.35*low+1.55*e.thump)*(.37+.69*night)
    add(rgb,i,c["brake"],(wet<length)*(wet>.21)*weight*(.22+.72*go))
    water=(v["level"]+.41*x-drift*2.1)
    add(rgb,i,c["rain"],(abs(water-3*np.rint(water/3))<.32)*weight*(.36+.45*night))
    # A snare slaps sleet diagonally across the top seal. It comes
    # from both sides in the faster sections.
    j=v["hi"]
    x,z=v["x"][j],v["z"][j]
    mix=np.where((z>.91)|(thaw>.1),1.,.10)
    pos=x*v["hand"] if n//8%2 else 2*abs(x)-1
    spray=abs(pos+.88-2.18*slap)<.5
    fringe=np.sin(x*14+t*.78+2*z)+v["m"][j]*.84
    ice=(fringe>.49)&(abs(x)>.13+.48*low)
    add(rgb,j,c["rime"],ice*mix*v["frost"]*(.36+.22*go))
    add(rgb,j,c["glint"],spray*mix*(.4+.55*v["m"][j])*max(0.,1-.79*slap)*(.45+.46*go))
    add(rgb,j,c["rain"],(abs(x-.48*np.sin(t*.68))<.31)*mix*(.48+.44*low))
    # The roadside slides in perspective on the depth rails. The kick
    # flings back a red reflection and a pair of white road markers.
    j=v["road"]
    z,y=v["z"][j],v["y"][j]
    speed=drift*(1 if n//16%2 else -1)
    lane=1.61*z-speed+.34*np.sign(v["x"][j])
    dash=abs(lane-np.rint(lane))<.09+.045*low
    add(rgb,j,c["rain"],dash*(.47+.43*go))
    add(rgb,j,c["brake"],(abs(z-.77+2.25*k)<.35)*(y<0)*go)
    add(rgb,j,c["rime"],(abs(z+.77-2.2*k)<.21)*(y>0)*go*.61)
    # Red lamps on the sill. They close to a pair of pinpoints or
    # accelerate apart, then the moving car ahead brakes on low hits.
    j=v["lo"]
    x,z=v["x"][j],v["z"][j]
    speed=min(1.,a/8)
    path=(v["count"]-1)%4
    gap=.82-.64*(1-(1-speed)**2)
    if path==1:
        gap=.15+.65*speed**.65
    if a>8:
        gap=.38+.17*np.sin(t*.54)+.11*low
    centre=.15*np.sin(t*.78) if path!=2 else .29*np.sin(a*1.18)
    radius=abs(x-centre)
    gap=max(.14,min(.82,gap*f.knob["distance"]))
    foot=max(e.thump,float(f.pad["brake"].held))
    dist=abs(radius-gap)
    if path==3 and night>.4:
        dist=np.minimum(dist,abs(radius-.84+.22*np.sin(t*.79)))
    lights=.21+.79*night
    size=.062+.067*gap+.105*foot
    add(rgb,j,c["brake"],(dist<size)*lights*(.86+.5*foot))
    add(rgb,j,c["wire"],(dist<.045)*lights*(.49+.25*foot))
    glimmer=(radius>.11)&(radius<.14+.28*low)&(dist>size+.13)
    add(rgb,j,c["rain"],glimmer*(.53-.44*night))
    splash=abs(radius-.87+1.47*k)<.23
    add(rgb,j,c["rime"],splash*max(0.,1-k)*go*(.57-.38*night))
    if thaw:
        add(rgb,j,c["brake"],(dist<.21)*thaw*.49)
        # Two long red streaks remain on the wet road as the ice
        # clears. The moving lamps leave broken white rims behind.
        back=v["road"]
        depth=v["z"][back]
        track=(v["y"][back]<0)&(depth>-.5+.27*np.sin(1.57*t))
        add(rgb,back,c["brake"],track*thaw*.86)
        add(rgb,back,c["rime"],track*(abs(lane-np.rint(lane))<.14)*thaw*.61)
        shine=(abs(wet-5.2-.83*np.sin(t*1.57+v["x"][i]))<1.08)
        add(rgb,i,c["rime"],shine*thaw*(1-v["frost"])*.78)
    # A few isolated beads trail down the cold glass behind the car.
    j=v["rear"]
    bead=v["y"][j]+.63*drift+.29*v["x"][j]
    add(rgb,j,c["rain"],(abs(bead-np.rint(bead))<.10)*(.44+.32*low))
    rgb*=(.89+.30*thaw)*s.light*(.25+.75*max(0.,min(1.,s.togo/8)))*(1-.12*h.shine)
    # The singer clears one entire band. The orange filament jumps
    # to the next pitch while the last thawed bands stay dark.
    pin=abs(v["level"]-v["row"]-.5)
    chosen=(pin<.54)&(v["z"][i]>0)
    rgb[i[chosen]]*=.14
    add(rgb,i,c["wire"],chosen*s.hero_light*(.47+.63*word))
    add(rgb,i,c["glint"],(pin<.19)*chosen*s.hero_light*word*.76)
    rgb*=min(1.,3.7*f.energy)
