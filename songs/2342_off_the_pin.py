"""Live Your Life. Three iron wheels drive one little copper cog at the
upper left. Michelle lifts it off its axle a syllable at a time. It finally
jumps free and bowls around the front, spitting teeth down the side rails.
Next it races its twin, hops between the top and bottom tracks, then takes
the other gears with it. In the break it hangs by one last tooth."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Live Your Life (Original Mix) - TR415","artist":"Jason Chance/Michelle Weeks",
        "bpm":123.0,"seconds":369}
SWATCHES = {"iron":"#22608d","steel":"#52afff","copper":"#de5010",
            "sunset":"#ff7005","brass":"#ffbe42","glint":"#ffe2ac"}
KNOBS = {"teeth":Knob(1.,.62,1.38),"coast":Knob(1.,.4,1.85)}
PADS = {"unpin":Pad("fire","sunset"),"clutch":Pad("hold","steel")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    front = np.flatnonzero(z>.785)
    # One unit per edge. The four axle positions are integers.
    a,b = x[front],y[front]
    u,v = a/np.maximum(abs(a),abs(b)),b/np.maximum(abs(a),abs(b))
    path = np.where(v>=abs(u),1+u,np.where(u>=abs(v),3-v,np.where(v<=-abs(u),5-u,7+v)))*.5
    axle = np.rint(path)
    along = path-axle
    lane = (.47*(1-np.maximum(abs(a),abs(b)))+.039*cube.diagonals[front]).astype('f')
    depth = np.flatnonzero(cube.rails & (abs(z)<.785))
    back = np.flatnonzero((z<-.8)&(cube.posts | (cube.rails & (y<0))))
    return dict(score=Score(),vocal=Hero("voice",300,1140),front=front,path=path,
                along=along,gear=axle.astype(int)%4,lane=lane,brace=cube.diagonals[front],
                depth=depth,d=z[depth],pair=x[depth]*y[depth]>0,roof=y[depth]>0,
                back=back,track=np.where(cube.posts[back],y[back],x[back]),side=x[back]>0,
                **start())


def start():
    return dict(t=0.,turn=0.,goal=0.,travel=0.,tilt=0.,tooth=0,roll=0.,
                kick=9.,slap=9.,note=9.,pitch=.5,burst=99.,base=0,run=0,low=0.,slot=-1)


def draw(rgb,i,col,p):
    j = np.flatnonzero(p>.009)
    rgb[i[j]] += col*p[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(**start(),vocal=Hero("voice",300,1140))
    h = st["vocal"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["t"] += b
    st["note"] += b
    st["burst"] += b
    if s.drop or f.pad["unpin"].pressed:
        run = s.drops or 1
        if s.drop and f.track and f.track.phrase:
            run = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                      for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0.))
        st.update(burst=0.,travel=0.,base=e.beats,run=max(1,run),roll=0.)
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.16 and st["note"]>.28):
        st.update(note=0.,pitch=h.pitch,tooth=st["tooth"]+1)
        st["tilt"] = .15+.26*h.pitch
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["slap"] = 0. if e.snap else st["slap"]+b
    st["low"] += (max(e.rumble,f.audio.bass)-st["low"])*(1-np.exp(-b/.105))
    n = e.beats-st["base"]
    reply,flip,act = n//8%2,n//16%2,n//32%4
    t,k,clap,low = st["t"],st["kick"],st["slap"],st["low"]
    age = st["burst"]
    burst = min(1.,max(0.,(10-age)/2))
    go = max(s.drive,burst)
    loose = burst or (st["run"] and s.calm<5 and s.togo>12 and go>.38)
    mode = (st["run"]-1+act)%4
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    voice = max(h.level*.87,np.exp(-st["note"]/.43))
    hat = min(1.,e.air*2.7)*max(0.,1.-abs(phase-.51)*5)
    # A kick moves the train a whole tooth, bass between kicks a fraction.
    slot = int(phase*4)
    if e.kick:
        st["goal"] += 1.
    elif slot!=st["slot"] and slot and low>.18:
        st["goal"] += .33*low
    st["slot"] = slot
    st["turn"] += (st["goal"]-st["turn"])*(1-np.exp(-b/.13))
    st["tilt"] *= np.exp(-b/.58)
    way = (-1 if f.reverse else 1)*(not f.pad["clutch"].held and not f.freeze)
    speed = .29+.26*low+.44*e.thump+.32*st["tilt"]
    st["travel"] += b*speed*f.knob["coast"]*way
    st["roll"] += b*way*(.25+.72*go+1.34*burst)
    travel = st["travel"]
    # The return belt goes taut on bass. The high taps chip tiny sparks
    # out of the upper bearings, away from the bigger snare stroke.
    j = st["back"]
    u = st["track"]
    band = np.cos((7+3*flip)*u+st["turn"]*1.4)
    draw(rgb,j,c["iron"],(band>.76-.29*low)*(st["side"]==bool(reply))*(.35+.55*low)*go)
    j = st["depth"]
    u,top = st["d"],st["roof"]
    jet = abs(u-(.88-2.45*clap))
    draw(rgb,j,c["brass"],(jet<.25)*max(0.,1-clap)*(.27+.45*go))
    draw(rgb,j,c["glint"],(np.cos(u*21+reply*3)>.18)*top*hat*.47)
    taper = np.cos(u*10+np.where(st["pair"],1.,-1.)*st["roll"]*3)
    draw(rgb,j,c["steel"],(taper>.57)*(st["pair"]==bool(flip))*(.23+.43*low)*go)
    if burst:
        draw(rgb,j,c["sunset"],(taper<-.3)*burst*.69)
    # The three iron wheels mesh with opposite handedness. Kick squeezes
    # the lower two into contact. Clap shears the teeth along the top.
    i,g,d = st["front"],st["gear"],st["along"]
    lane = st["lane"]
    sign = np.where(g%2==0,1.,-1.).astype('f')
    span = .24+.17*low+.09*burst+.14*e.thump*(g>=2)
    if s.calm>5 and not burst:
        span = .18+.08*np.cos(t*.49+g)
    slip = .34*e.crack*(g<2) + (.2*low if reply else 0.)
    q = d+lane*np.sign(d)
    if loose and mode==3:
        q = (st["path"]-travel+.5)%1.-.5+lane*np.sign(d)
    spin = st["turn"]*.51+st["roll"]*(.32 if loose else .06)
    tooth = np.cos(6.283*(q*(6+flip)+sign*(spin+slip)))
    ring = ((g!=0)|bool(loose))&(abs(q)<span)
    rim = abs(q)<.068
    mesh = ring & ~rim & (tooth>1.-.99*f.knob["teeth"])
    draw(rgb,i,c["iron"],mesh*(.62+.38*go))
    draw(rgb,i,c["steel"],mesh*(.17+.34*low+.19*burst))
    draw(rgb,i,c["steel"],rim*ring*(st["brace"]^bool(reply))*(.37+.35*e.thump))
    slam = abs(abs(d)-min(.46,k*.8))
    draw(rgb,i,c["brass"],(slam<.123)*(g>=2)*go*max(0.,.78-k*.81))
    swipe = abs(st["path"]-min(1.,clap*1.77))
    draw(rgb,i,c["glint"],(swipe<.19)*max(0.,1.-clap)*(.31+.42*go))
    rgb *= s.light*min(1.,max(.13,s.togo/9))*(1-.25*voice)
    # A hollow centre, a solid copper tyre and cut brass teeth. Each
    # syllable rocks the centre out of true and lights the leading arc.
    if loose:
        pos = travel+.35*st["tilt"]
        if mode==2:
            pos = .5+.45*np.sin(travel*3.14)+2*(n//2%2)
        centres = [pos]
        if mode==1:
            centres.append(-pos)
        if mode==3:
            centres += [pos+1,pos+2,pos+3]
    else:
        centres = [(.08*np.sin(t*.86)+st["tilt"])*(1 if st["tooth"]%2 else -1)]
    for j,centre in enumerate(centres):
        delta = (st["path"]-centre+2)%4-2
        radius = .29+.13*voice+.13*burst if loose else .19+.13*voice
        if len(centres)>2:
            radius *= .65
        off = abs(delta)+.78*lane
        cut = np.cos(6.283*(delta*7+st["roll"]+lane*2))>.2
        hub = (off<.09)&(off>.038)
        shell = (off>.113)&(off<radius)
        bright = (off<radius+.09)&cut&(off>=radius-.045)
        rgb[i[off<radius+.09]] *= .12
        draw(rgb,i,c["copper" if not loose else "sunset"],shell*(.81+.24*burst)*s.hero_light)
        draw(rgb,i,c["brass"],(bright|hub)*(.58+.32*voice)*s.hero_light)
        draw(rgb,i,c["glint"],shell*(delta>0)*voice*.54*s.hero_light)
    np.minimum(rgb,1.,out=rgb)
    rgb *= min(.89,.22+f.energy*3.6)
