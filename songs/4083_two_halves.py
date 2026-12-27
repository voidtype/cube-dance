"""Fall for You. Two halves of a ruby pendant slip down opposite strings
of pearls on April's voice. The bass stretches the thread and the clap
tugs the gold clasp. On the drop the halves lock together and a double
heartbeat turns the pearls rose. The second fall goes up to the ceiling.
The last chorus has two hearts, a beat apart."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Fall for You (feat. April) [Sandy Rivera's Classic Mix]", "artist": "Kings of Tomorrow", "bpm": 123.0, "seconds": 337}
SWATCHES = {"ruby": "#ff0049", "wine": "#ab0030", "pearl": "#ffe4cd",
            "rose": "#ff7195", "gold": "#ffa121"}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    front = np.flatnonzero(z>.765)
    x0,y0 = x[front],y[front]
    # Each string is four half-edges long. On the corner pieces blend
    # the distances along both incident beams so the beads turn the bend.
    path = np.where(abs(y0)>abs(x0),
                    np.where(y0<0,abs(x0),4-abs(x0)),2+y0)
    path[cube.corners[front]] = (2+np.sign(y0)+.48*(y0-np.sign(y0))
                                 +.48*np.sign(y0)*(1-abs(x0)))[cube.corners[front]]
    side = np.flatnonzero(cube.rails & (abs(x)>.77) & (z<=.765))
    return dict(hero=Hero("voice",270,960), score=Score(), front=front,
                path=path.astype(np.float32), sign=np.sign(x0), diag=cube.diagonals[front],
                side=side, back=.78-z[side], top=y[side]>0, right=x[side]>0,
                time=0.,start=0,drop=0,clap=9.,kick=9.,word=9.,slip=0.,pitch=.5,
                left=2.8,right_pos=2.4,low=0.,tug=1,light=0.,count=0)


def jewel(d,r):
    return np.clip((r-np.abs(d))*38+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",270,960),time=0.,start=0,drop=0,clap=9.,kick=9.,
                 word=9.,slip=0.,left=2.8,right_pos=2.4,low=0.,light=0.,count=0,tug=1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    v["word"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    if e.snap:
        v["tug"] *= -1
    if h.note:
        v.update(word=0.,pitch=h.pitch,slip=v["slip"]+.24+.34*h.pitch,count=v["count"]+1)
    if s.drop:
        v.update(start=e.beats,drop=s.drops,slip=0.,left=.13,right_pos=.13)
        if f.track and f.track.phrase:
            v["drop"] = max(s.drops,sum(
                p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.25*s.span))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.14))
    voice = max(np.exp(-v["word"]/.45),h.level)
    v["light"] += (voice-v["light"])*(1-np.exp(-dt/.18))
    n = e.beats-v["start"]
    swap, together, act = n//8%2,n//16%2,s.scene%4
    t, k, snap, low = v["time"],v["kick"],v["clap"],v["low"]
    joined = min(1.,max(0.,(12-s.since)/4))
    go = max(s.drive,joined)
    side = v["sign"]
    path = 4-v["path"] if v["drop"]==2 else v["path"]
    double = v["drop"]>=3 and (s.storm>.52 or joined)
    if double:
        path = 2*np.minimum(path,4-path)
    # One singer, two falling halves. A higher note slips further,
    # a pause lets the chains steal slowly upwards again.
    if v["word"]>1.6:
        v["slip"] = max(0.,v["slip"]-dt*.14)
    close = min(1.,max(0.,s.togo/8))
    for key,sign in (("left",-1),("right_pos",1)):
        lead = sign==(1-2*swap)
        offset = 0. if lead else (.26 if together else .84)
        step = (v["slip"]+offset)%3.6
        free = .74+2.42*(1-(step/3.6)**1.55)
        if act==2 and not lead:
            free = 3.95-free
        aim = .21+close*(free-.21)+.13*np.sin(1.24*t+sign)
        if joined:
            aim = .14+.32*(1-joined)
        v[key] += (aim-v[key])*(1-np.exp(-dt/(.16 if lead else .32)))
    centre = np.where(side<0,v["left"],v["right_pos"]).astype(np.float32)
    stretch = .18*low*np.sin(1.67*path+.48*t+side*.81)
    drag = .13*np.sin(2*t+side)*go
    d = path-centre-stretch*(1-joined)
    # Silk with spaces between graded pearls. Slack pools at the feet.
    spacing = (.52,.61,.44,.69)[act]
    along = (d+drag+stretch*.8)/spacing
    bead = (along-np.rint(along))*spacing
    radius = spacing*(.155+.062*low+.026*joined)
    strand = jewel(bead,radius)*(d>.30)
    line = (d>.25)*(v["diag"] | (path>3.86))
    soft = (.44+.31*go+.24*joined)*(1-.26*voice)
    cream = strand*soft
    gold = line*(.32+.38*low)
    red = np.zeros_like(path)
    pink = np.zeros_like(path)
    # The bass rolls a knot of larger beads towards the two halves.
    knot = jewel(path-(3.29-1.73*low+.24*side*(1-2*swap)),.21+.12*low)
    red += knot*go*(.48+.41*low)
    # Kick sends a double pulse from the heart, with a softer returning
    # beat. A clap pulls the two parts of the clasp away from one another.
    beat = min(k,1.3)
    pulse = jewel(path-.12-2.23*beat,.19+.14*low)
    echo = jewel(path+.48-2.23*beat,.11)
    strength = max(0.,1-k*.87)*go
    pink += pulse*strength
    red += (pulse+.71*echo)*strength
    clasp = abs((4-path)-(.19+1.49*min(1.,snap*1.42)))
    gold += jewel(clasp,.185+.092*(side*v["tug"]>0))*max(0.,1-snap)*go
    if joined:
        # A pink shock runs right back up the necklace. The two paths
        # meet at the clasp before the heartbeat returns to the centre.
        phase = s.since%4
        if double:
            phase = (s.since-(v["path"]>2)*.98)%4
        arc = path-2.15*(2-abs(2-phase))
        pink += jewel(arc,.33)*joined
        red += jewel(arc+.61,.29)*joined
        gold += strand*joined*.46
    # A second, shallower string falls around the shoulders and flicks
    # towards the back on the hi-hat. The lower chain jumps on the kick.
    z = v["back"]
    hat = min(1.,3.5*e.air)*max(0.,1-abs(f.audio.beat-.52)*5)
    shoulder = (z+.24*low-.22*min(snap,1.)+.19*v["right"])/.54
    chain = jewel(shoulder-np.rint(shoulder),.16+.05*joined)
    upper = v["top"] if v["drop"]!=2 else ~v["top"]
    grip = (z<.88+.64*low) & (upper | (v["right"]==bool(swap)) | bool(joined))
    back = c["gold"]*(chain*grip*go*(.41+.48*hat))[:,None]
    back += c["ruby"]*(jewel(z-1.85*beat,.34)*strength*(~upper))[:,None]
    dim = s.light*(.18+.82*close)
    alive = min(1.,.14+3*f.energy)
    rgb[v["side"]] += back*dim*alive
    body = (c["pearl"]*cream[:,None]+c["gold"]*gold[:,None]+
            c["ruby"]*red[:,None]+c["rose"]*pink[:,None])
    # Each new syllable catches a sharp facet, even after the join.
    flash = side*(1-2*(v["count"]%2))
    size = .30+.11*v["light"]+.21*joined+.075*low
    gem = jewel(d,size)
    bevel = jewel(abs(d)-size-.095,.038)
    facet = jewel(d-.13*flash-.14*(v["pitch"]-.5),.045+.052*voice)
    # The stone has a black setting so that the pearls cannot
    # wash out the outline, even on a simultaneous clap and kick.
    body *= ((1-jewel(d,size+.155))*dim)[:,None]
    ruby = c["ruby"] if go>.4 else c["wine"]
    stone = ruby*(gem*(.74+.42*voice))[:,None]+c["gold"]*bevel[:,None]
    stone += c["pearl"]*(facet*(.26+.79*voice+.21*joined))[:,None]
    rgb[v["front"]] += alive*(body+stone*s.hero_light*(.65+.35*close))
