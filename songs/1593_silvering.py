"""See Your Face. A drop of silver salts in a sepia flask. A ragged
meniscus climbs out of the left corner and the singer finds her reflection
in it, first an eye, then moving lips. A kick rocks the liquid under her.
The gap closes on the drop. Both sides turn rose gold and two profiles
sing into the space between them. The answering face comes in late on the
return, then they blink together and their reflections trade places.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "See Your Face", "artist": "Total Science, Riya", "bpm": 174.0, "seconds": 302}
SWATCHES = {"sepia": "#b04918", "silver": "#eee5d4", "mirror": "#94869e",
            "rose": "#ff5246", "lip": "#ff0c40", "gold": "#ffae5a"}
KNOBS = {"smile": Knob(1,.4,1.8), "swell": Knob(1,.4,1.5)}
PADS = {"wink": Pad("fire","silver"), "duet": Pad("hold","rose")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # The three parallel rows of a post are chin, cheek and brow in profile.
    inner = abs(x)<.9
    lane = np.where(inner,1.,np.where(abs(z)>.9,0.,-1.)).astype("f")
    ribs = cube.rails & (abs(z)<abs(x))
    face = (z>0) & ~ribs
    return dict(score=Score(),voice=Hero("voice",308,820),
                fronts=np.flatnonzero(face & cube.posts), glass=np.flatnonzero(face & ~cube.posts),
                far=np.flatnonzero((z<0) & ~ribs),depth=np.flatnonzero(ribs),
                x=x,y=y,z=z,side=np.sign(x),lane=lane,diag=cube.diagonals,
                t=0.,start=0,number=0,level=0.,rock=0.,kick=8.,snap=8.,wink=8.,singer=-1,
                notes=0,vowel=0.,hit=0.,echo=np.zeros(64),age=9.,low=0.,tilt=1)


def add(rgb,i,tone,w):
    j = np.flatnonzero(w>.008)
    if j.size:
        k,level = i[j],w[j].astype('f')
        for channel in range(3):
            rgb[k,channel] += tone[channel]*level


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",308,820),t=0.,start=0,number=0,level=0.,rock=0.,
                 kick=8.,snap=8.,wink=8.,notes=0,vowel=0.,hit=0.,age=9.,low=0.)
        v["echo"].fill(0.)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,number=s.drops,rock=0.)
        if f.track and f.track.phrases:
            v["number"] = max(s.drops, sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                           for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.18*s.span))
    n = e.beats-v["start"]
    scene = (s.scene+v["number"])%4
    way = 1-2*(n//8%2)
    v["t"] += dt
    t = v["t"]
    v["age"] += dt
    if h.note:
        v["age"] = 0.
        v["notes"] += 1
        if v["notes"]%4==0 or v["notes"]==1:
            v["singer"] *= -1
    if e.kick:
        v["tilt"] *= -1
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["wink"] = 0. if f.pad["wink"].pressed or (e.snap and n%8 in (3,7)) else v["wink"]+dt
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.23))
    low = v["low"]
    v["rock"] += dt*(.14+.28*low)
    impact = np.clip((12-s.since)/4,0,1)
    go = max(s.drive,impact)
    duet = max(impact,min(1.,s.storm*1.32) if s.drops else 0.,float(f.pad["duet"].held))
    k,snap = v["kick"],v["snap"]
    live = min(1.,.2+3.1*f.energy)
    # The two mouths share one voice. Keep the reply in beats, even if
    # a deck changes speed mid-syllable.
    v["hit"] = max(np.exp(-v["age"]/.4),h.level)
    v["vowel"] += (v["hit"]-v["vowel"])*(1-np.exp(-dt/.12))
    a = int(t*16)
    for m in range(int((t-dt)*16),a+1):
        v["echo"][m%64] = v["vowel"]
    answer = v["echo"][(a-(8 if scene in (0,1) else 16))%64]
    # Salts climb, recede and collect on the opposite side of the flask.
    growth = min(1.,t/126+.004*v["notes"]) if not s.drops else min(1.,.34+.66*e.lift)
    v["level"] += (growth-v["level"])*(1-np.exp(-dt/3))
    height = -.74+1.5*v["level"]+.11*np.sin(v["rock"])
    i = v["fronts"]
    y,x,lane = v["y"][i],v["side"][i],v["lane"][i]
    unfold = max(0.,1-v["level"]*.85)
    crest = height-.47*x*unfold+.15*np.sin(lane*2.4+x*.84+t*.48)+.21*x*np.sin(.24*t)+.08*low
    film = np.clip((crest-y)*14,0,1)
    unmade = 1-duet
    add(rgb,i,c["sepia"],(1-film)*unmade*(.19+.21*low)*(lane<.5))
    add(rgb,i,c["mirror"],film*unmade*(.3+.32*low)*(lane<0))
    add(rgb,i,c["silver"],np.clip(1-abs(y-crest)*4,0,1)*unmade)
    # Chin rolls from the outer row to the inner one. Snare lifts the brows.
    turn = np.clip(s.since*.82,0,1) if s.drops else .5
    if v["number"]==2:
        turn = np.clip((s.since-(x>0)*2)*.8,0,1)
    nod = .08*np.sin(.66*t+x*way)+.10*e.thump*go
    if scene==2:
        nod += x*.10*np.sin(.29*t)
    u = y-nod
    direct = x==v["singer"]
    mouth = np.where(direct,v["vowel"],answer if duet>.45 else .24*h.shine)
    if scene==3 or f.pad["duet"].held:
        mouth = .5*mouth+.5*v["vowel"]
    jaw = -.34-.16*mouth*f.knob["smile"]
    shape = np.where(u>.33,-.68,np.where(u>.09,.15,np.where(u>-.10,1.,np.where(u>jaw,.35,-.64))))
    cheek = abs(lane-shape*(turn*2-1))
    visible = np.maximum(film*np.where(x>0,.34,.79),duet)
    add(rgb,i,c["gold"],(cheek<.68)*visible*(u>jaw-.14)*(u<.64)*(.42+.28*low))
    add(rgb,i,c["rose"],(cheek<1.04)*duet*(u>jaw-.12)*(u<.62)*(.49+.26*impact))
    brow = .38+.15*e.crack+.06*lane*x*way
    eye = abs(u-.245-.05*h.pitch)
    wink = (v["wink"]<.51)&(x==way)
    add(rgb,i,c["silver"],(eye<.093)*(~wink)*visible*(.66+.34*mouth))
    add(rgb,i,c["gold"],(abs(u-brow)<.068)*visible*(.78+.2*go))
    # The bottom rail is a rocking pool. Each kick throws two speeding
    # reflections to the corners. The rim closes overhead on the drop.
    j = v["glass"]
    xx,yy = v["x"][j],v["y"][j]
    floor = yy<0
    r = abs(xx)
    pendulum = .45*np.sin(v["rock"])+.21*low*v["tilt"]
    pool = abs(xx-pendulum)
    add(rgb,j,c["sepia"],floor*(pool<.47)*(.5+.39*low)*unmade)
    add(rgb,j,c["gold"],floor*(pool<.14+.34*low*f.knob["swell"])*(.48+.45*duet))
    glint = np.clip(1.45-abs(r-.07-1.28*k)*5.4,0,1)*floor*max(0.,1-.7*k)
    add(rgb,j,c["silver"],glint*(.29+.46*go))
    join = 1.-min(1.,s.since*.95)
    gap = .18+.33*(1-low) if s.since>2 else join
    if scene==3 and s.since>8:
        gap += .14*np.sin(t*.58)
    add(rgb,j,c["rose"],(~floor)*(r>gap)*duet*(.68+.27*impact))
    pearl = abs(xx-.72*np.sin(.52*t))
    add(rgb,j,c["silver"],(~floor)*(pearl<.14+.11*h.level)*(.23+.41*h.shine)*min(1.,t/50))
    add(rgb,j,c["mirror"],(~floor)*(r>.77-.35*e.lift)*unmade*(.33+.27*go)*(~v["diag"][j])*(xx*way>0))
    add(rgb,j,c["silver"],(~floor)*(abs(r-.9+snap)<.22)*max(0.,1-.72*snap)*go*.66)
    # In the finished mirror the cheekbones have a second, inverted image.
    j = v["far"]
    rev = v["y"][j]+.27+.35*np.sin(v["rock"]+v["side"][j])
    add(rgb,j,c["rose"],(abs(rev)<.11+.15*low)*duet*.56)
    j = v["depth"]
    path = v["z"][j]-.54*np.sin(v["rock"]+v["side"][j]*way)
    add(rgb,j,c["gold"],(abs(path)<.14+.11*impact)*(.23+.43*go)*(v["y"][j]<0))
    add(rgb,j,c["mirror"],(abs(v["z"][j]-1+1.3*snap)<.23)*go*(v["y"][j]>0))
    rgb *= s.light*(.16+.84*max(0.,min(1.,s.togo/8)))
    # Black between the two lips. An ivory catchlight marks each new syllable.
    part = .039+.12*mouth*f.knob["smile"]
    d = u+.235
    weight = np.maximum(visible,.48*direct*min(1.,t/24))
    rgb[i] *= (1-.95*(abs(d)<part)*weight)[:,None]
    add(rgb,i,c["lip"],(abs(abs(d)-part)<.064)*weight*(.7+.6*mouth)*s.hero_light)
    add(rgb,i,c["silver"],(abs(d-part)<.059)*direct*v["hit"]*s.hero_light*weight)
    rgb *= live
