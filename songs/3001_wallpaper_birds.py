"""Blue Room. A gold bird trapped in a repeat of blue paper birds. The singer
moves it between perches. The kick curls up the wallpaper, the snare opens
the wings, bass folds them. At the drop the whole print flies away. Later
flocks split, cross and return through the four corners from another room."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Blue Room", "artist": "DLR, Script, Martyna Baker", "bpm": 172.0, "seconds": 405}
SWATCHES = {"paper": "#1034ff", "sky": "#1593ff", "gold": "#ff9b09", "beak": "#fff097"}
KNOBS = {"wings": Knob(1.,.45,1.45), "flight": Knob(1.,.2,2.)}
PADS = {"release": Pad("fire","gold"), "return": Pad("toggle","sky")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Square perimeter in edge lengths. Separate the two rooms at the rails.
    m = np.maximum(abs(x),abs(y))
    u = np.where(abs(y)>=abs(x),np.where(y>0,1+x/m,5-x/m),
                 np.where(x>0,3-y/m,7+y/m))*.5
    passage = cube.rails & (abs(x)>abs(z))
    i = np.flatnonzero(~passage)
    j = np.flatnonzero(passage)
    return dict(score=Score(), hero=Hero("voice",315,920), u=u[i].astype(np.float32),
                i=i, j=j, near=z[i]>0, height=y[i], x=x[i], diag=cube.diagonals[i],
                mirror=np.sign(x[i]), d=(1-z[j])*.5, high=y[j]>0,
                hand=np.sign(x[j]), t=0., age=99., kick=99., flap=99., turn=0.,
                hop=0., place=.25, target=.25, fly=0., base=0, room=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",315,920),t=0.,age=99.,kick=99.,flap=99.,turn=0.,
                 hop=0.,place=.25,target=.25,fly=0.,base=0,room=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    if s.drop or f.pad["release"].pressed:
        v.update(age=0.,base=e.beats,turn=0.,fly=1.,place=.5,target=.5)
        v["room"] = s.drops
        if f.track and f.track.phrase:
            ph = f.track.phrases
            v["room"] = max(s.drops,sum(p.kind=="chorus" and (not k or ph[k-1].kind!="chorus")
                                         for k,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.12))
    else:
        v["age"] += b
    t,n,age = v["t"],e.beats-v["base"],v["age"]
    lift = min(1.,max(0.,(12-age)*.25))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["flap"] = 0. if e.snap or s.drop else v["flap"]+b
    flap = np.exp(-v["flap"]/.48)
    go = max(s.drive,lift)
    free = max(lift,s.storm*go if v["room"] else 0.)
    v["fly"] += (free-v["fly"])*(1-np.exp(-b/1.3))
    fly = v["fly"]
    mode = (max(0,v["room"]-1)+s.scene)%4
    direction = -1 if (n//16%2==1) != f.pad["return"].active else 1
    speed = (.055+.21*e.rumble+.12*flap)*f.knob["flight"]
    v["turn"] += b*direction*speed*fly
    # The gold bird hears even a soft syllable. It hops while the paper
    # is up and rides the bow of the flock once the sheets are loose.
    v["hop"] *= np.exp(-b/.45)
    if h.note:
        v["hop"] = 1.
        jump = (.5 if h.pitch<.45 else 1.)*direction
        v["target"] += jump
    catch = (v["target"]-v["place"]+2)%4-2
    v["place"] += catch*(1-np.exp(-b/.115))
    u, near, i = v["u"],v["near"],v["i"]
    drift = v["turn"]
    bird = v["place"]+drift
    along = ((u-bird+2)%4-2)*direction
    voice = max(h.level,v["hop"])
    opening = f.knob["wings"]*(.059+.065*flap+.035*e.rumble)
    # Split the two wings about a crease, leaving a gap of black either side.
    # In one room the birds beat against one another, in the next they fan out.
    stream = u-drift
    if mode==1:
        stream = abs(u-2)-drift
    elif mode==2:
        stream = u-drift*v["mirror"]
    elif mode==3:
        stream = abs(abs(u-2)-1)+drift
    if fly<=.12:
        stream = u+.033*np.sin(t*.7+v["height"]*2)
    repeat = 1 if fly>.4 and mode in (1,3) else 2
    q = (stream+.24*(~near)+.095*fly*np.sin(3.14*u+.84*t))*repeat
    if n//8%2:
        q += .18*fly*np.cos(t*1.5+v["height"]*3)
    gap = abs(q-np.floor(q)-.5)*.5
    wings = abs(gap-opening)<(.022+.012*go+.008*lift)
    body = gap<.019+.006*fly
    pattern = np.maximum(wings*.84,body*.72)
    printed = np.where(near,1.,.33*fly*(v["height"]*direction>0))
    power = (.34+.39*go+.26*fly)*printed
    paper = pattern*power
    sky = body*power*(.45+.5*flap)
    # Kick lifts a curling sheet from either the floor or ceiling. It
    # travels visibly along the posts even when the birds have settled.
    curl = v["height"]*(1-2*((n//8)%2))+.28*v["x"]+1.24-2.8*v["kick"]
    fold = np.clip(1.2-abs(curl)*3.4,0,1)*go
    sky += fold*printed*.81
    paper += (v["diag"] & near)*(.19+.44*e.rumble)*go
    if lift:
        sky += (wings | body)*lift*printed*(.31+.27*flap)
    for k in range(3):
        rgb[i,k] = paper*c["paper"][k]+sky*c["sky"][k]
    # Hinge the four corners open on snares. The silhouettes returning from
    # the far room appear first on the ceiling, then low over the floor.
    j,d = v["j"],v["d"]
    if v["room"]%2==0:
        d = 1-d
    wave = d-v["flap"]*1.17+.17*v["hand"]
    crest = np.clip(1.3-abs(wave)*5,0,1)*go
    hem = abs(d-.5-.29*np.sin(t*1.5+v["hand"]*2))
    tails = (hem<.095+.07*e.rumble)*np.where(v["high"],fly,go)
    rgb[j] = (crest*.75)[:,None]*c["sky"]+(tails*.6)[:,None]*c["paper"]
    rgb *= s.light*(1-.78*e.lift**3)*(1-.23*voice)
    # A long gold leading wing with a hot beak and two short tail feathers.
    span = (.18+.11*voice+.08*fly)*f.knob["wings"]
    silhouette = ((along<.084)&(along>-span)) | (abs(along+span+.075)<.029)
    where = i[near & silhouette]
    rgb[where] = c["gold"]*s.hero_light*(.62+.49*voice)
    rgb[i[near & (abs(along-.055)<.036)]] += c["beak"]*s.hero_light*(.62+.55*voice)
    if fly>.4:
        rgb[i[near & (abs(abs(along)-.55)<.052)]] += c["beak"]*fly*voice*.72*s.hero_light
    rgb *= min(1.,.25+3.3*f.energy)
