"""Roman d'Amour. An ivory handkerchief slips off a rose balcony, hanging
on every sung syllable. The violet monogram jumps from fold to fold as a
glove slides underneath it. The bass spreads the fingers and the kick
closes them. At the drop a last-second catch flings linen up all four posts.
The second catch sets two flocks sailing past one another like a duet."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Roman d'Amour", "artist": "Alastair Lane, Sarah Degny", "bpm": 125.0, "seconds": 171}
SWATCHES = {"silk": "#fff3d6", "ink": "#6500ff", "wine": "#ae073d",
            "rose": "#ff4875", "fold": "#ac72f5"}
KNOBS = {"breeze": Knob(1.,.15,2.), "hem": Knob(1.,.5,1.65)}
PADS = {"fling": Pad("fire","silk"), "duet": Pad("toggle","ink")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    post = np.flatnonzero(cube.posts)
    def rail(top):
        i = np.flatnonzero((cube.rails | cube.corners) & ((y>0)==top))
        side = abs(z[i]) < abs(x[i])
        u = np.where(side,(2-z[i])*np.sign(x[i]),x[i])
        return i, u, np.where(z[i]>.76,1.,np.where(side & (z[i]>-.12),.49,0.)).astype(np.float32)
    return dict(hero=Hero("voice",335,765), score=Score(), post=post, y=y[post],
                side=np.sign(x[post]), front=z[post]>0,
                pleat=(abs(x[post])-abs(z[post]))*2.2,
                high=rail(True), low=rail(False), trim=cube.diagonals,
                clock=0., swing=0., fall=0., hand=0., last=1, note=8., pitch=.4,
                kick=5., clap=6., caught=99., start=0, verse=0, duet=False)


def colour(rgb,i,swatch,power):
    j = np.flatnonzero(power>.012)
    if j.size:
        rgb[i[j]] += power[j,None]*swatch


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",335,765),fall=0.,note=8.,hand=0.,kick=5.,
                 clap=6.,caught=99.,start=0,verse=0,duet=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, duet=s.drops%2==0, swing=0.)
    if s.drop or f.pad["fling"].pressed:
        v.update(caught=0.,fall=1.)
    else:
        v["caught"] += db
    age = v["caught"]
    fan = max(0., min(1., (10-age)/2))
    run = max(s.drive,fan)
    n = e.beats-v["start"]
    turn = 1-2*(n//8%2)
    act = (n//32)%4
    duet = v["duet"] ^ f.pad["duet"].active
    v["clock"] += db
    v["note"] += db
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+db
    v["clap"] = 0. if e.snap else v["clap"]+db
    if h.note:
        v.update(last=-v["last"],pitch=h.pitch,note=0.)
    voice = max(h.level,np.exp(-v["note"]/.48))
    bass = min(1.,max(e.rumble,f.audio.bass))
    k, clap, t = v["kick"], v["clap"], v["clock"]
    # The handkerchief stalls at each word. Its last drift is always into
    # the palm, regardless of the length of the build.
    v["swing"] += db*(.85+run*.84)*f.knob["breeze"]*(1-.48*voice)
    if s.togo<8:
        v["fall"] += (1-v["fall"])*min(1.,db/max(.01,s.togo))
    elif age<3:
        v["fall"] = (1-age/3)**3
    else:
        v["fall"] += db*(.049+.056*run)*(1-.72*voice)
        if v["fall"]>1:
            v["fall"] = 0.
            v["verse"] += 1
    sway = np.sin(v["swing"])*(.63+.22*run)
    v["hand"] += (sway-v["hand"])*(1-np.exp(-db/(.16 if s.togo<4 else .43)))
    # A wine-coloured glove in silhouette against the lights below the
    # balcony. One broad cuff, four gaps, a thumb that folds on the kick.
    i,u,near = v["low"]
    finger = u-v["hand"]
    spread = .105+.112*bass
    close = max(0.,1-k*1.62)
    palm = abs(finger)<(.24+.23*bass+.092*close)
    lace = (abs(finger/spread-np.rint(finger/spread))<.28) | (abs(finger)<.1)
    shape = (palm & (lace | (close>.6))) | ((finger<-.42)&(finger>-.57-.18*close))
    step = abs(abs(u)-(.15+1.85*min(1.,k*1.32)))
    colour(rgb,i,c["wine"],shape*near*(.65+.42*run))
    colour(rgb,i,c["rose"],(step<.175+.13*run)*near*max(0.,1.22-k)*(.45+.63*run))
    colour(rgb,i,c["fold"],(abs(abs(finger)-.45-.28*bass)<.095)*near*(.37+.48*bass))
    if fan:
        colour(rgb,i,c["rose"],((abs(u)<1.15) & (abs(u)>.38))*fan*(.54+.32*bass))
    # Wrought iron scallops along the balcony. A clap opens the two
    # shutters from the centre, then folds them back from the corners.
    i,u,near = v["high"]
    scallop = np.cos((3+act%2)*np.pi*u+turn*.56*np.sin(t*1.56))
    lace = ((scallop>.68-.18*bass) | v["trim"][i]) & (u*turn>-.14)
    apart = abs(u) if n//16%2 else abs(abs(u)-1.)
    edge = abs(apart-1.9*min(1.,clap))
    colour(rgb,i,c["wine"],lace*near*(.51+.33*run))
    colour(rgb,i,c["rose"],(edge<.21)*near*max(0.,1.15-clap))
    colour(rgb,i,c["silk"],(scallop>.93)*near*min(1.,e.air*2.3)*run)
    # An extra embroidered fold left on the rail by the departing cloth.
    letter = abs(u-v["last"]*(.12+.66*v["pitch"]))
    colour(rgb,i,c["ink"],(letter<.19)*near*(.48+.58*voice))
    colour(rgb,i,c["silk"],(letter<.095)*near*voice)
    rgb *= s.light*(.16+.84*min(1.,max(0.,s.togo/8)))
    # A cloth spans strips of different heights. Each side lags by
    # half a fold, then they settle together as it nears the glove.
    i,side,y = v["post"],v["side"],v["y"]
    far = ~v["front"]
    wave = v["pleat"]*np.sin(v["swing"]+side*1.4)
    y0 = .81-1.62*v["fall"]+.2*side*np.cos(v["swing"])+wave*.43
    shade = np.where(far,.04+.046*run,.78+.25*side*sway)
    width = (.265+.1*voice+.069*run)*f.knob["hem"]
    # Flock leaves the glove in overlapping parabolas. On the second
    # chorus cross the two flights, then trade leading sides every 8.
    flying = max(fan, s.storm*run if s.drops else 0.)
    if flying>.22:
        cycle = (3.9,3.,4.7,2.7)[act]
        delay = .41*far+.19*(side==turn)
        for j in range(2):
            p = np.maximum(0., age-delay-j*.92)/cycle
            p = p-np.floor(p)
            height = -.87+6.94*p*(1-p)
            if duet:
                height = np.where((side==turn)^bool(j),height,-height)
            d = abs(y-height-wave*.48)
            light = np.where(far,.46*(side==turn)*(j==1),1.)*flying
            colour(rgb,i,c["fold" if j else "rose"],(d<(.19+.077*bass))*light*.87*s.light)
            colour(rgb,i,c["silk"],(d<.063)*light*s.light)
            if j==0:
                y0 = y0*(1-flying)+(height+wave*.44)*flying
    gap = y-y0
    hem = abs(gap)
    fabric = np.clip((width-hem)*27,0,1)
    stitch = (abs(hem-width*.77)<.042)|(abs(gap-.12*v["last"])<.047)
    bright = shade*s.hero_light*(.62+.31*voice+.26*fan)
    colour(rgb,i,c["silk"],fabric*~stitch*bright)
    colour(rgb,i,c["ink"],fabric*stitch*bright*1.6)
    # A violet initial with two uprights, read on the answering post.
    initial = (side==v["last"]) & ~far & (abs(gap)<.23) & ((abs(gap)>.08)|(v["pleat"]>0))
    rgb[i[initial]] = c["ink"]*(.5+.66*voice)*s.hero_light
    rgb *= min(1.,.22+3.3*f.energy)
