"""An AYO from the cheap seats. A lilac check suit bounds out on the apron,
tips its hat on every syllable, takes a bow and gets the hook. A shorter
yellow suit tries from the other wing. The bass works the velvet drapes.
At the drop the crook catches the scenery and hauls the entire proscenium
round with it. The second time two acts go head to head under the arch."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title":"AYO - Original Mix","artist":"Sam Binga/Redders","bpm":170.0,"seconds":216}
SWATCHES = {"velvet":"#cc0017","red":"#ff2514","brass":"#ff970f","check":"#9935ff","star":"#ffdf27","hat":"#fff5dd"}
KNOBS = {"stride":Knob(1,.4,1.55),"pleats":Knob(1,.6,1.5)}
PADS = {"hook":Pad("fire","brass"),"encore":Pad("hold","check")}


def setup(cube):
    x,y,z = cube.xyz.T
    front = np.flatnonzero(z>.97)
    a,b = x[front],y[front]
    m = np.maximum(abs(a),abs(b))
    u = np.where(abs(b)>=abs(a), np.where(b<0,a/m,4-a/m),
                 np.where(a>0,2+b/m,6-b/m))
    wing = np.flatnonzero(cube.rails & (abs(z)<.97))
    return dict(score=Score(),hero=Hero("voice",270,940),front=front,
                u=u.astype(np.float32), lane=(m>1.19), lace=cube.diagonals[front],
                wings=wing, deep=z[wing].astype(np.float32), side=np.sign(x[wing]*y[wing]),
                beat=0.,kick=9.,snap=9.,word=9.,low=0.,nod=0.,pitch=.5,
                spin=0.,speed=0.,manual=99.,cast=0,number=0)


def wrap(u):
    return u-8*np.rint(u/8)


def add(buf,col,a):
    i = np.flatnonzero(a>.009)
    buf[i] += a[i,None]*col


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",270,940),beat=0.,kick=9.,snap=9.,word=9.,
                 spin=0.,speed=0.,manual=99.,number=0,cast=0,low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        number = s.drops
        if f.track and f.track.phrase and f.track.elapsed is not None:
            phrases = f.track.phrases
            number = max(number,sum(p.kind=="chorus" and (not i or phrases[i-1].kind!="chorus")
                                    for i,p in enumerate(phrases) if p.time<=f.track.elapsed+.2*s.span))
        v.update(beat=0.,spin=0.,number=number,cast=number-1)
    v["beat"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["word"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["word"]>.35):
        v.update(word=0.,nod=1-v["nod"],pitch=h.pitch)
    syllable = max(.69*h.level,np.exp(-v["word"]/.49))
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.19))
    bass = v["low"]
    blast = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,blast)
    k,snap = v["kick"],v["snap"]
    thud = np.exp(-k/.37)
    t = v["beat"]
    show = s.drops and s.storm>.64 and go>.4
    double = s.drops>0 and v["number"]%2==0 and show
    # One turn in four beats while the scenery is loose, then it snags
    # for a beat at a time. The snare gives the reel a fresh pull.
    direction = -1 if (int(t//16)+v["number"])%2 else 1
    pace = direction*(.56+.48*bass+.92*blast+1.15*e.crack) if show else 0.
    v["speed"] += (pace-v["speed"])*(1-np.exp(-b/.34))
    v["spin"] += v["speed"]*b
    if not show:
        v["spin"] -= float(wrap(v["spin"]))*(1-np.exp(-b/.84))
    spin = v["spin"]
    u = v["u"]
    face = np.zeros((len(u),3),np.float32)
    # Two great curtains tied up at the shoulders. Bass drops the hems,
    # kick lifts the footlights, snare runs a tear through the valance.
    q = wrap(u-spin)
    radius = abs(q)
    dist = abs(radius-2.92)
    phase = q*(7+2*(s.scene%3))*f.knob["pleats"]+.84*np.sin(t*1.2)
    folds = .55+.45*np.cos(phase)
    hem = .40+.6*bass+.37*go+.21*blast+.24*np.sin(.7*t+q)
    if int(t//8)%2:
        hem += .37*np.sign(q)
    cloth = (dist<hem)*(.29+.71*folds)*(folds>.16)*(.52+.48*go)
    add(face,c["velvet"],cloth)
    add(face,c["red"],(dist<hem)*(folds>.68)*(.25+.51*go))
    add(face,c["brass"],(abs(dist-hem)<.068)*(1-.54*v["lace"])*(.54+.4*thud))
    foot = abs(wrap(u)) if not double else abs(wrap(u-4))
    row = np.cos(foot*20.+np.pi*(int(t//8)%2))>.16
    add(face,c["brass"],row*(foot<1.04+.78*thud)*(.23+.75*thud))
    tear = abs(radius-3.97+min(2.4,snap*3.2))
    add(face,c["red"],(tear<.39)*max(0.,1.-snap)*(.64+.4*go))
    add(face,c["brass"],(tear<.105)*max(0.,1.-snap)*.85)
    # Pulley ropes stretch back from alternating shoulders in time with the drums.
    z = v["deep"]
    pulley = abs(z-.87+min(2.4,k*2.35))
    w = v["wings"]
    rope = (abs(z)<.14+.32*bass)&(v["side"]==direction)
    rgb[w] = (rope*(.12+.59*go))[:,None]*c["velvet"]
    rgb[w] += ((pulley<.26)*go*max(0.,1-k))[:,None]*c["brass"]
    rgb[w] += ((abs(z+.82-min(2.3,3*snap))<.25)*go*max(0.,1-snap))[:,None]*c["red"]
    # Each turn is eight beats. Advance, bow, hook, jerk offstage.
    act = int(t//8)+v["cast"]
    step = t%8
    if f.pad["hook"].pressed:
        v["manual"] = 0.
    v["manual"] += b
    if v["manual"]<2.75:
        step = 5.25+v["manual"]
    if f.pad["encore"].held:
        step = 3.2+.44*np.sin(3*t)
    approach = min(1.,step/3.15)
    bow = max(0.,1.-abs(step-4.38)/.82)
    yank = min(1.,max(0.,(step-6.22)/1.31))**2
    reach = min(1.,max(0.,(step-5.05)/1.10))
    move = -1.47*(1-approach)**2+.09
    move += f.knob["stride"]*(.12*np.sin(np.pi*2*t)+.22*thud)*(1-yank)
    move += .13*bow+1.68*yank
    face *= (1-.23*syllable)
    face *= s.light*(.14+.86*min(1.,max(0.,s.togo/8)))
    rgb *= s.light*min(1.,max(0.,s.togo/8))
    for j in range(2 if double else 1):
        suit = (act+j)%2
        way = 1-2*suit
        angle = spin if j==0 else 4-spin
        pos = move if not show else .22*np.sin(t*1.64)+.42*yank
        d = wrap((u-angle)*way-pos)
        size = (1.16-.32*suit)*(1-.26*bow)
        neck = .33*size
        # Black shaft with a brass underside and turned beak. On a drop
        # it stays hooked to the red folds for the entire revolution.
        grab = 1. if show else reach
        tip = neck+(1-grab)*1.72
        stick = (d>tip)&(d<tip+1.48)&(grab>0)
        face[stick] *= .012
        add(face,c["brass"],stick*(~v["lane"])*.48*s.hero_light)
        add(face,c["star"],(abs(d-tip)<.067)*grab*s.hero_light)
        # Large staggered checks on the two chords, a black collar, a loose hat.
        body = abs(d)<.32*size
        check = ((np.floor((d+.34)*7).astype(int)%2)==v["lane"])
        face[body] *= .02
        light = s.hero_light*(.87+.34*syllable+.18*blast)
        add(face,c["star" if suit else "check"],body*(.11+.89*check)*light)
        hat = neck+.17+.12*syllable*(1-2*v["nod"])-.14*bow
        add(face,c["hat"],(abs(d-hat)<.086+.06*syllable)*light)
        add(face,c["brass"],(abs(d+size*.41)<.056)*light)
    rgb[v["front"]] = face
    rgb *= min(1.,.16+3.4*f.energy)*(1+.32*blast)
