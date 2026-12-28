"""Free Your Mind. The words march along a cobalt baseline, hemmed in
by great curling turquoise quotes. A syllable tears a copper word loose,
but it falls back in the quiet. The drop unfolds each quote into a wing.
The words soar through the tips and scatter over the roof. On the return
the bird dives and catches them below the line, wings out of phase."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Free Your Mind", "artist":"Break/MC Fats", "bpm":170.0, "seconds":310}
SWATCHES = {"ink":"#123bec", "quill":"#00d6b4", "sky":"#18aaff", "word":"#ff7623", "sun":"#ffefd0"}
KNOBS = {"wingspan":Knob(1,.55,1.27), "soar":Knob(1,.45,1.75)}
PADS = {"release":Pad("fire","quill"), "echo":Pad("toggle","word")}


def setup(cube):
    x,y,z = cube.xyz.T
    i = np.flatnonzero(z>.98)
    a,b = abs(x[i]),y[i]
    # One ruler for each wing, from the centre of the apron to the crown.
    u = np.where(a>abs(b),2+b/a.clip(.01),np.where(b>0,4-a/abs(b).clip(.01),a/abs(b).clip(.01)))
    r = np.flatnonzero(cube.rails & (abs(z)<.98))
    return dict(hero=Hero("voice",340,1320),score=Score(),front=i,
                silk=np.zeros((i.size,3),np.float32),
                u=u.astype(np.float32),side=np.sign(x[i]),outer=(z[i]>1.2),
                ribs=r,z=z[r].astype(np.float32),top=y[r]>0,right=x[r]>0,
                age=99.,pitch=.5,words=[],manual=99.,ink=0.,flap=0.,lift=0.,
                kick=9.,snap=9.,number=0,cue=99.,due=False,base=0,call=1.,low=0.,tick=0.)


def stroke(buf,shape,tone):
    for i in range(3):
        buf[:,i] += tone[i]*shape


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v["silk"].fill(0.)
        v.update(hero=Hero("voice",340,1320),age=99.,words=[],manual=99.,ink=0.,flap=0.,
                 lift=0.,kick=9.,snap=9.,number=0,cue=99.,due=False,base=0,low=0.,tick=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    # A quiet chorus pickup can precede the kick by a beat. Open the
    # wings on that phrase boundary and let the delayed bass stamp the line.
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind=="chorus")
    v["cue"] += b
    onset = (s.drop or (v["due"] and chorus and f.energy>.045)) and v["cue"]>3.
    v["due"] = 0<=s.togo<1.25
    if onset:
        v["cue"] = 0.
        number = max(1,s.drops)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            phrases = f.track.phrases
            number = max(number,sum(p.kind=="chorus" and (not i or phrases[i-1].kind!="chorus")
                                    for i,p in enumerate(phrases) if p.time<=f.track.elapsed+.2*s.span))
        v.update(number=number,base=e.beats,flap=0.,words=[],tick=0.)
    n = e.beats-v["base"]
    act = (n//32+v["number"])%4
    v["manual"] = 0. if f.pad["release"].pressed else v["manual"]+b
    age = min(v["cue"],v["manual"])
    bloom = min(1.,max(0.,(10-age)/2))
    go = max(bloom,s.drive)
    v["tick"] += b
    t = v["tick"]
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.14))
    low = v["low"]
    v["kick"] = 0. if e.kick or onset else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    k,r = v["kick"],v["snap"]
    hit = np.exp(-k/.46)
    free = max(bloom,min(1.,s.storm*1.65)*go if s.drops else .0)
    v["lift"] += (free-v["lift"])*(1-np.exp(-b/(.22 if free>.5 else 2.)))
    flight = v["lift"]
    dive = (v["number"] in (2,4) and flight>.35) ^ (n//16%2==1 and act==3)
    # The sentence advances in whole words. A held vowel pulls the marks apart.
    v["age"] += b
    note = h.note or (h.on and v["age"]>.31 and abs(v["pitch"]-h.pitch)>.155)
    if note or onset or f.pad["release"].pressed:
        v.update(age=0.,pitch=h.pitch,call=-v["call"])
        v["words"] = v["words"][-4:]+[[0.,v["call"],h.pitch,flight>.42 or age<1.]]
        v["ink"] += .22+.09*h.pitch
    voice = max(h.level,.92*np.exp(-v["age"]/.45))
    v["ink"] += b*(.065+.32*low)*(1-2*(n//8%2))
    v["flap"] += b*(.85+go*(1.2+.6*(act==0))+1.9*e.crack)
    u,side = v["u"],v["side"]
    paper = 4-u if dive else u
    buf = np.zeros((len(u),3),np.float32)
    line = paper*side-v["ink"]
    letter = abs(np.sin(7.4*line+.45*np.sin(4*line)))
    width = .56+.61*low+.32*go
    typebar = (paper<width)&(letter<.61+.24*low)
    stroke(buf,typebar*(.51+.48*low),c["ink"])
    stroke(buf,typebar*(letter<.26)*(.3+.36*low),c["sky"])
    # Kick stamps the line at its centre and throws two ink blots to its ends.
    stamp = abs(paper-.18-min(1.45,k*1.95))
    stroke(buf,(stamp<.31+.12*low)*max(0.,1.-k)*(.45+.75*go),c["quill"])
    stroke(buf,(stamp<.095)*hit,c["sun"])
    # Two fat commas with short tapering tails per side. On release they
    # keep their hinge, one cutting into the roof and one beating down.
    stagger = (.63 if n//8%2 else .13) if act!=2 else 1.24
    wave = np.cos(v["flap"]+side*stagger)
    wing = .5+.5*wave
    centre = 2.42+.31*np.sin(t*.55+side)+.22*voice*side*v["call"]
    shoulder = centre*(1-flight)+(2.83+.34*wave+.26*hit)*flight
    size = f.knob["wingspan"]
    for sign in (-1,1):
        reach = .25+.07*voice+flight*(.11+.27*wing)
        d = sign*(paper-shoulder)-reach*size
        head = abs(d)<(.136+.089*low+.055*bloom)*size
        tail = (d<-.13)&(d>-.29-.05*voice)&(v["outer"]==(sign>0))
        stroke(buf,(head|tail)*(.58+.19*voice+.10*bloom),c["quill"])
        stroke(buf,head*(abs(d)<.066)*(.11+.31*voice)*(side==v["call"]),c["sun"])
    if flight>.025:
        # Fan of flight feathers, long at the wrist and cut short at the tip.
        feather = (shoulder-paper)/(.18+.14*wing*size)
        blade = (feather>-.24)&(feather<4.65)&(abs(feather-np.rint(feather))<.32)
        stroke(buf,blade*flight*(.59+.18*low),c["sky"])
        stroke(buf,blade*flight*v["outer"]*(.28+.42*wing),c["quill"])
    # The snap sends a ripple through both wings and back along the roof ribs.
    ripple = abs(3.92-paper-min(2.95,r*3.21))
    stroke(buf,(ripple<.28)*max(0.,1.-r)*(.54+.51*go),c["sky"])
    z = v["z"]
    wingtip = abs(z-.94+min(2.7,2.4*r))
    prop = (v["top"]!=dive)
    beat = abs(z-.86+min(2.6,k*2.75))
    rgb[v["ribs"]] = ((wingtip<.44)*prop*max(0.,1-r)*go)[:,None]*c["quill"]
    rgb[v["ribs"]] += ((beat<.33)*(~prop)*max(0.,1-k)*go)[:,None]*c["ink"]
    if flight>.05:
        wake = (abs(z-.5*np.sin(v["flap"]+v["right"]))<.46)&prop
        rgb[v["ribs"]] += (wake*flight*.72)[:,None]*c["sky"]
    trim = max(bloom,s.light)*(.19+.81*min(1.,max(0.,s.togo/8)))
    rgb *= trim
    buf *= trim*(1-.22*voice)
    # A word tears loose. During the verse it falls back and dots the line.
    # When free it clears the crown, its copper tail breaking up in the wind.
    for word in v["words"]:
        word[0] += b*f.knob["soar"]
        a,where,pitch,fly = word
        if a>2.9:
            continue
        height = .45+min(1.,pitch)*.53
        if fly:
            at = height+1.54*a+.13*a*a
        else:
            at = height+(1.28+.95*pitch)*max(0.,a*(2-a))
        same = (side==where)|(bloom>.2)|f.pad["echo"].active
        distance = paper-at
        weight = max(0.,1.-a/2.85)*max(bloom,s.hero_light)
        wordmark = same & (distance>-.32-.09*pitch) & (distance<.14)
        buf[wordmark] *= 1-.94*weight
        stroke(buf,wordmark*weight*1.07,c["word"])
        stroke(buf,same*(abs(distance-.06)<.072)*weight,c["sun"])
    v["words"] = [w for w in v["words"] if w[0]<2.9]
    # Soften the overlap when several words cross a feather in one beat.
    np.minimum(buf,.91,out=buf)
    silk = v["silk"]
    silk += (buf-silk)*(1-np.exp(-b/(.065 if onset else .18)))
    rgb[v["front"]] = .25*buf+.75*silk
    rgb *= max(.89*bloom,min(1.,.18+3*f.energy))*(1+.13*bloom)
