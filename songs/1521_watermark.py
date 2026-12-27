"""An unsent letter. A gold nib joins broken strokes of indigo, then a syllable
sends a tear sliding down one margin. Its stain eats the writing, the higher
answer dries it from the middle out. A kick shakes ink off the nib, snares
spatter the folds. The drops soak the four corners, then the middle of each
line, then both leaves pressed face to face so one prints the other's stain."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Why Does My Heart Feel so Bad? - Technimatic Remix", "artist": "Moby/Technimatic", "bpm": 167.0, "seconds": 300}
SWATCHES = {"ink": "#3033dc", "wet": "#8222ff", "edge": "#ad73ff", "paper": "#ff8c27", "tear": "#fff3d6"}
KNOBS = {"bleed": Knob(1,.45,1.65), "script": Knob(1,.35,1.7)}
PADS = {"weep": Pad("fire","edge"), "dry": Pad("hold","paper")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Distance around the paper, in edges from the top left, including its folded ends.
    depth = cube.rails & (np.abs(z)<np.abs(x))
    vert = cube.posts | cube.corners
    q = np.where(vert,np.where(x<0,3.5+.5*y,1.5-.5*y),
                 np.where(y>0,.5+.5*x,2.5-.5*x))
    q = np.where(depth,(x>0)+2*(y<0)*np.where(x>0,0,1)+(y<0)+.49*(1-np.abs(z)),q)
    # Vary the strokes by rod. A fine connecting line remains between tall downstrokes.
    nib = np.where(vert,np.abs(x),np.abs(y))
    lane = (nib>.94).astype(np.float32)
    script = 5.65*q+.15*np.sin(13*q)+.10*lane
    letters = np.sin(6.283*script)+.53*np.sin(13.3*script+.8)
    mark = (letters>.04) & (np.sin(9.42*q+.57)>-.65)
    strokes = np.where(mark,.57+.32*lane,np.where((lane>0)&(letters>-.72),.33,0.))
    near = np.where(z>.72,1.,np.where(depth & (z>.06) & (lane>0),.55,0.)).astype(np.float32)
    return dict(score=Score(), hero=Hero("voice",294,940), q=q.astype(np.float32),
                script=strokes.astype(np.float32), near=near, x=x, y=y, z=z,
                side=depth, grain=cube.rng.random(cube.n).astype(np.float32),
                clock=0., pen=0., beat=0, kick=9., crack=9., dry=0., pitch=.5,
                voice=9., left=False, drops=[], chapter=0, base=0, low=0.)


def distance(q, origin):
    d = np.abs(q-origin)
    return np.minimum(d,4-d)


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",294,940), clock=0., pen=0., beat=0, kick=9.,
                 crack=9., dry=0., voice=9., drops=[], chapter=0, base=0, low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(base=e.beats, chapter=s.drops, drops=[], pen=0.)
        if f.track and f.track.phrase:
            v["chapter"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    v["clock"] += b
    v["voice"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["crack"] = 0. if e.snap else v["crack"]+b
    if e.kick:
        v["beat"] += 1
    n = e.beats-v["base"]
    flip, fold = n//8%2, n//16%2
    burst = min(1.,max(0.,(12-s.since)/4))
    run = max(s.drive,burst)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    bass = v["low"]
    # Words in the low register get wet. The answering voice leaves a wash of gold.
    note = h.note or (h.on and v["voice"]>.37 and abs(h.pitch-v["pitch"])>.21)
    if note or f.pad["weep"].pressed:
        v["left"] = not v["left"]
        v.update(voice=0., pitch=h.pitch)
        v["drops"] = v["drops"][-2:]+[[0., v["left"], .46+.52*(1-h.pitch)]]
    answer = max(float(f.pad["dry"].held),h.level*min(1.,max(0.,(h.pitch-.34)*3.5)))
    v["dry"] += (answer-v["dry"])*(1-np.exp(-b/(.19 if answer>v["dry"] else 1.05)))
    dry = v["dry"]
    q, t = v["q"], v["clock"]
    # Write around the sheet. The pen pauses at each joint and speeds through a vowel.
    v["pen"] = (v["pen"]+b*(.119+.15*h.level+.18*run)*f.knob["script"])%4
    pen = v["pen"]-.05*np.sin(6.283*v["pen"])
    trail = pen-q
    trail += 4*(trail<0)
    writing = np.clip(1-trail/(1.62+1.15*run),0,1)
    tip = np.clip(1-np.abs(trail-.036)/.057,0,1)
    if fold:
        tip = np.maximum(tip, np.clip(1-distance(q,(1-pen)%4)/.072,0,1))
    line = v["script"]*(.31+.58*writing+.1*run)
    if not s.drops and s.opened<16:
        line *= np.clip(.24+writing+min(1.,t/36),0,1)
    # Individual tears accelerate down the two margins, soak in and leave tidemarks.
    bleed = f.knob["bleed"]
    wash, shine, rim = np.zeros_like(q), np.zeros_like(q), np.zeros_like(q)
    for tear in v["drops"]:
        age,left,stop = tear
        tear[0] += b
        pos = min(1.,age/.92)**2*stop
        center = (4-pos) if left else (1+pos)
        d = distance(q,center)
        land = max(0.,age-.84)
        size = (.068+(.112+.082*bass)*np.sqrt(land))*bleed
        fade = min(1.,max(0.,(3.25-age)/1.91))
        np.maximum(shine,np.clip((.091-d)*26,0,1)*max(0.,1-land*2),out=shine)
        np.maximum(wash,np.clip((size-d)*10,0,1)*fade,out=wash)
        np.maximum(rim,np.clip(1-np.abs(d-size)/.051,0,1)*fade,out=rim)
    v["drops"] = [tear for tear in v["drops"] if tear[0]<3.25]
    # On the drop, all four wet lines run together. Later imprints move against each other.
    k,a = v["kick"],v["crack"]
    act = (s.scene+max(0,v["chapter"]-1))%3
    shift = .5 if act==1 else 0.
    if act==2:
        shift = np.sign(v["y"])*.36*np.sin(1.54*s.since+.82)
    stain = q-shift
    seam = np.abs(stain-np.rint(stain))
    radius = (.062+.099*bass+.067*burst+.047*e.thump)*bleed
    pool = np.clip((radius-seam)*19,0,1)*max(burst,.78*s.storm)
    np.maximum(wash,pool,out=wash)
    soaked = np.clip(1-np.abs(seam-radius)/.046,0,1)*burst
    # Bass opens a band of blue ink. Kick knocks twin blobs across the lower fold.
    off = q-(.5 if flip else 2.5)
    bounce = np.abs(np.abs(off)-min(.93,.08+1.36*k))
    splosh = np.clip((.154-bounce)*29,0,1)*max(0.,1-k)*run
    pool = np.clip((.033+.082*bass-seam)*29,0,1)*run
    # A sharp spatter through the page, in one diagonal and then the other.
    diag = (v["x"]*v["y"]>0)==bool((v["beat"]+fold)%2)
    spray = (np.abs(seam-.73*a)<.158)*diag*max(0.,1-a)*(.27+.73*run)
    spray *= np.clip(v["grain"]*1.9,0,1)
    # A drying front eats away the violet. A thin warm edge stays on the paper.
    gold = np.maximum(rim*(.11+.89*dry)+dry*wash*.7,tip)
    paper = np.clip((gold-.19)*3.5,0,1)
    ink = np.maximum(line*(1-wash),np.maximum(pool*.66,splosh*.96))*s.light*(1-paper)
    wet = wash*.86*s.light*(1-paper)*(1-ink*.87)
    pearl = np.maximum(spray*.74,soaked*.68)*s.light*(1-paper)
    wet *= 1-.7*pearl
    # Ink wicks around the fold only where the sheets touch.
    crease = v["side"] & (v["z"]<.06) & (v["z"]>-.62) & diag
    lit = (v["near"]+crease*(.3*run+.23*burst))*(1-.72*max(0.,1-s.togo/9)**1.5)
    # Lift the pen between words. A new tear or the nib can still cross a blank.
    blank = np.abs(np.sin(6.283*q+.44*pen+.25*np.sin(t*.53)))<.28
    lit *= np.where(blank & (tip<.15) & (shine<.12), .04, 1.).astype(np.float32)
    for j in range(3):
        rgb[:,j] = lit*(ink*c["ink"][j]+wet*c["wet"][j]+pearl*c["edge"][j]
                        +(gold*c["paper"][j]+shine*c["tear"][j])*s.hero_light)
    np.minimum(rgb,.81+.12*burst,out=rgb)
    rgb *= min(1.,.28+4*f.energy)
