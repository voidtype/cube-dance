"""Stop It. A cold grey line of type runs out of room. Each low syllable
stamps a black full stop with a vermilion rim further back into the line.
At the drop a huge stop falls down both uprights, crushing the type onto
the floor. The snare bounces it. The second press prints upside down,
the last one strikes from both ends, trapping the words in the middle."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Stop It", "artist": "Alix Perez, Ivy Lab", "bpm": 176.0, "seconds": 217}
SWATCHES = {"ink": "#77899a", "paper": "#daebff", "rim": "#ff3202", "hot": "#ff8950"}
KNOBS = {"Spacing": Knob(1.,.64,1.55), "Weight": Knob(1.,.52,1.4)}
PADS = {"Stamp": Pad("fire","rim"), "Mirror": Pad("toggle","paper")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # A line of type on each edge. A small offset on the outside of
    # each rail makes the letters curl over, like a loose sheet of paper.
    side = abs(z)<abs(x)
    u = np.where(cube.posts,y,np.where(side,z,x))
    led = np.flatnonzero(cube.edges)
    outer = np.where(cube.posts,abs(x),abs(y))>.94
    return dict(hero=Hero("bass",42,214),score=Score(),i=led,
                u=u[led], vertical=cube.posts[led], across=(~side & cube.rails)[led],
                front=(z[led]>.72), back=(z[led]<-.72), left=(x[led]<0),
                outer=outer[led], top=(y[led]>0),
                trim=np.flatnonzero(cube.corners & (z>0)), x=x,y=y,diag=cube.diagonals,
                beat=0,start=0,age=99.,kick=9.,snap=9.,word=0.,stop=0,low=0.,pitch=.4,
                stamp=99.,take=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",42,214),beat=0,start=0,age=99.,kick=9.,
                 snap=9.,word=0.,stop=0,low=0.,pitch=.4,stamp=99.,take=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,take=s.drops,word=0.,stop=0)
        if f.track and f.track.phrase:
            v["take"] = max(1,sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1))
    n = e.beats-v["start"]
    turn = n//8%2
    act = s.scene%3
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["stamp"] = 0. if s.drop or f.pad["Stamp"].pressed else v["stamp"]+dt
    v["age"] += dt
    if h.note or f.pad["Stamp"].pressed or s.drop:
        v.update(stop=(v["stop"]+1)%4,age=0.,pitch=h.pitch)
    v["low"] += (max(e.rumble,h.level)-v["low"])*(1-np.exp(-dt/.14))
    low,k,r = v["low"],v["kick"],v["snap"]
    v["word"] += dt*(.44+.49*s.drive+.24*e.voice)
    t = v["stamp"]
    slam = min(1.,max(0.,(10-t)/2))
    drive = max(s.drive,slam)
    heavy = s.storm>.64 or t<9
    inverted = (v["take"]==2 and heavy) ^ bool(n//16%2)
    twin = (v["take"]>=3 and heavy) or f.pad["Mirror"].active
    i,u,post,bar = v["i"],v["u"],v["vertical"],v["across"]
    front,back = v["front"],v["back"]
    margin = ~(bar|post)
    page = np.where(front,1.,np.where(back,.035,.43)).astype(np.float32)
    # Wide and narrow strokes with a word space. Kick drives the typebars
    # in from the margin. The next sentence starts on the opposite baseline.
    direction = np.where(v["left"] & post,-1.,1.).astype(np.float32) if turn else 1.
    along = u*direction*(-1 if inverted else 1)
    cursor = (v["word"]%2)*1.1-1.
    local = (along+.046*v["outer"])*f.knob["Spacing"]
    phase = local*(2.05+.32*act)-v["word"]*(.42+.13*turn)
    a = phase-np.floor(phase)
    mark = (a<.23)|((a>.34)&(a<.43))|((a>.55)&(a<.68))
    line = np.where(post,along<cursor+.25,along<cursor)
    baseline = bar & (v["top"]==inverted)
    typed = mark & (line | baseline | (post & (drive>.6)))
    ink = typed*(.34+.49*drive)*page
    # A snap rips a horizontal gap in the page, its two cut edges fly apart.
    tear = abs(abs(u)-1.43*r)
    paper = (tear<.15)*(~baseline)*max(0.,1.-r)*drive*page
    # Bass stabs move the stop leftward in three abrupt steps. The
    # letters are erased behind it, leaving an actual empty black centre.
    stop = .44-.29*v["stop"]+.10*(v["pitch"]-.5)
    width = (.20+.09*low)*f.knob["Weight"]
    strike = max(.48*h.level,np.exp(-v["age"]/.53))
    gap = abs(along-stop)
    dot = abs(gap-width)<.102+.044*strike
    halt = baseline | (bar & (act==1 or twin))
    ink *= ~(halt & (along>stop-width-.1))
    paper *= ~(halt & (gap<width))
    # When the press comes down, the rim crosses both pillars, hits the
    # floor, then settles there. Later stamps recoil to the half-time snare.
    vertical = (-u if inverted else u)
    if twin:
        vertical = 2*abs(u)-.85
    if heavy or t<2:
        centre = 1.11-1.94*min(1.,t/1.32)**2
        if t>=1.32:
            centre += .83*max(0.,1.-abs(r-.32)/.53)*drive + .32*low
    else:
        centre = -.46+.67*strike+.32*np.sin(v["word"]*1.3)
        if turn:
            centre *= np.where(v["left"],-1.,1.)
    radius = (.24+.18*low+.08*slam)*f.knob["Weight"]
    dist = np.abs(vertical-centre)
    ring = np.abs(dist-radius)
    press = post & (ring<.13+.074*slam)
    ink *= ~(post & (dist<radius+.12))
    paper *= ~(post & (dist<radius))
    # A broad vermilion impression on the landing rail. Small copies
    # squeeze out backwards through the sides on the kick.
    spread = min(1.,k*2)
    blow = (abs(abs(u)-spread)<.29)*max(0.,1-k)*drive
    # The words squirt out of the press in two carbon copies.
    trail = (u>-.76)&(u<.78)&margin&(v["top"]==inverted)
    carbon = trail & (mark | (t<2.1))
    ink = np.maximum(ink, carbon*drive*(.38+.33*low))
    crush = max(0.,1-abs(t-1.43)/.83)
    wet = ((abs(u)<.90*crush)*(baseline | (margin & (v["top"]==inverted))))*crush
    rim = np.maximum(press*(.65+.29*drive),dot*halt*(.65+.49*strike))
    rim = np.maximum(rim, blow*(margin | (bar & ~halt)))
    rim = np.maximum(rim,wet)
    hot = (press & (ring<.051))*(.29+.48*low) + (dot & halt)*strike*.65
    hot += wet*.74
    ink *= 1-.84*rim
    paper *= 1-rim
    level = (.24+.76*min(1.,max(0.,s.togo/8)))*min(1.,.26+3*f.energy)
    gain = level*(1+.42*slam)
    for channel in range(3):
        rgb[i,channel] = gain*((ink*c["ink"][channel]+paper*c["paper"][channel])*s.light+
                                page*(rim*c["rim"][channel]+hot*c["hot"][channel])*s.hero_light)
    j = v["trim"]
    # Kick: the return lever. Snap: the crossed out sentence above it.
    bottom = (v["y"][j]<0)^inverted
    solid = bottom & (~v["diag"][j] | (slam>.25))
    cross = (~bottom)&v["diag"][j]
    catch = solid*(.25+.69*max(e.thump,crush))*drive
    crosslight = cross*max(e.crack,.55*slam)*drive
    rgb[j] = (catch[:,None]*c["rim"]+crosslight[:,None]*c["paper"])*s.light*gain
