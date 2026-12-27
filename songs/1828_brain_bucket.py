"""A skull lantern on a pole. The grinding bass jerks the skull about and
aims two furnace beams through its sockets. The snare blows smoke off the
spot they hit, the kick slams its toothed jaw shut. At the first drop the
lid comes off and the eyes rake the roof. At the second the whole front
becomes the skull, chewing with the bottom rail, eyes spinning apart."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Brain Bucket", "artist": "Noisia, Optical, Ed Rush", "bpm": 172.0, "seconds": 298}
SWATCHES = {"bone": "#ffdd76", "furnace": "#ff4500", "coal": "#c01600",
            "ash": "#988794", "core": "#fff8c7"}
KNOBS = {"bite": Knob(1., .25, 1.65), "stare": Knob(1., .55, 1.6)}
PADS = {"lid": Pad("fire","furnace"), "giant": Pad("hold","bone")}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x,g.y,g.z
    posts = np.flatnonzero(cube.posts & (z>0))
    roof = np.flatnonzero((cube.rails|cube.corners) & (y>0))
    jaw = np.flatnonzero((cube.rails|cube.corners) & (y<0))
    # Unwrap the roof from the centre of the front beam. The eyes stay
    # a fixed distance apart until the hinge breaks.
    u = np.where(abs(x)>abs(z), np.sign(x)*(2-z), np.where(z>0,x,np.sign(x)*4-x))
    return dict(score=Score(), hero=Hero("bass",48,270), post=posts,
                y=y[posts], side=np.sign(x[posts]),
                outer=(abs(x[posts])+abs(z[posts])>1.84),
                lane=(g.lane[posts]-.5).astype(np.float32),
                roof=roof, around=u[roof].astype(np.float32),
                grain=g.grain[roof], slant=g.lane[roof].astype(np.float32),
                front=z[roof]>.77, jaw=jaw, mouth=u[jaw].astype(np.float32),
                rise=y[jaw]+1, lace=cube.diagonals[jaw],
                kick=10., crack=10., note=10., lid=99., pace=0., start=0, count=0,
                sidehead=1, yaw=0., aim=0., chew=0., growl=0., last=.3, turn=0.)


def render(f, rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("bass",48,270), kick=10., crack=10., note=10., lid=99.,
                  pace=0., start=0, count=0, yaw=0., aim=0., chew=0., growl=0., turn=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        st.update(start=e.beats, count=s.drops, turn=0.)
        if f.track and f.track.phrase:
            st["count"] = max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.2))
    st["lid"] = 0. if s.drop or f.pad["lid"].pressed else st["lid"]+b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["crack"] = 0. if e.snap or s.drop else st["crack"]+b
    n = e.beats-st["start"]
    flip = -1 if n//8%2 else 1
    act = (s.scene+st["count"])%3
    later = st["count"]>=2
    t,k,a = st["lid"], st["kick"], st["crack"]
    lift = min(1.,max(0.,(13-t)/4))
    st["growl"] += (h.level-st["growl"])*(1-np.exp(-b/.17))
    bass = st["growl"]
    go = max(s.drive,lift,.82*e.drive)
    busy = 1. if st["count"] else .64
    st["pace"] += b*(.3+go*.74)
    st["note"] += b
    # A hard attack changes the aim in one short jerk. When the growl
    # stays on, a change of vowel is enough to make it look again.
    if h.note or (h.on and abs(h.pitch-st["last"])>.18 and st["note"]>.31):
        st.update(note=0., last=h.pitch, aim=flip*round(5*h.pitch-2)*.22)
        if n//16%2 and h.pitch>.48:
            st["sidehead"] *= -1
    if e.beat and n%8==0:
        st["sidehead"] = flip
    st["yaw"] += (st["aim"]-st["yaw"])*(1-np.exp(-b/.075))
    stare = max(bass,np.exp(-st["note"]/.52))
    # Kicks close the lower jaw. It drops back under its own weight.
    st["chew"] += (min(1.,k*k*2.7)-st["chew"])*(1-np.exp(-b/.065))
    gape = st["chew"]*f.knob["bite"]
    giant = f.pad["giant"].held or (later and lift>0) or (go>.54 and act==2 and n%16<8)
    twin = giant or lift or (go>.5 and n//8%2 and st["count"])
    j = st["post"]
    y, side = st["y"],st["side"]
    lead = side==st["sidehead"]
    head = lead | bool(twin)
    home = .26+.19*np.sin(st["pace"]*.86)+st["yaw"]*side*.53
    if giant:
        home = .61+.09*side*flip
    v = y-home
    # Crown, cheek and a separate jaw with a gap in it. The skull is
    # hollow at eye level, except for the two bright coals in the hole.
    crown = (v>.16+.33*lift) & (v<.38+.33*lift)
    cheek = (v<-.09) & (v>-.21)
    chin = abs(v+.28+.32*gape)<.073
    rod = (v<-.36-.32*gape) & st["outer"]
    scale = np.where(lead,1.,.73).astype(np.float32)
    ivory = head*scale*((crown|cheek|chin)*(.59+.22*go+.2*e.thump)+rod*.33)
    iris = abs(v-.034-st["lane"]*.087)
    eye = head*(iris<.091*f.knob["stare"])*(.66+.54*stare)
    # The opposite post chars where the stare lands. Smoke breaks off
    # in narrow, differently delayed strips on the backbeat.
    scorch = y-.63*st["yaw"]*side
    smoke = abs(scorch-1.42*a+.54*st["lane"])
    soot = (smoke<.15)*(.65+.21*lift)*max(0.,1.25-a)*go
    ember = (abs(scorch)<.12+.22*bass)*(~head)*.84
    ribs = (abs(y+.81-.58*e.thump)<.09+.11*bass)*go*(~chin)
    for ch in range(3):
        rgb[j,ch] = (c["bone"][ch]*ivory+c["furnace"][ch]*(eye+ember)+
                     c["ash"][ch]*soot+c["coal"][ch]*ribs+c["core"][ch]*eye*(iris<.04)*stare)
    # Lower teeth: two rows of enamel separated by a wedge of black.
    # The molars slide towards the middle in pairs for each bass attack.
    i,u = st["jaw"], st["mouth"]
    x = abs(u)
    length = .52+.28*bass+.22*e.thump+.32*lift
    shift = x*(3.4 if act!=1 else 4.6)-.48*gape+.42*stare
    tooth = abs(shift-np.rint(shift))<.27
    bite = (st["rise"]<.19-.11*gape) | (st["rise"]>.12+.08*gape)
    width = x<length
    teeth = width & bite & tooth
    power = max(go,.32)*(.45+.54*e.thump+.21*giant)
    spark = abs(x-1.95*k-.14)<.34
    gum = st["lace"] & (x<length+.24) & (lift>.1)
    enamel = (teeth*power).astype(np.float32)
    coals = (gum*(.26+.65*bass)*go+spark*max(0.,1.3-k)*go*busy).astype(np.float32)
    # Roof. The lid is a single slab before it tips. On the first
    # release both sockets swing round together. On the second they
    # scissor past each other, leaving a fixed pair in front.
    j,u = st["roof"],st["around"]
    yaw = st["yaw"]
    st["turn"] += b*(.98+.58*bass)*flip*lift
    offset = st["turn"]*lift
    w = f.knob["stare"]*(.095+.10*stare+.10*lift)
    centre = yaw*.52+.14*st["sidehead"]*(not giant)
    gap = abs(abs(u-centre)-.42)
    roof = (gap<w)*(.51+.48*stare)
    core = (gap<w*.34)*stare
    if lift:
        for sign in (-1,1):
            q = u-.56*sign-offset*(sign if later else 1)
            dist = abs(q-8*np.rint(q))
            roof = np.maximum(roof, (dist<w*1.48)*lift)
            core = np.maximum(core, (dist<w*.56)*lift)
    # Snare cracks the lid from its centre towards the hinges. Beyond
    # the split, nothing is left but ash caught in the moving beams.
    cut = abs(u-yaw)
    cap = (cut<.79) & (cut>.57+.19*e.crack) & (gap>w+.055)
    arc = abs(cut-.22-2.15*a)
    chips = (arc<.3)*(st["grain"]>.5)*(~st["front"] | (gap>.27))*max(0.,1.2-a)*go
    beam = (abs(cut-1.7+.3*st["slant"]-.47*np.sin(st["pace"]))<.09+.13*bass)
    skull = (cap*(1-lift)*(.28+.25*go)+chips).astype(np.float32)
    heat = (beam*(.28+.44*bass)*go).astype(np.float32)
    flare = 0.
    # Exposed sockets above the empty jaw. Two bands of hot enamel
    # curl up from the hinges in opposite directions as the cap flies off.
    if lift:
        hinge = abs(abs(st["mouth"])-1.08-.42*abs(np.sin(t*1.54)))
        flare = np.clip((.33-hinge)*12,0,1)*lift
        skull += beam*lift*.8
    build = .16+.84*min(1.,max(0.,s.togo/8))
    gain = s.light*build*(.76+.21*busy+.27*lift)*(1-.15*stare)
    rgb *= gain
    roof = (roof*s.hero_light*(.5+.5*build)).astype(np.float32)
    core = (core*s.hero_light*.72).astype(np.float32)
    for ch in range(3):
        rgb[i,ch] = gain*(enamel*c["bone"][ch]+coals*c["coal"][ch]+flare*c["furnace"][ch])
        rgb[j,ch] = gain*(skull*c["bone"][ch]+heat*c["coal"][ch])+roof*c["furnace"][ch]+core*c["core"][ch]
    rgb *= min(1.,.2+3*f.energy)
