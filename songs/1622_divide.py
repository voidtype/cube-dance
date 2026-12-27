"""River Deep, Mountain High. One pen draws a jade plunge down the left wall, a
fast river along the floor and a climb up the right to a snowy ridge. The line folds
over the far walls and joins itself. Céline moves the snowline with her voice.
On the chorus the landscape flips. White peaks hang down and rapids run overhead.
On the reprise the two ends trade places and a second river breaks through the divide.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Céline Dion - River Deep, Mountain High", "artist": "", "bpm": 166.9, "seconds": 250}
SWATCHES = {"pool": "#0035c4", "jade": "#00cc77", "foam": "#84ffdb",
            "slate": "#3952cd", "snow": "#f1fffc"}
KNOBS = {"rapids": Knob(1,.3,2), "summit": Knob(1,.48,1.5)}
PADS = {"invert": Pad("toggle","jade"), "avalanche": Pad("fire","snow")}


def landscape(cube, flip, mirror):
    # Unroll one continuous eight-edge fold. Corners belong to the bend,
    # never to the spare rails that end there.
    x,y,z = (cube.xyz / 1.3).T
    x,y = x*mirror,y*flip
    p = cube.posts | cube.corners
    across = (~p)&(abs(x)<abs(z))
    deep = (~p)&(~across)
    path = p | (across & (y<0)) | (deep & (y>0))
    u = np.where(z>0,np.where(x<0,.5-.5*y,2.5+.5*y),
                 np.where(x>0,4.5-.5*y,6.5+.5*y))
    u[across] = np.where(z>0,1.5+.5*x,5.5-.5*x)[across]
    u[deep] = np.where(x>0,3.5-.5*z,7.5+.5*z)[deep]
    # Keep the outermost strip continuous while the river and snow change width.
    spine = (np.sort(np.abs(cube.xyz),axis=1)[:,1]>1.245) | cube.diagonals
    i,j = np.flatnonzero(path),np.flatnonzero(~path)
    return (i,u[i].astype(np.float32),spine[i],z[i]>.65,p[i],j,
            np.where(across,x,z)[j],across[j],z[j]>.6)


def setup(cube):
    return dict(score=Score(), voice=Hero("voice",480,1260),
                maps={(f,m):landscape(cube,f,m) for f in (1,-1) for m in (1,-1)},
                grain=cube.rng.random(cube.n).astype(np.float32),
                run=0., age=0., punch=9., crack=9., syllable=9., crest=.34, note=.5,
                tide=0., slide=9., echo=1, count=0)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(voice=Hero("voice",480,1260),run=0.,age=0.,punch=9.,crack=9.,
                  syllable=9.,crest=.34,note=.5,tide=0.,slide=9.,echo=1,count=0)
    h = st["voice"]
    s = st["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    st["age"] += b
    st["punch"] = 0. if e.kick or s.drop else st["punch"]+b
    st["crack"] = 0. if e.snap else st["crack"]+b
    st["syllable"] += b
    st["slide"] += b
    if e.snap:
        st["echo"] *= -1
    if h.note or (h.on and abs(h.pitch-st["note"])>.20 and st["syllable"]>.32):
        st.update(syllable=0.,note=h.pitch)
    if s.drop:
        st.update(slide=0.,count=st["count"]+1)
        if f.track and f.track.phrase:
            st["count"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                              for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.18)
    if f.pad["avalanche"].pressed:
        st["slide"] = 0.
    n = int(s.since) if s.drops else e.beats
    double = st["count"]>=2
    invert = s.since<(32 if double else 24)
    if f.pad["invert"].active:
        invert = not invert
    sign = -1 if invert else 1
    mirror = -1 if double or (not s.drops and s.scene%3==2) else 1
    i,u,spine,front,post,j,d,sky,near = st["maps"][sign,mirror]
    grain = st["grain"][i]
    bright = float(np.clip((11-s.since)/3,0,1))
    go = max(float(s.drive),bright)
    st["tide"] += (e.rumble-st["tide"])*(1-np.exp(-b/.24))
    low = float(st["tide"])
    st["run"] += b*f.knob["rapids"]*(.23+.42*go+.33*low)
    flow = float(st["run"])
    pulse = float(np.exp(-st["syllable"]/.36))
    voice = max(float(h.level),pulse)
    # Each syllable cuts a fresh snow cap. Higher tones haul the dividing line up.
    height = min(.98,(.28+.54*st["note"]+.21*voice)*f.knob["summit"])
    st["crest"] += (height-st["crest"])*(1-np.exp(-b/.14))
    crest = float(st["crest"])
    # One unbroken ink line, drawn from the crowd's left. The far side
    # stays in shadow until the chorus, even when the water is running hard.
    v = u-4*(u>=4)
    down = v<2
    view = np.where(front,1.,.042+.026*go+.19*bright).astype(np.float32)
    ink = (u<min(8.,.72+st["age"]*.62))*spine
    layer = np.zeros((len(i),3),np.float32)
    def lay(tone,w):
        for q in range(3):
            layer[:,q] += c[tone][q]*w

    lay("jade",ink*down*view*.46)
    lay("slate",ink*(~down)*view*.68)
    # Long scoops in the current, widening with the bass. Speed doubles
    # on the descent and drops in the pool at the foot of each post.
    course = np.where(v<1,.64*v,.64+(v-1)*1.36)
    chop = (2.3 if n//8%2 else 1.55)*course-flow
    rip = abs(chop-np.rint(chop))
    depth = .075+.064*low+.045*go
    water = down*(rip<depth)*view
    lay("pool",water*(.63+.34*go))
    lay("jade",water*(.46+.44*low))
    lay("foam",water*(rip<.042)*(.26+.37*e.air))
    # A kick hits the bend and throws spray back up the slope and across
    # the floor. A snare sends a fracture down through the snow.
    k,slap = st["punch"],st["crack"]
    surge = abs(abs(v-1)-k*1.4)
    lay("foam",(surge<.114)*view*max(0.,1-k)*(.28+.66*go))
    rift = abs(v-3+slap*1.48)
    lay("snow",(rift<.104)*view*max(0.,1-slap)*(.24+.55*go))
    # Growing mass beneath the singing edge, cut into alternating terraces.
    slope = v-2
    rock = (slope>=0)&(slope<crest)
    terrace = (slope*4.5-.16*flow)
    steps = abs(terrace-np.rint(terrace))<.32
    lay("slate",rock*steps*view*(.42+.35*go))
    cap = abs(slope-crest)
    body = (cap<.085+.084*voice+.035*bright)*view
    # At the flip, snow slides off the hanging peak in a narrowing cone.
    if st["slide"]<5:
        age = float(st["slide"])
        edge = abs(v-3)-.32*age*age
        chute = (edge<.30)&(edge>-.74)&(~down)
        lay("foam",chute*view*(.35+.65*(grain>.45)))
        lay("jade",down*(v<.22+age*.63)*view*max(0.,1-age/5))
    if double and invert:
        lay("jade",steps*post*(~down)*(~spine)*view*(.44+.27*low))

    # The spare front rail catches the snare as two banks of a ravine.
    centre = abs(d) if n//16%2 else d*st["echo"]
    snow = abs(centre-(-.68+slap*2.6))<.29
    local = np.where(near,1.,.06+.13*bright).astype(np.float32)
    mist = (abs(d)<.12+.22*voice)*sky*local*(.23+.44*voice)
    branch = abs(d*1.55-.33*flow-np.rint(d*1.55-.33*flow))<.15
    rail = np.zeros((len(j),3),np.float32)
    for q in range(3):
        rail[:,q] = (c["foam"][q]*snow*local*max(0.,1-slap)*(.45+.54*go)
                     +c["slate"][q]*mist+c["jade"][q]*branch*(~sky)*local*(.22+.55*go)
                     +c["snow"][q]*sky*bright*branch*local*.86)
    wait = min(1.,.23+.77*s.togo/8)
    layer *= s.light*wait*(1-.18*voice)
    lay("snow",body*(.54+.63*voice)*s.hero_light)
    lay("foam",(cap<.066)*pulse*view*s.hero_light)
    layer[~front] *= .55+.45*bright
    rgb[i] = layer
    rgb[j] = rail*s.light*wait
    rgb *= min(1.,.16+3*f.energy)
