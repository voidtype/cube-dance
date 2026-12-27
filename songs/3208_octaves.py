"""Infinity as a Shepard tone made of light. A violet octave is born below
while its rose-gold double disappears overhead. Three voices drift apart,
each syllable pulling a pearl through one of them. As the build closes
they agree. The drop rolls the entire chord up and over the roof, back
under the floor. Next time one side falls forever while the other climbs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Infinity - feat. ILIRA, iiola & Tom Cane",
        "artist": "Wilkinson, ILIRA, iiola, Tom Cane", "bpm": 174.0, "seconds": 213}
SWATCHES = {"violet":"#5413fd", "orchid":"#eb15bf", "rose":"#ff794f", "pearl":"#ffe5fc"}
KNOBS = {"Ascent": Knob(1.,.3,2.1), "Voicing": Knob(1.,.5,1.55)}
PADS = {"Overtone": Pad("fire","pearl"), "Inversion": Pad("toggle","orchid")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Two continuous stairs from the centre of the floor beam to the
    # centre of the roof beam. Correct for the thickness of the truss.
    face = np.flatnonzero(z>.78)
    m = np.maximum(abs(x),abs(y))+1.e-6
    a = np.where(abs(x)>abs(y),1+.5*y/m,np.where(y>0,2-.5*abs(x)/m,.5*abs(x)/m))
    u = a[face].astype(np.float32)
    track = np.where(abs(x)>abs(y),abs(x),abs(y))
    # Fold the octave over the roof onto the four receding beams.
    arms = np.flatnonzero((abs(x)>.77)&(z<=.78)&cube.rails)
    rear = np.flatnonzero((z<-.77)&(cube.posts|cube.corners))
    return dict(hero=Hero("voice",330,865), score=Score(), face=face, u=u,
                side=np.sign(x[face]), lane=(track[face]-.92)*.49,
                arms=arms, distance=.5-.5*z[arms], up=np.sign(y[arms]),
                rear=rear, back=y[rear], bx=np.sign(x[rear]), diag=cube.diagonals[face],
                t=0., phase=0., lift=0., tilt=0., bass=0., kick=9., snare=9.,
                phrase=0, base=0, shift=0., answer=1, last=.4, age=9., call=0,
                sings=np.zeros(3,np.float32), pitch=np.zeros(3,np.float32))


def window(d,r):
    return np.clip((r-abs(d))*55+.5,0,1)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(t=0.,phase=0.,lift=0.,tilt=0.,bass=0.,kick=9.,snare=9.,
                  phrase=0,base=0,shift=0.,age=9.,hero=Hero("voice",330,865))
        st["sings"][:] = 0
        st["pitch"][:] = 0
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        st.update(base=e.beats,phrase=s.drops,phase=0.,shift=0.,tilt=0.)
        if f.track and f.track.phrase:
            st["phrase"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    n = e.beats-st["base"]
    act = (s.scene+st["phrase"])%4
    st["t"] += dt
    t = st["t"]
    fan = min(1.,max(0.,(11-s.since)/3))
    go = max(fan,s.drive)
    chorus = max(fan,s.storm if st["phrase"] else 0.)
    build = min(1.,max(0.,1-s.togo/16))
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.18))
    bass = st["bass"]
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["snare"] = 0. if e.snap else st["snare"]+dt
    if e.snap:
        st["answer"] *= -1
    k,a = st["kick"],st["snare"]
    # New syllables and changes inside sustained vowels choose a new
    # octave. A second call can catch the first while it is still rising.
    st["age"] += dt
    st["sings"] *= np.exp(-dt/.68)
    if h.note or (h.on and abs(h.pitch-st["last"])>.21 and st["age"]>.32) or f.pad["Overtone"].pressed:
        j = (st["call"]+(2 if h.pitch>st["last"] else 1))%3
        st.update(call=j,last=h.pitch,age=0.)
        st["sings"][j] = 1.
        st["pitch"][j] = h.pitch-.5
    if h.on:
        st["sings"][st["call"]] = max(st["sings"][st["call"]],.65*h.level)
    # The fundamental never resets between notes. Kicks give it a short
    # upward shove. Bass changes the size of the interval occupied by light.
    if e.kick:
        st["lift"] += .105*go
    shove = st["lift"]*(1-np.exp(-dt/.17))
    st["lift"] -= shove
    pace = (.079+.10*go+.095*chorus+.074*fan)*f.knob["Ascent"]
    st["phase"] = (st["phase"]+dt*pace+shove)%3
    phase = st["phase"]
    inv = (st["phrase"]>=2 and chorus>.48) ^ f.pad["Inversion"].active
    # Alternate between a canon and two unison stacks. Lock both halves
    # together for the last bar of the build and the first drop.
    st["tilt"] += ((.22 if n//8%2 else -.13)-st["tilt"])*(1-np.exp(-dt/.72))
    lean = st["tilt"]*(1-build)*(1-fan)
    i,u,side = st["face"],st["u"],st["side"]
    face = np.zeros((i.size,3),np.float32)
    coord = np.where(side>0,2-u,u) if inv else u
    coord = coord+lean*side+st["lane"]
    width = (.088+.057*bass+.038*fan)*f.knob["Voicing"]
    bend = (.13+.084*(act==3))*(1-fan)*(1-build)
    # The copies are a whole face apart. Soft endpoints let the bottom
    # copy take over from the top, preserving the illusion of endless rise.
    env = np.clip(.26+1.55*np.minimum(u,2-u),0,1)
    first = not st["phrase"] and s.opened<24
    for j,tone in enumerate(("violet","orchid","rose")):
        voice = st["sings"][j]
        drift = bend*np.sin(t*(.52+.19*j)+2.1*j)
        pos = (phase+j+drift+voice*st["pitch"][j]*.27)%3
        gap = coord*1.5-pos
        gap -= 3*np.rint(gap/3)
        level = .42+.30*go+.26*fan
        # One soloist, then two, then the full chord. Leave a pale
        # moving core wherever a voice cuts through the quiet opening.
        if first and j:
            level *= max(voice,min(1.,max(0.,(s.opened-8*j)/7)))
        bar = window(gap,width+.081*voice)*env
        halo = window(gap+.244,.034+.036*go)*env
        face += (bar*level+halo*(.23+.24*go)*min(1.,level*1.45))[:,None]*c[tone]
        face += (window(gap,.04+.064*voice)*voice*1.25)[:,None]*c["pearl"]
    # A kick spreads an interval from the middle of the floor, a snare
    # cracks a high one in half, the brighter shard changing sides.
    foot = u-.05-1.04*k
    crown = 1.98-u-1.33*a
    face += (window(foot,.19+.12*bass)*max(0.,1-k)*go)[:,None]*c["violet"]
    face += (window(crown,.179)*max(0.,1-a)*(.55+.43*(side==st["answer"]))*go)[:,None]*c["rose"]
    face += (st["diag"]*np.maximum(0.,1-abs(u-.99)*1.2)*(.10+.42*e.air+.35*e.crack)*go)[:,None]*c["orchid"]
    # Opening chord blooms outwards in two halves like a zoom lens.
    if fan:
        # The second time the two halves pass each other like a pair
        # of scissors, with one bright cut sweeping the whole front.
        arch = abs(u-1)-.94*abs(np.sin(s.since*np.pi/4))
        if inv:
            arch = (u-1)*side-.93*np.sin(s.since*np.pi/2)
        face += (window(arch,.146)*fan*.84)[:,None]*c["orchid"]
        face += (window(arch,.057)*fan*.84)[:,None]*c["pearl"]
    rgb[i] = face
    i,d,top = st["arms"],st["distance"],st["up"]
    away = d*top-phase
    away -= np.rint(away)
    form = window(away,.067+.058*bass+.061*fan)
    rgb[i] += (form*(.10+.46*go+.34*fan))[:,None]*c["violet"]
    out = np.where(top>0,a,k)
    rgb[i] += (window(d-1.3*out,.138)*np.maximum(0.,1-out)*go)[:,None]*c["orchid"]
    # The rear answer becomes a contrary line every other sixteen beats.
    i = st["rear"]
    response = st["back"]*(1.04 if n//16%2 else .68)+phase+.28*st["bx"]
    echo = window(response-np.rint(response),.086+.054*chorus)
    rgb[i] += (echo*(.19+.4*go+.21*fan))[:,None]*c["orchid" if act%2 else "violet"]
    rgb *= min(1.,.13+3.2*f.energy)*s.light*(1-.82*build**1.5)
