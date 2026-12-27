"""The last tower in the sun. A blue shadow climbs a copper facade and
each syllable catches one pair of windows in rose gold. A last slit of
light hangs in the penthouse. At the drop the dark building gives the
evening back, a staircase of coral rooms igniting from the lobby up.
On the return it pours out of the roof in two interlocking cascades."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Afterglow", "artist": "Wilkinson/Becky Hill", "bpm": 174.0, "seconds": 225}
SWATCHES = {"glass": "#184bec", "copper": "#ff721a", "rose": "#ff2867",
            "coral": "#ff3928", "sun": "#ffdda1"}
KNOBS = {"windows": Knob(1., .48, 1.34), "memory": Knob(1., .35, 1.8)}
PADS = {"penthouse": Pad("fire", "sun"), "sunset": Pad("hold", "copper")}
FLOORS = 9


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    posts = np.flatnonzero(cube.posts)
    # Each strip faces a different compass point. Recess the glass
    # between dark sills, leaving the outer mullions to catch the sun.
    a = y[posts]
    height = (a-a.min())/(a.max()-a.min())
    floor = height*(FLOORS-.001)
    rails = np.flatnonzero(cube.rails)
    across = np.where(abs(x)<abs(z),x,z)[rails]
    front = z[rails]>.80
    side = abs(z[rails])<=.80
    corners = np.flatnonzero(cube.corners)
    return dict(score=Score(), hero=Hero("voice",365,1050), posts=posts,
                level=floor.astype(int), pane=abs(floor%1-.5), y=height,
                right=x[posts]>0, near=z[posts]>0, outer=cube.normals[posts,2]>.1,
                rails=rails, u=across, top=y[rails]>0, front=front, side=side,
                rail_gain=np.where(front,1.,np.where(side,.235,.052)).astype(np.float32),
                corners=corners, upper=y[corners]>0, east=x[corners]>0,
                lobby=z[corners]>0, lattice=cube.diagonals[corners],
                clock=0., sunline=.15, stored=np.zeros((2,FLOORS),np.float32),
                notes=np.zeros(FLOORS,np.float32), pitch=.5, note=8., syllable=0,
                kick=9., snare=9., ray=9., start=0, bank=0, low=0., phase=0.,
                reflection=0., west=1, lit=False)


def add(rgb, i, col, level):
    k = np.flatnonzero(level>.008)
    rgb[i[k]] += col*level[k,None].astype(np.float32)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",365,1050),clock=0.,sunline=.15,note=8.,
                  kick=9.,snare=9.,ray=9.,start=0,low=0.,phase=0.,reflection=0.,
                  bank=0,west=1,lit=False)
        st["stored"].fill(0)
        st["notes"].fill(0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    for k in ("clock","kick","snare","note","ray","phase"):
        st[k] += dt
    if s.drop:
        st.update(start=e.beats,bank=s.drops,kick=0.,ray=0.,phase=0.,lit=True)
        if f.track and f.track.phrase:
            seq = f.track.phrases
            st["bank"] = max(s.drops,sum(p.kind=="chorus" and (not k or seq[k-1].kind!="chorus")
                for k,p in enumerate(seq) if p.time <= (f.track.elapsed or 0)+.2*s.span))
        st["stored"].fill(0.)
    if st["lit"] and s.since>22 and (s.calm>6 or s.togo<40):
        st.update(lit=False,sunline=.22)
    if f.pad["penthouse"].pressed:
        st["ray"] = 0.
    if e.kick:
        st["kick"] = 0.
    if e.snap:
        st["snare"] = 0.
        st["west"] *= -1
    st["notes"] *= np.exp(-dt/.75)
    if h.note or (h.on and abs(st["pitch"]-h.pitch)>.144 and st["note"]>.27):
        st.update(note=0.,pitch=h.pitch,syllable=st["syllable"]+1)
        k = int(round(h.pitch*(FLOORS-1)))
        st["notes"][k] = 1.
        st["stored"][st["syllable"]%2,k] = 1.
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.18))
    low, age = st["low"],s.since
    lift = max(0.,min(1.,(13-age)/4))
    go = max(lift,s.drive)
    kick,snap = np.exp(-st["kick"]/.4),np.exp(-st["snare"]/.38)
    n = e.beats-st["start"]
    act, flip, fold = n//32%3,n//8%2,n//16%2
    second = st["bank"]>=2
    live = st["lit"]
    st["reflection"] += dt*(.1+.4*go+.57*low)
    memory = f.knob["memory"]
    st["stored"] *= np.exp(-dt/(memory*(5.8 if live else 2.5)))
    # The shade moves up a storey at a time, leaving only the cornice.
    if not live:
        to = min(1.08,st["sunline"]+.0058*dt)
        if s.togo<40:
            to = max(to,1.08-s.togo/51)
        st["sunline"] = to
    shadow = .08 if f.pad["sunset"].held else st["sunline"]
    opened = np.ones_like(st["stored"])
    for wing in range(2):
        if live and age<6:
            order = np.arange(FLOORS)
            if second:
                order = FLOORS-1-order+((order+wing)%2)*1.5
            after = age-.42*order-.17*wing
            opened[wing] = after>=0
            energy = np.where(after>=0,np.exp(-np.maximum(after,0)/(5*memory)),0.)
            np.maximum(st["stored"][wing],energy,out=st["stored"][wing])
        # A bass hit lights two floors, then a snare sends a lift the other way.
        if e.kick and go>.3:
            floor = (n*2+wing*(3 if fold else 1))%FLOORS
            if flip:
                floor = FLOORS-1-floor
            st["stored"][wing,floor] = 1.
            st["stored"][wing,(floor+1)%FLOORS] = .82
        if e.snap and wing==(st["west"]>0) and go>.3:
            st["stored"][wing,(8-n)%FLOORS] = 1.

    i,y,right,level = st["posts"],st["y"],st["right"],st["level"]
    depth = np.where(st["near"],1.,.051+.047*go+.086*lift).astype(np.float32)
    window = np.clip((f.knob["windows"]*(.195+.074*low+.042*lift)-st["pane"])*32,0,1)
    sun = (level+.5)/FLOORS>shadow
    warmth = st["stored"][right.astype(int),level]
    stripe = np.where(st["outer"],1.,.52).astype(np.float32)
    if not live or f.pad["sunset"].held:
        dusk = min(1.,shadow*1.25)
        tone = c["copper"]*(1-dusk)+c["rose"]*dusk
        add(rgb,i,tone,sun*window*depth*(.52+.26*low+.2*kick))
        add(rgb,i,c["glass"],(~sun)*window*depth*stripe*(.26+.33*go))
    else:
        # The afterimage drifts between wings in a later chorus.
        depth *= opened[right.astype(int),level]
        row = (level+right*fold+n//2)%3
        shutters = np.where(row==act,.29,1.) if not lift else 1.
        add(rgb,i,c["coral"],window*depth*warmth*shutters*1.22)
        add(rgb,i,c["rose"],window*depth*warmth**3*.7)
        add(rgb,i,c["glass"],window*depth*(warmth<.22)*.38*stripe)
    # Lift doors open on the kick and the reflected car falls on the snare.
    up = st["kick"]*1.45
    down = st["snare"]*1.68
    if second and live:
        y = np.where(right,y,1-y)
    beam = np.clip((.145+.09*low-abs(y-up))*14,0,1)
    fall = np.clip((.123-abs(y-1+down))*16,0,1)
    add(rgb,i,c["copper"],beam*depth*go*(.4+.6*window))
    add(rgb,i,c["rose"],fall*depth*go)
    # Roof and wet pavement reflect different slices of the same windows.
    j,u,top = st["rails"],st["u"],st["top"]
    gain = st["rail_gain"] * (st["front"] | ((u>-.28) & st["side"] & (top==bool(flip))))
    if live and age<4:
        gain = gain*(.65+.35*(top==second))
    t = st["reflection"]
    glass = u*(3.6 if fold else 2.5)+t*(1 if flip else -1)
    reflected = abs(glass-np.rint(glass))<.094+.102*low
    street = reflected*(~top)*gain*(.41+.46*go)
    add(rgb,j,c["glass"],street)
    toe = abs(abs(u)-min(1.4,st["kick"]*1.82))<.21+.12*low
    add(rgb,j,c["coral"] if live else c["copper"],toe*(~top)*gain*go)
    # Copper fins of the penthouse pivot on the backbeat.
    slat = u*4+.46*snap+st["west"]*.2
    fins = abs(slat-np.rint(slat))<.12+.14*snap
    roof = top*gain
    add(rgb,j,c["rose"] if live else c["copper"],roof*fins*(.34+.31*go+.24*lift))
    cut = abs(u-st["west"]*(1-2.27*st["snare"]))<.33
    add(rgb,j,c["sun"],cut*roof*go*.8)
    if lift:
        spill = abs(abs(u)-.84*np.sin(age*1.36))<.38
        add(rgb,j,c["coral"],spill*gain*lift*(top if second else ~top))
    # Corner trusses are the lobby and rooftop braces, never solid boxes.
    k,high = st["corners"],st["upper"]
    diagonal = st["east"] ^ high
    side = (diagonal==bool(flip)) | (lift>.1)
    truss = st["lattice"] ^ bool(fold)
    brace = side*truss*st["lobby"]*(.36+.45*go+.29*lift)
    add(rgb,k,c["coral"] if live else c["glass"],brace)
    add(rgb,k,c["copper"],(~truss)*st["lobby"]*np.where(high,snap,kick)*go)
    rgb *= s.light*(.20+.8*min(1.,s.togo/9))*(1-.22*h.shine)

    # Sung syllables open one bright pair of windows, leaving the previous
    # floor visible. A thin gold glint races along the roof to that address.
    voice = st["notes"][level]*window
    add(rgb,i,c["sun"],voice*depth*s.hero_light)
    note = max(.68*h.level,np.exp(-st["note"]/.56))
    centre = (st["pitch"]-.5)*1.35
    pane = abs(u-centre)<.13+.22*note
    add(rgb,j,c["sun"],pane*note*roof*s.hero_light)
    if st["ray"]<2.:
        ray = abs(abs(u)-st["ray"]*.67)<.31
        add(rgb,j,c["sun"],ray*roof*s.hero_light)
    rgb *= (.24+.76*min(1.,3*f.energy))*(.7+.29*go+.23*lift)
