"""So Hooked. A maroon tram waits on a running brass cable. The bell
rings twice and the singer keeps trying the grip. Steel jaws come together
and spit gold as the car slips back. At the drop it catches and the car
flies up the hill past disco windows. A counterweight descends, then on
the return trip a whole second car comes down to meet it."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Topic - So Hooked On Your Lovin (Mousse T.'s Disco Shizzle)", "artist": "Selace", "bpm": 120.0, "seconds": 396}
SWATCHES = {"tram":"#cf0328", "brass":"#ff8e00", "cream":"#ffedba",
            "steel":"#64b8dc", "disco":"#07d8ff", "ruby":"#ff1031"}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # Street coordinates in edge lengths. Zero under the DJ, two at
    # the summit. The far pair of rails carry the counterweight.
    upright = cube.posts | cube.corners
    cross = cube.rails & (abs(x)<abs(z))
    hill = np.flatnonzero((z>0)&(upright|cross))
    side = np.flatnonzero(cube.rails & ~cross)
    back = np.flatnonzero(upright&(z<0))
    lines = []
    for sign in (1,-1):
        u = np.where(upright,1+y*.5,np.where(y<0,x*.5*sign,2-x*.5*sign))
        u = np.where(upright&(x*sign<0),3-y*.5,u)
        # Rails along the inner face of the truss, windows along the outer.
        lines.append((u[hill],z[hill]>.998))
    return dict(hero=Hero("voice",280,930),score=Score(),hill=hill,lines=lines,
                x=x,y=y,z=z,grain=g.grain,side=side,back=back,clock=0.,wheel=0.,
                start=0, chapter=0, ring=9., kick=9.,grip=0.,note=9.,tug=0.,
                strike=1,load=0.,slip=0.,pitch=.5)


def beam(rgb,i,col,v):
    j = np.flatnonzero(v>.008)
    rgb[i[j]] += col*v[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",280,930),clock=0.,wheel=0.,start=0,chapter=0,
                  ring=9.,kick=9.,grip=0.,note=9.,tug=0.,load=0.,slip=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        count = s.drops
        if f.track and f.track.phrase:
            count = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                        for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
        st.update(start=e.beats,chapter=count,slip=0.,grip=1.,note=0.)
    st["clock"] += b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["ring"] = 0. if e.snap or s.drop else st["ring"]+b
    if e.snap:
        st["strike"] *= -1
    n = e.beats-st["start"]
    t,q,k = st["clock"],st["ring"],st["kick"]
    dash = min(1.,max(0.,(12.-s.since)/4))
    drive = max(s.drive,dash)
    running = max(dash,min(1.,s.storm*1.35)*drive if s.drops else 0.)
    st["load"] += (e.rumble-st["load"])*(1-np.exp(-b/.15))
    bass = st["load"]
    st["wheel"] += b*(.24+.25*drive+.21*bass)
    roll = st["wheel"]
    st["note"] += b
    if h.note:
        st.update(note=0.,pitch=h.pitch,grip=1.)
        st["tug"] = min(.45,st["tug"]+.11+.16*h.pitch)
    tug = st["tug"]*(1-np.exp(-b/.18))
    st["tug"] -= tug
    st["slip"] = min(.55,st["slip"]*np.exp(-b/.65)+tug)
    st["grip"] = max(st["grip"]*np.exp(-b/.46),h.level*.73)
    grip = st["grip"]
    route = (st["chapter"]+s.scene+1)%2
    act = (s.scene+st["chapter"])%4
    pair = st["chapter"]>1 or n//16%2
    # The first trip is a sudden grab. Then the cars pause at either
    # station, swing through each other or run express on alternate bars.
    phase = s.since if s.drops else t
    if s.since<8:
        way = min(1.,phase/3.25)
        height = 1-(1-way)**2
        if phase>4:
            height = 1-((phase-4)/4)**2
    else:
        p = (phase/(4 if act==3 else 8))%1
        height = .5-.5*np.cos(2*np.pi*p)
        if act==2:
            height = min(1.,max(0.,height*1.45-.22))
        if act==0:
            height = .5*height+.5*round(4*height)/4
    car = .03+1.91*height*running+st["slip"]*(1-.71*running)
    car += .052*np.sin(k*9)*np.exp(-k*3)
    i = st["hill"]
    u,outer = st["lines"][route]
    # The braided cable slips between the two halves of the grip.
    rope = ((u-roll)*5.5)%1
    track = (u<2.48)&(~outer)
    beam(rgb,i,c["brass"],track*(rope<.42)*(.40+.26*bass+.23*drive))
    # Kick rolls a pair of heavy wheels out from the terminus. A
    # double bell throws two concentric arcs round the opposite corner.
    wheels = abs(abs(u)-min(.82,1.34*k))
    beam(rgb,i,c["ruby"],(wheels<.16)*max(0.,1-k)*drive)
    bell = abs(u-(2.5 if st["strike"]>0 else 3.48))
    for delay in (0.,.32):
        age = q-delay
        if 0<=age<.73:
            beam(rgb,i,c["cream"],(abs(bell-age*1.46)<.112)*(1.-age)*(.32+.68*drive))
    # Counterweight and the street seen past the windows. The tiles
    # travel downhill, in large groups when the bass leans into them.
    j = st["back"]
    y,x = st["y"][j],st["x"][j]
    wt = abs(y-.78+1.56*height)
    beam(rgb,j,c["steel"],(wt<.19+.22*bass)*running*(x*(1-2*route)>0)*.56)
    j = st["side"]
    z,x,y = st["z"][j],st["x"][j],st["y"][j]
    street = z*1.92+roll*(1 if n//8%2 else -1)+.22*x+.11*y
    tile = abs(street-np.rint(street))
    lamp = np.where(y>0,.28+.65*e.air,.34+.54*bass)
    beam(rgb,j,c["disco"],(tile<.112+.078*bass)*lamp*running)
    beam(rgb,j,c["brass"],(abs(z-1+2.7*k)<.34)*(y<0)*drive*max(0.,1-k))
    # Alternate squares of light through the windows on the way up.
    far = (u>2.53)&(u<3.46)
    panes = abs((u*5+roll)%1-.5)
    # The station windows come on one floor at a time until the grip catches.
    lit = (u<2.62+.75*min(1.,t/24)) if not s.drops else (u<3.5)
    beam(rgb,i,c["disco"],far*lit*(panes<.14+.085*running)*(.12+.66*running+.18*e.air))
    dim = .16+.84*min(1.,s.togo/8)
    rgb *= s.light*dim*(1-.24*grip)
    # Maroon ends, three lit windows, a cream headlamp. On the first
    # few beats the second car is still inside the upper station.
    steam = s.hero_light*(.34+.66*min(1.,s.togo/7))
    for other in range(1+int(bool(pair and running>.25))):
        if other:
            u,outer = st["lines"][1-route]
            middle = 2.-car
        else:
            middle = car
        gap = u-middle
        size = .39+.065*e.thump+.057*dash
        body = abs(gap)<size
        window = (abs(gap)<.245)&(abs((gap*6.3+.5)%1-.5)<.315)&outer
        strength = steam*(.72+.22*drive+.23*dash)*(.73 if other else 1.)
        beam(rgb,i,c["tram"],body*(~window)*strength)
        beam(rgb,i,c["cream"] if not other else c["disco"],window*strength)
        beam(rgb,i,c["cream"],(abs(gap-size)<.053)*strength)
        # The steel jaws close on each sung syllable, casting loose
        # flecks on both sides. Keep a dark slot next to the cable.
        pinch = .072+.27*(1-grip)*(1-.68*dash)
        jaw = abs(abs(gap)-pinch)
        if not other:
            steel = (jaw<.055)&(~outer | (grip>.63))
            slot = (jaw<.083)&(~outer | (grip>.63))
            rgb[i[slot]] *= .08
            rgb[i[steel]] += c["steel"]*(.50+.62*grip)*steam
            # A brass rivet between the two halves when the cable bites.
            beam(rgb,i,c["brass"],(abs(gap)<.031)*max(grip,dash)*steam)
        age = st["note"]
        if age<.69:
            spray = abs(abs(gap)-size-.94*age)
            sparks = (spray<.142+.10*st["pitch"])*(st["grain"][i]>.28+age*.68)
            beam(rgb,i,c["brass"],sparks*steam*1.21)
    rgb *= min(1.,.16+3.2*f.energy)
