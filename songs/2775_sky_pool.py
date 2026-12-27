"""Rich Kids. A turquoise pool hangs between two apartment towers. A swimmer
blots out its glass bottom, a gold tap drips on the snare and the riff
picks out a penthouse window. Kicks send the lifts shooting up through ten
floors. At the drop a crack races across the glass, both halves of the pool
fall, and the kids on the pavement get the pool, the gold and the riff.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Rich Kids", "artist": "Hamilton", "bpm": 174.0, "seconds": 248}
SWATCHES = {"tile": "#005899", "pool": "#00f9cb", "foam": "#adfff5",
            "window": "#bd6211", "gold": "#ffcb28"}
KNOBS = {"Depth": Knob(1., .55, 1.5), "Laps": Knob(1., .25, 2.5)}
PADS = {"Crack": Pad("fire", "pool"), "Tip": Pad("fire", "gold")}


def setup(cube):
    x, y, z = (cube.xyz/1.30).T.astype(np.float32)
    walls = np.flatnonzero(cube.posts)
    street = np.flatnonzero((cube.rails | cube.corners)&(y<0))
    sky = np.flatnonzero((cube.rails | cube.corners)&(y>0))
    u = np.where(abs(x)<abs(z), x, z)
    # One address for each flat, including the return round the back.
    height = (1+y[walls])*.5
    floor = np.minimum(9, (height*10).astype(int))
    flat = floor + 10*(x[walls]>0) + 20*(z[walls]<0)
    return dict(hero=Hero("lead", 345, 775), score=Score(), x=x, z=z, walls=walls,
                street=street, sky=sky, u=u, height=height, floor=floor, flat=flat,
                pane=abs(height*10-floor-.5)<.32, shade=cube.rng.random(40),
                lap=0., time=0., kick=9., drip=9., age=999., count=0, side=1,
                note=99., pitch=.5, low=0., start=0, taps=0)


def draw(rgb, i, colour, amount):
    j = np.flatnonzero(amount>.008)
    rgb[i[j]] += amount[j,None]*colour


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead", 345, 775), kick=9., drip=9., age=999., note=99.,
                  lap=0., time=0., count=0, start=0, low=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    # A cue after the chorus should find the pool down on the street.
    if st["age"] >= 999 and f.track and f.track.phrase and not s.drop:
        if any(p.kind == "chorus" and p.end <= (f.track.elapsed or 0) for p in f.track.phrases):
            st["age"] = 32.
    st["time"] += b
    t = st["time"]
    if s.drop or f.pad["Crack"].pressed:
        st.update(age=0., start=e.beats, count=0)
    else:
        st["age"] += b
    age = st["age"]
    rush = np.clip((12-age)/3,0,1)
    go = max(s.drive, rush)
    n = e.beats-st["start"]
    change = n//8
    scene = change//4%4
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    if e.snap or f.pad["Tip"].pressed:
        st["drip"] = 0.
        st["taps"] += 1
    else:
        st["drip"] += b
    st["note"] += b
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.15 and st["note"]>.27):
        st.update(note=0., pitch=h.pitch, count=st["count"]+1, side=-st["side"])
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.14))
    bass = st["low"]
    st["lap"] += b*f.knob["Laps"]*(.17+.16*go+.13*bass)
    lap = st["lap"]
    k, dr = st["kick"], st["drip"]
    sound = max(.65*h.level, np.exp(-st["note"]/.45))
    # Once broken, the water stays below. The later quieter bars show the
    # empty pool in outline, with the reflection of the party underneath.
    street = age < 900
    crash = age < 2.4
    i = st["walls"]
    y, x, z = st["height"], st["x"][i], st["z"][i]
    face = np.where(z>0,1.,.12+.24*rush)
    flats = st["flat"]
    if e.beat and e.beats%4 == 0:
        st["shade"] = np.roll(st["shade"], 3 if change%2 else -7)
    window = st["pane"] & (st["shade"][flats] < (.20+.22*go))
    draw(rgb,i,c["window"], window*face*(.59+.27*e.air))
    # Express lifts on opposite banks cross on every other eight.
    pos = np.where((x<0)&(change%2==1),1-y,y)
    cab = abs(pos-(.05+1.23*k))
    draw(rgb,i,c["gold"], (cab<.115)*go*face*(.15 if crash else 1.)*max(0.,1-.68*k))
    # Bass pushes down on the glass. The crack reaches the two towers at
    # different times, then gravity takes over.
    width = f.knob["Depth"]*(.071+.20*bass+.08*rush)
    if crash:
        fall = np.clip((age-.18-.31*(x>0))/1.64,0,1)
        level = .97-.97*fall**2
        dist = y-level
        draw(rgb,i,c["pool"], (abs(dist)<.27)*(.52+.48*face))
        draw(rgb,i,c["foam"], (abs(dist+.22)<.05)*face)
    else:
        dist = (y if street else 1-y)-width*(.88+.22*x*np.sin(lap*2))
        draw(rgb,i,c["tile"], (dist<0)*face*(.74+.26*go))
        draw(rgb,i,c["pool"], (abs(dist)<.055+.045*go)*face*(.51+.49*go))
    # The tap changes buildings. It splashes on the pavement one beat later.
    tap = (x>0)==bool(st["taps"]%2)
    bead = abs(y-(1-.93*dr**2))
    draw(rgb,i,c["gold"], (bead<.105)*tap*(z>0)*1.12)
    draw(rgb,i,c["gold"], (bead<.17)*~tap*(z>0)*go*.47*(change%2))
    # At first only the lit windows answer the hook. After impact the
    # very same intervals shoot out of the flooded street as fountains.
    pitch = st["pitch"]
    side = x*st["side"]>0
    if street and not crash:
        jet = (.31+.63*pitch)*max(0.,1-(st["note"]-.29)**2)
        jets = (y<jet)&((y>.09)|st["pane"])&(side|(scene%2==1))
        draw(rgb,i,c["pool"], jets*face*sound*(z>0))
        solo = (abs(y-jet)<.091)*side*(z>0)
    else:
        home = (2+round(6*pitch))*.1+.05
        solo = (abs(y-home)<.106)*side*(z>0)
    # Swimmer and negative wake in the suspended sheet. The same shadow
    # goes under the DJ at the drop, with a white lip rolling behind it.
    i = st["street"] if street and not crash else st["sky"]
    u, z = st["u"][i], st["z"][i]
    front = z>.79
    reach = .84*np.sin(lap)
    shadow = abs(u-reach)
    edge = (abs(st["x"][i])>.78)&(z>.06+.26*np.cos(lap))
    water = front | edge
    ripples = .5+.5*np.sin(12*u+3*np.sin(4*u-lap)-t*1.8)
    if crash:
        rift = abs(u)-age*1.85
        water = water & (rift>0)
        draw(rgb,i,c["foam"], (abs(rift)<.13)*front)
    sheet = water*(shadow>(.0 if crash else .30+.13*sound))
    draw(rgb,i,c["pool"],sheet*(.54+.38*ripples))
    draw(rgb,i,c["foam"], (abs(shadow-.38)<.045)*water*.72)
    # Reflected caustics. The split sends them running outwards.
    i = st["sky"] if street and not crash else st["street"]
    u, z = st["u"][i], st["z"][i]
    wave = np.sin((9+2*(scene%2))*u+2*np.sin(5*u+lap)-t*1.8)
    fleck = (wave>.55)&(z>.20)
    draw(rgb,i,c["tile"],fleck*(.48+.46*go))
    draw(rgb,i,c["pool"],fleck*(wave>.85)*(.28+.42*bass))
    if street and age>1.68:
        i = st["street"]
        r = abs(st["u"][i])
        foam = abs(r-((age-1.68)%2)*.58)
        draw(rgb,i,c["pool"], (foam<.34)*rush*.91)
        draw(rgb,i,c["foam"], (foam<.08)*rush*.66)
    i = st["street"]
    splash = abs(abs(st["u"][i])-(1-1.75*(dr-1)))
    crowd = (abs(np.sin(15*st["u"][i]+change))>.94)&(st["z"][i]>.68)
    draw(rgb,i,c["gold"], crowd*(.44+go*e.air)+(splash<.14)*(dr>1)*.8)
    if crash:
        # Leave a dark street until the leading lip reaches it.
        rgb[i] *= .11+.89*np.clip((age-1.45)*3,0,1)
    rgb *= s.light*(.18+.82*min(1.,s.togo/9))*(.86+.14*rush)
    draw(rgb,st["walls"],c["foam"],solo*sound*s.hero_light)
    rgb *= min(1.,.15+3*f.energy)
