"""Pining Moon. A green ranging beam climbs out of the firs to a pearl moon, with a delayed
echo falling down the other post. Each phrase puts the moon a little further away. When the
bass returns the echo misses, the moon breaks into dust, and the grove lights up from within.
On the next pass both sides fire together through the empty sky."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Pining Moon", "artist": "Chopstick & Johnjon", "bpm": 122.0, "seconds": 336}
SWATCHES = {"fir": "#009972", "beam": "#54ff52", "moon": "#e5fff5",
            "night": "#094be7", "haze": "#08cedd"}


def setup(cube):
    g = Place(cube)
    x,y,z = (a.astype(np.float32) for a in (g.x,g.y,g.z))
    # The two telescopes look up the front posts, then diagonally across the roof
    # by alternate routes to a common reflector at the rear right.
    targets = []
    for chain in ((1,3,7,6),(5,7,6),(1,3,2,6)):
        legs = []
        for j,(a,b) in enumerate(zip(chain,chain[1:])):
            idx,d = cube.route(a,b)
            legs.append((idx,(j+d).astype(np.float32)))
        targets.append(legs)
    sky = np.flatnonzero((z > .74) & (y > .74))
    ground = np.flatnonzero((y < -.76) & (z > -.27))
    pines = x[ground]+.69*(1-z[ground])*np.sign(x[ground])
    trunks = np.flatnonzero((abs(x) > .74) & (z > .77))
    snow = np.flatnonzero((z > -.22) & ((abs(x) > .75) | (y > .8)))
    return dict(score=Score(), pluck=Hero("stab",330,1550), targets=targets,
                sky=sky, sx=x[sky], ground=ground, pines=pines, gy=y[ground],
                trunks=trunks, ty=y[trunks], right=x[trunks] > 0,
                snow=snow, fall=(1-y[snow])*.5 + .21*(1-z[snow]),
                drift=g.lane[snow].astype(np.float32), fleck=g.grain[snow],
                orb=g.gaps[:,6].astype(np.float32), time=0., shots=[], kick=9., clap=9.,
                sub=0., quick=0., tide=0., high=.001, lost=99., moons=0, turn=0, wait=0.)


def add(rgb, idx, hue, amount):
    on = np.flatnonzero(amount > .006)
    where, level = idx[on], amount[on].astype(np.float32)
    for k in range(3):
        rgb[where,k] += hue[k]*level


def render(f,rgb):
    st, c = f.state, f.colour
    h = st["pluck"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(time=0., shots=[], kick=9., clap=9., sub=0., quick=0., tide=0.,
                  high=.001, lost=99., moons=0, turn=0, wait=0.)
    st["time"] += dt
    st["lost"] += dt
    st["wait"] += dt
    st["kick"] = 0. if e.kick else st["kick"]+dt
    st["clap"] = 0. if e.snap else st["clap"]+dt
    st["sub"] += (e.rumble-st["sub"])*(1-np.exp(-dt/.26))
    # No phrase marks. Listen for a sustained change in the level of the recording
    # as well as the kick returning. This catches the much quieter final reprise.
    wave = f.audio.wave
    level = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else f.energy
    st["quick"] += (level-st["quick"])*(1-np.exp(-dt/.55))
    st["tide"] += (level-st["tide"])*(1-np.exp(-dt/7))
    st["high"] = max(st["high"]*np.exp(-dt/400),st["quick"])
    t = st["time"]
    swell = st["quick"] > 1.23*st["tide"] and st["quick"] > .34*st["high"]
    returned = e.drop or (swell and (e.kick or e.beat or h.note))
    if (s.drop and st["lost"] > 10) or (st["lost"] > 36 and t > 12 and returned):
        st["lost"] = 0.
        st["moons"] += 1
        st["shots"].clear()
    age = st["lost"]
    burst = min(1.,max(0.,(21-age)/6))
    sub = st["sub"]
    steady = min(1.,st["tide"]/st["high"]*1.53)
    go = max(burst,steady*(.19+.81*max(e.drive,s.drive)))
    alive = min(1.,3.6*f.energy)
    side = e.beats//8 % 2
    twin = st["moons"] >= 2 or e.beats//16 % 2
    # Wind erases little triangles from the forest line. Kicks send a hill up each post.
    p = st["pines"]
    sway = .11*np.sin(t*np.pi/4+3*p)
    saw = np.abs((3.5*p+sway+.5)%1-.5)*2
    woods = saw > .73-.25*sub+1.05*(st["gy"]+1)
    add(rgb,st["ground"],c["fir"],woods*(.52+.64*go))
    valley = np.abs(p)-(.32+.84*sub)
    add(rgb,st["ground"],c["haze"],(np.abs(valley) < .12+.09*go)*(.37+.52*sub))
    y = st["ty"]
    hill = .14+.37*sub+.14*np.sin(t*np.pi/2)*np.where(st["right"],1.,-1.)
    add(rgb,st["trunks"],c["fir"],(y+1 < hill)*(.24+.52*go))
    if st["kick"] < 1.28:
        edge = y+1-1.61*st["kick"]
        add(rgb,st["trunks"],c["beam"],np.clip(1-np.abs(edge)/.32,0,1)*go*.78)

    # Reflection on the front beam. A clap splits it in two, then the pieces drift back.
    sx = st["sx"]
    centre = .60*np.sin(t*np.pi/16)
    split = .11+.63*min(1.,st["clap"]*2)*np.exp(-st["clap"]*.84)
    off = np.abs(np.abs(sx-centre*.64)-split)
    add(rgb,st["sky"],c["night"],(off < .175+.06*sub)*(.58+.3*go))
    add(rgb,st["sky"],c["moon"],(off < .078+.062*e.crack)*(.35+.40*e.crack)*(1-burst))
    radius = .185-.014*(s.scene%5)+.045*h.level
    orb = np.flatnonzero(st["orb"] < radius)
    rgb[orb] += c["moon"]*(.48*(1-burst))

    # Dust breaks up into long icy streamers and lands in the trees.
    drift = st["drift"]
    depth = (st["fall"]*(1.8+drift)+drift-t*.33)%1
    flecks = (depth < .27+.28*burst) & (st["fleck"] < .38+.47*burst)
    add(rgb,st["snow"],c["haze"],flecks*(.08+.16*go+.31*burst))
    if burst:
        # The full disc crosses the front lintel, then falls in two halves.
        across = abs(sx-.56*np.sin(age*np.pi/4))
        add(rgb,st["sky"],c["moon"],(across < .39)*burst*.66)
        curtain = np.abs(y+.22*np.where(st["right"],1.,-1.)-1.1+2.2*((age*.31)%1))
        add(rgb,st["trunks"],c["moon"],(curtain < .29)*burst*.55)
        add(rgb,st["snow"],c["moon"],(depth < .34)*burst*.52)
        add(rgb,st["ground"],c["moon"],(~woods & (saw < .34))*burst*.46)
    rgb *= s.light*alive*(.30+.70*max(go,steady))

    # The plucked attack sends one narrow pulse. Its silver return takes longer every phrase.
    if (h.note or age == 0.) and (st["wait"] > .61 or age == 0.):
        st["wait"] = 0.
        st["turn"] += 1
        path = (side+st["turn"])%2
        st["shots"] = st["shots"][-2:]+[[path,0.,.21+.19*(s.scene%6),h.pitch]]
        if twin and go > .5:
            st["shots"].append([1-path,0.,.25,h.pitch])
    for shot in st["shots"]:
        path, a, delay, pitch = shot
        road = st["targets"][path if path or s.scene%2 == 0 else 2]
        outward = a*(1.63+.37*pitch)
        back = outward > len(road)
        if back:
            road = st["targets"][1-path]
            distance = len(road) - (outward-len(st["targets"][path])-delay)*1.45
        else:
            distance = outward
        if not back or age > 16:
            for idx,d in road:
                gap = (distance-d)*(-1 if back else 1)
                streak = np.clip(1-gap/(.23+.16*go),0,1)*(gap > -.045)
                line = np.where(np.abs(gap)<.063,1.,streak*.51)
                add(rgb,idx,c["moon" if back else "beam"],line*alive*s.hero_light*.76)
        shot[1] += dt
    st["shots"] = [p for p in st["shots"] if p[1] < 3.9]
    # Keep the reflected pearl and the green beam distinct when the paths cross.
    ceiling = .72/np.maximum(rgb[:,1],.72)
    for k in range(3):
        rgb[:,k] *= ceiling
