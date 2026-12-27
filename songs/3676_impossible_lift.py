"""A water screw plays the Shepard illusion. New bronze scoops enter at
the foot, climb through bright turquoise and disappear just shy of the lip.
The lead traps a silver bubble in the current. At the drop the crank slips,
the helix unwinds backwards and a whole river falls out. The second spill
splits at the crown and the third closes from top and bottom at once."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Shepard's Tone", "artist": "Luch", "bpm": 123.0, "seconds": 421}
SWATCHES = {"bronze": "#da5a10", "river": "#00e5c8", "deep": "#006d80", "air": "#bafffa"}
KNOBS = {"crank": Knob(1,.4,2.), "flow": Knob(1,.55,1.45)}
PADS = {"spill": Pad("fire","river"), "reverse": Pad("toggle","bronze")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Helical coordinates. Project onto the long diagonal, measure the
    # angle in the perpendicular plane. Change bearings every eight bars.
    screws = []
    for slope, depth, turns in ((.88,-.48,3.2),(-.69,-.52,4.1),(-.38,.35,3.6),(.60,.48,2.8)):
        axis = np.array([slope,1.,depth], np.float32)
        axis /= np.linalg.norm(axis)
        lateral = np.array([1.,-slope,0.],np.float32)
        lateral /= np.linalg.norm(lateral)
        p = cube.xyz.astype(np.float32)/1.3
        h = (p@axis)/np.abs(axis).sum()
        r = p@lateral
        d = p@np.cross(axis,lateral)
        angle = np.arctan2(d,r)/(2*np.pi)
        thread = .5*turns*h-angle
        envelope = np.clip(1.19-1.31*np.abs(h),0,1)
        weight = np.where(z>.63,1.,np.where(z>-.61,.63,.28)).astype(np.float32)
        screws.append((thread, h, envelope*weight, np.clip(.25-1.3*h,0,1)))
    # Distances measured down the front waterfall, including the overhang
    # across the roof and a spreading sheet along the floor.
    fall = np.where(cube.posts,1-y,np.where(y>0,-1+np.abs(x),3-np.abs(x)))
    fall[cube.corners] = (1-y[cube.corners]) + .4*(np.abs(x[cube.corners])-1)*np.sign(y[cube.corners])
    at = np.flatnonzero((z>.67) | (cube.rails & (y>0) & (z>-.3)))
    low = np.flatnonzero((y<-.74)&(z>-.5))
    high = np.flatnonzero((y>.71)&(z>-.28))
    return dict(hero=Hero("lead",325,790), score=Score(), screws=screws,
                fall=fall[at], at=at, x=x, y=y, low=low, high=high,
                grain=cube.rng.random(cube.n).astype(np.float32), note=9., pitch=.5,
                kick=9., clap=9., crank=0., lowpass=0., start=0, rush=99.,
                spill=0, impulse=0., pocket=0.)


def light(rgb, i, colour, amt):
    j = np.flatnonzero(amt>.008)
    rgb[i[j]] += colour*amt[j,None]


def render(f,rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",325,790), note=9., pitch=.5, kick=9., clap=9.,
                 crank=0., lowpass=0., start=0, rush=99., spill=0, impulse=0.,
                 pocket=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["note"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["lowpass"] += (e.rumble-v["lowpass"])*(1-np.exp(-dt/.13))
    if s.drop or f.pad["spill"].pressed:
        v.update(rush=0., start=e.beats, spill=v["spill"]+1)
        if s.drop and f.track and getattr(f.track,"phrases",None):
            v["spill"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                    for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.16))
    else:
        v["rush"] += dt
    a, n = v["rush"], e.beats-v["start"]
    water = max(0.,min(1.,(11-a)/3))
    go = max(s.drive, water)
    bass = v["lowpass"]
    act = (n//32+v["spill"])%4
    beat = n//8%2
    # The gear advances a tooth for each kick. Slack is taken up over
    # a short fraction of a beat so the scoops stay continuous.
    if e.kick:
        v["impulse"] += .16*go
    turn = v["impulse"]*(1-np.exp(-dt/.145))
    v["impulse"] -= turn
    reverse = (a<8 or (s.storm>.6 and s.drops>0 and n//16%2==1)) ^ f.pad["reverse"].active
    speed = .062 + go*(.12+.076*beat+.10*bass)+.38*e.lift**2+.47*water
    way = (-1 if reverse else 1)*(-1 if f.reverse else 1)
    if not f.freeze:
        v["crank"] += way*(speed*dt+turn)*f.knob["crank"]
    thread, height, body, brass = v["screws"][act]
    pos = thread-np.float32(v["crank"]%1)
    d = pos-np.rint(pos)
    # Narrow, hard shadow between each bucket and the next. Bass fills
    # the buckets; rising energy draws out the wet edge into a fine lip.
    width = (.083+.029*go+.034*bass+.037*water)*f.knob["flow"]
    inside = np.clip((width-np.abs(d))*34+.35,0,1)
    pressure = (.48+.44*go+.12*water)*body
    if n//16%2 and a>9:
        pressure = pressure*np.where((height>.0)==bool(beat),1.,.60)
    current = inside*pressure
    copper = current*brass
    pool = current-copper
    lip = (np.abs(d*way-width+.037)<.024)*pressure
    for j in range(3):
        rgb[:,j] += c["bronze"][j]*copper + c["river"][j]*pool + c["air"][j]*lip*.61
    # Clack of the crank and the jet escaping the intake.
    i = v["low"]
    u = v["x"][i]*(1 if act in (0,3) else -1)
    k = v["kick"]
    shaft = u+.85-1.75*min(1.,k*1.32)
    light(rgb,i,c["bronze"],(np.abs(shaft)<.24+.13*bass)*max(0.,1-k)*(.46+.67*go))
    light(rgb,i,c["deep"],(np.abs(u+.52)<.11+.37*bass)*(.41+.52*go))
    # A snare shears off the top of the column. Droplets hang above
    # the dry lip of the screw as long as the hats ring.
    i = v["high"]
    u = v["x"][i]
    crack = np.abs(u) if beat else .5+.5*u*(-1 if act%2 else 1)
    gap = np.abs(crack-1.4*v["clap"])
    light(rgb,i,c["river"],(gap<.178)*max(0.,1-v["clap"])*(.41+.6*go))
    light(rgb,i,c["air"],(gap<.42)*(v["grain"][i]<.11*e.air)*go)
    # On release a solid front of water sweeps from the crown, down both
    # uprights and in across the bottom rail. Later catches run in reverse.
    i = v["at"]
    if a<9:
        cycle = a%3
        drop = v["fall"]
        if v["spill"]==2:
            drop = drop+.76*(v["x"][i]>0)
        elif v["spill"]>=3:
            drop = np.where(drop<1.,drop,2.-drop)*1.67
        if a>=3 and a<6:
            drop = 2.-drop
        dist = - .37+1.17*cycle+.2*cycle*cycle-drop
        # The hollow behind the breaking wave briefly masks the helix.
        rgb[i[(dist>.82)&(dist<1.56)]] *= .08
        surge = (dist>-.15)*np.clip(1.12-dist*1.28,0,1)
        light(rgb,i,c["river"],surge*.96)
        light(rgb,i,c["air"],(np.abs(dist)<.075)*.62)
    rgb *= s.light*(.25+.75*min(1.,max(0.,s.togo/8)))
    # A pitched pocket of air. It enters at either water level, riding
    # the helical surface until the next clear tone displaces it.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.32):
        v.update(note=0., pitch=h.pitch, pocket=v["crank"])
    age = v["note"]
    y = v["y"][i]
    bank = v["x"][i]*(1 if beat else -1)
    centre = -.62+1.24*v["pitch"]+.35*np.tanh(v["crank"]-v["pocket"])
    bubble = np.abs(y-centre+bank*.23)
    breath = max(.18+.55*h.level,np.exp(-age/.57))
    radius = .08+.15*breath
    if breath>.33:
        rgb[i[(bubble<radius+.10)&(bubble>radius)]] *= .04
    light(rgb,i,c["air"],(bubble<radius)*breath*s.hero_light)
    rgb *= min(1.,.28+3.4*f.energy)
