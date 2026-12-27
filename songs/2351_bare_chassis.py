"""Things the saloon can do without. Burnt orange door skins, bumper and roof
slide off the scales one clap at a time. The hook blips a pair of lemon rev
counters up the windscreen. In the pit break only the inspection lamps move.
On the first launch the paint blows back, leaving four spinning hubs and a white
roll cage. On the second the car banks through chicanes under passing lamps."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Things I Can Do Without", "artist": "Johnny Crockett", "bpm": 126.5, "seconds": 294}
SWATCHES = {"paint": "#ff4702", "hub": "#ff2100", "lamp": "#fff65c", "steel": "#daf4ff"}
KNOBS = {"gearing": Knob(1, .35, 1.85), "rev limit": Knob(1, .55, 1.22)}
PADS = {"strip": Pad("fire", "paint"), "turbo": Pad("hold", "lamp")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Panels 0,1 doors, 2 bumper, 3 roof, 4,5 wheel arches.
    axle = cube.rails & (abs(x)<abs(z))
    long = np.flatnonzero(cube.rails & ~axle)
    post = np.flatnonzero(cube.posts)
    nose = np.flatnonzero(axle)
    wheel = np.flatnonzero(cube.corners & (y<0))
    cap = np.flatnonzero(cube.corners & (y>0))
    angle = np.arctan2(y[wheel]+.88, z[wheel]-.88*np.sign(z[wheel]))
    return dict(hero=Hero("lead", 285, 665), score=Score(), post=post, long=long, nose=nose,
                wheel=wheel, cap=cap, angle=angle, x=x, y=y, z=z,
                outer=(abs(x)+abs(y)+abs(z)-np.minimum(np.minimum(abs(x),abs(y)),abs(z))>1.94),
                panels=np.zeros(6), beat=0, clap=9., kick=9., time=0., road=0., turn=0.,
                rev=.28, call=9., pitch=.4, side=1, part=0, low=0., bank=0.)


def put(rgb, i, col, a):
    k = np.flatnonzero(a>.015)
    rgb[i[k]] += col*a[k,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(beat=0, clap=9., kick=9., call=9., rev=.28, part=0, low=0., bank=0.)
        v["panels"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["time"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] += b
    v["call"] += b
    if s.drop:
        v.update(beat=0, part=0, road=0., side=1)
    elif e.beat:
        v["beat"] += 1
    n = v["beat"]
    race = s.drops>0 and s.storm>.53
    boost = max(float(f.pad["turbo"].held), min(1., max(0.,(12-s.since)/3)))
    go = max(s.drive, boost)
    pit = s.calm>5 and not race
    second = s.drops>=2
    flip = 1-2*(n//8%2)
    pair = n//16%2
    act = s.scene%3
    if h.note or (h.on and v["call"]>.3 and abs(h.pitch-v["pitch"])>.21):
        v.update(call=0., pitch=h.pitch, side=-v["side"])
    # The needle kicks up on each attack then falls back against a spring.
    want = .19+.61*v["pitch"]+.32*np.exp(-v["call"]/.47) if h.on or v["call"]<.6 else .21+.13*e.rumble
    v["rev"] += (min(.97, want*f.knob["rev limit"])-v["rev"])*(1-np.exp(-b/(.05 if want>v["rev"] else .45)))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.11))
    low = v["low"]
    v["road"] += b*(.12+go*(.46+.74*low+.35*race)+boost*.4)*f.knob["gearing"]
    v["turn"] += b*(2+low*6+5*race)*f.knob["gearing"]
    v["bank"] += ((flip*(1-2*(n//4%2)) if second and race else 0)-v["bank"])*(1-np.exp(-b/.58))
    x,y,z = v["x"],v["y"],v["z"]
    kick, slap = v["kick"], v["clap"]
    if e.snap or f.pad["strip"].pressed:
        v["clap"] = slap = 0.
        part = (0,1,2,4,5,3)[v["part"]%6]
        v["part"] += 1
        v["panels"][part] = 0.
    if f.pad["strip"].pressed or s.drop:
        v["panels"][:] = 0.
    v["panels"] += b
    # Scales under the car. The weight depresses four fat red tyres, the
    # kick fires the spokes. The front pair stay in sight through the turn.
    i = v["wheel"]
    rim = np.cos(2*v["angle"]-v["turn"]*np.sign(x[i]))>.12
    hub = ((z[i]>0) | (boost>.1)) * (f.cube.diagonals[i] | rim)
    put(rgb,i,c["hub"], (~rim)*hub*(.32+.61*low+.25*boost))
    put(rgb,i,c["steel"] if race else c["paint"],rim*hub*(~f.cube.diagonals[i])*(.36+.59*e.thump+.34*race))
    i = v["nose"]
    front = (z[i]>0)
    roof = y[i]>0
    u = x[i]*flip
    gap = abs(u)-(.71-1.32*min(.55,kick))
    bumper = (abs(gap)<.15+.08*low)*(kick<.84)
    put(rgb,i,c["paint"],(~roof)*bumper*front*(.35+.65*go))
    # Roof and bumper chrome travel sideways when the mechanic pulls them.
    age = v["panels"][2+roof.astype(int)]
    shift = 2.1*np.minimum(1.,age)
    metal = np.where(age<1., abs(u-shift)<.68, abs(u)<.28+.18*low)
    if not race:
        put(rgb,i,c["paint"],metal*front*(~v['outer'][i])*(.43+.29*go)*(~roof | (n//8%2==0) | (age<1)))
    else:
        line = np.where(roof,abs(u+.29*v["bank"]),abs(u))
        if second:
            line = abs(line-(.44+.18*np.sin(v['road']*3)))
        bar = (line<.21+.23*boost+.11*e.thump) & (v['outer'][i] | (boost>.5) | (line<.11))
        put(rgb,i,c["steel"],bar*front*(.65+.28*boost))
    # Clap throws a panel across the roof, then back along both side rails.
    slide = abs(u+.62-2.25*slap)
    put(rgb,i,c["lamp"],roof*(slide<.33)*front*(.45+.55*go))
    i = v["long"]
    d = (1-z[i])*.5
    bank = np.sign(x[i])*v["bank"]
    lane = (d*(1.6+.6*(act==2)) - v["road"] + .24*bank+.5*(y[i]>0)*pair)%1
    speed = (.25+.52*go+.23*boost)
    on = (lane < .085+.11*low+.08*boost) & ((y[i]<0) | race | (x[i]*flip>0))
    put(rgb,i,c["steel"] if race else c["paint"], on*speed*(1-.52*d))
    peel = d-1.32*slap
    put(rgb,i,c["paint"], (abs(peel)<.15)*(y[i]>0)*(.5+.46*go))
    age = v["panels"][4+(x[i]>0).astype(int)]
    if not race:
        put(rgb,i,c["hub"],(y[i]<0)*(abs(d-.23-np.minimum(age,1.))<.22)*go)
    i = v["cap"]
    hat = min(1.,3*e.air)*max(0.,1-abs(f.audio.beat-.5)*5)
    put(rgb,i,c["lamp"],(z[i]>0)*f.cube.diagonals[i]*(.26+.72*hat+.34*boost))
    if race:
        put(rgb,i,c["steel"],(~f.cube.diagonals[i])*(x[i]*flip>0)*(z[i]>0)*( .45+.55*boost))
    # Two orange doors. Take one off and its edge shoots up the pillar.
    i = v["post"]
    t = (y[i]+.78)/1.56
    side = np.sign(x[i])
    front = (z[i]>0)
    age = v["panels"][(x[i]>0).astype(int)]
    edge = np.where(age<1, .52+age, .33+.33*low)
    skin = abs(t-edge)<(.12+.08*low)
    if not race:
        put(rgb,i,c["paint"],skin*front*(.48+.39*go)*(1-.62*e.lift))
    else:
        # Bare tubes take passing patches of street light. In a chicane
        # one side dives while the other rides high.
        mid = .49+.23*side*v["bank"]+.17*np.sin(v["road"]*2.6+side*act)
        cage = (abs(t-mid)<.13+.09*boost) | (v['outer'][i] & (boost>.1))
        put(rgb,i,c["steel"],cage*front*(.51+.34*boost+.13*low))
    push = t - (1.68*kick if not pair else 1-1.68*kick)
    put(rgb,i,c["hub"],(abs(push)<.17)*front*(.35+.65*go))
    build = .2+.8*min(1.,max(0.,s.togo/8))
    rgb *= s.light*build*(.39 if pit else 1.)*(1-.2*h.shine)
    # Segmented rev scale, continuous bright needle. The second gauge
    # follows the bass until the next syllable swaps them.
    focus = side==v["side"]
    mark = np.where(focus | (boost>.1),v["rev"],.22+.66*low)
    if pit:
        mark = .48+.32*np.sin(v["time"]*.58+side)+.17*h.level
    cell = (t*8)%1
    scale = (cell<.51)*(t<mark-.08)*(z[i]>0)
    put(rgb,i,c["paint"],scale*(.52+.37*go)*s.hero_light)
    lamp = (abs(t-mark)<.071+.041*focus)*(z[i]>0)
    put(rgb,i,c["lamp"],lamp*(.69+.45*focus+.38*h.level)*s.hero_light)
    rgb *= min(1.,.15+3*f.energy)
