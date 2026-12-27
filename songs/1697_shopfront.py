"""Brighter Day. One slanted squeegee pulls a white lip of suds down the front window.
A pitched squeak nicks the rubber, a kick presses it down and bass widens the patch
of sunlight on the pavement. The snare sends beads bouncing off the blade.
When the last smear lifts, lemon reflections jump from window to window.
Next time the street is reflected in the glass too, two suns overtaking one another."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"Brighter Day", "artist":"Cyantific, Logistics", "bpm":174.0, "seconds":311}
SWATCHES = {"haze":"#984bdf", "soap":"#d3edff", "lemon":"#ffef17", "sun":"#ff9015", "glint":"#fffed3", "brass":"#ffb728", "edge":"#75d4ff"}
KNOBS = {"tilt":Knob(1.,0.,1.9), "lather":Knob(1.,.1,1.85)}
PADS = {"wipe":Pad("fire","soap"), "daylight":Pad("hold","lemon")}


def setup(cube):
    g = Place(cube)
    x,y,z = cube.xyz01.T
    face = np.flatnonzero(z>.84)
    side = np.flatnonzero((z<=.84)&(z>.14)&cube.rails)
    u,v = x[face],y[face]
    # Leave a fine pattern of bubbles behind each heavy patch of soap.
    grit = g.grain[face]
    patches = np.sin(17*u+4*v)+.7*np.sin(11*v-6*u)+.45*np.cos(24*v+19*u)
    return dict(score=Score(),hero=Hero("lead",350,1140),face=face, x=u, y=v,
                side=side, left=(x[side]<.5), roof=(y[side]>.5), depth=1-z[side],
                grit=grit, spots=patches, outer=z[face]>.955, post=cube.posts[face],
                rim=~cube.diagonals[face], glass=(g.lane[face]-.5).astype(np.float32),
                clock=0., stroke=0., push=0., kick=9., snap=9., start=0, day=0, skip=0,
                low=0., note=9., pitch=.5, bank=0,  travel=0., ray=.5, shine=0.)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",350,1140),clock=0.,stroke=0.,push=0.,kick=9.,snap=9.,
                  start=0,day=0,skip=0,low=0.,note=9.,pitch=.5,bank=0,travel=0.,ray=.5,shine=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        st.update(start=e.beats,day=s.drops,skip=0,travel=0.,stroke=0.,push=0.)
        if f.track and f.track.phrase:
            st["day"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed))
    n = e.beats-st["start"]
    mirror = (n//8%2==1) ^ f.reverse
    double = (st["day"]%2==0) ^ (n//32%2==1)
    opening = min(1.,max(0.,(12-s.since)/3))
    go = max(s.drive, opening)
    build = min(1.,max(0.,1-s.togo/14))
    day = max(float(f.pad["daylight"].held), opening, s.storm if s.drops and go>.45 else 0.)
    st["shine"] += (day-st["shine"])*(1-np.exp(-b/(.14 if day>.55 else 1.4)))
    sun = max(opening,st["shine"])
    alive = min(1.,.15+f.energy*3)
    power = alive*(1-.72*build)*s.light
    st["clock"] += b
    st["note"] += b
    st["low"] += (min(1.,e.rumble)-st["low"])*(1-np.exp(-b/.17))
    low = st["low"]
    if h.note or s.drop:
        st.update(note=0.,bank=1-st["bank"],pitch=h.pitch)
    if e.kick or s.drop:
        st["kick"] = 0.
        st["push"] += .125
        st["skip"] += 1
    else:
        st["kick"] += b
    st["snap"] = 0. if e.snap else st["snap"]+b
    if f.pad["wipe"].pressed:
        st["stroke"] = np.floor(st["stroke"])
        st["push"] = .79
    press = st["push"]*(1-np.exp(-b/.30))
    st["push"] -= press
    st["stroke"] += b*(.045+.033*go+.065*build)+press
    st["travel"] += b*(.59+.46*low)
    phase = st["stroke"]%1
    hand = 1-2*(int(st["stroke"])%2)
    t = st["clock"]
    x,y = st["x"],st["y"]
    voice = max(h.level,np.exp(-st["note"]/.59))
    # The leading lip of rubber and its black wake. A pitched squeak tips the far end.
    centre = 1.07-1.16*phase**1.22
    slope = hand*(.17+.14*voice+.07*np.sin(t))*f.knob["tilt"]
    blade = centre+slope*(x-.5)
    gap = blade-y
    foam = f.knob["lather"]
    spots = st["spots"]+.34*np.sin(t*.62+st["glass"]*5)
    film = (gap>.063) & (spots>-.47) & (st["rim"] | (st["grit"]>.48))
    smears = (gap<-.17) & (spots>.69) & st["outer"]
    suds = (st["grit"]<(.09+.16*e.air)*foam) & (gap>.06) & (spots>-.97)
    lip = (abs(gap-.036)<.035+.036*foam) & st["post"]
    rubber = (gap<-.047)&(gap>-.114)
    haze = (film*(.32+.27*low)+smears*.35)*(1-.93*sun)
    soap = (suds*.64+lip*(.36+.28*e.thump))*(1-.86*sun)
    edge = (abs(gap+.026)<.027)&st["post"]
    # As the pane clears a trapezoid of light slides out along the sill.
    floor = (y<.14)
    roof = (y>.86)
    spot = .5+hand*(.38-.77*phase)
    reach = .10+.18*low+.13*e.thump
    pool = (abs(x-spot)<reach)&floor
    amber = pool*(.48+.39*go)*(1-.55*sun)
    lemon = (abs(x-spot)<reach*.47)*floor*(.32+.33*low)
    # Droplets split off towards both jambs. Individual strips lag a little.
    slap = st["snap"]
    bounce = min(1.,slap/1.3)
    drop = abs(gap+.86*bounce*(1-bounce)*2+.18*st["glass"])
    beads = (drop<.10)&(st["grit"]<.34*foam)&st["post"]
    soap += beads*(1-bounce)*(.44+.55*go)
    # One set of diagonal reflections becomes two. The first leaps along the
    # upper rail while its twin slides across the lower one in counterpoint.
    k = st["kick"]
    progress = min(1.,k*1.53)
    aim = (.16,.63,.86,.37)[st["skip"]%4]
    st["ray"] += (aim-st["ray"])*(1-np.exp(-b/.16))
    target = 1-st["ray"] if mirror else st["ray"]
    ray = x+.46*(y-.5)*hand
    if n//16%2:
        ray = y+.47*(x-.5)*hand
    stripe = np.abs(ray-target)
    other = np.abs(1-ray-.22*np.sin(2*t)-target)
    radius = .09+.09*low+.065*opening
    gleam = (stripe<radius) | ((other<.13)&double)
    amber += (gleam*(.63+.31*low)+rubber*.29)*sun
    lemon += ((stripe<.52*radius)*.62+.46*gleam*e.thump)*sun
    # A stream of light breaks out of the blade and hits the next window.
    flare = abs(abs(x-.5)-.49*progress)<.11+.065*e.thump
    lemon += (flare & (roof|floor))*(.25+.54*sun)*max(0.,1-k*.75)
    brass = (abs(gap)<.103)&st["post"]
    amber += brass*(.34+.56*go)*sun
    v = st["depth"]
    far = v+.21*st["left"]+.29*st["roof"]
    glints = np.abs(far-(st["travel"]%1.5))
    hops = (glints<.15+.09*low)*sun
    reflected = (v<.14+.44*low)&(~st["roof"])&(st["left"]==(spot<.5))
    rear = (reflected*(.28+.38*go))[:,None]*c["sun"]
    rear += (hops*.74)[:,None]*c["lemon"]
    rear += ((abs(v-.18-.62*slap)<.12)*e.air*go*.57)[:,None]*c["soap"]
    rgb[st["side"]] = rear*power

    # Each note cuts one clear nick in the glass. The nick turns to pure sun
    # when the last of the film goes. Hold the glint for the length of the tone.
    at = .15+.70*st["pitch"]
    if st["bank"]:
        at = 1-at
    cut = ((abs(x-at)<.105)&roof) | ((abs(y-at)<.127)&st["post"]&((x>.5)==bool(st["bank"])))
    hero = cut*voice*s.hero_light*alive*(1-.40*build)
    tone = c["glint"]*sun+c["brass"]*(1-sun)
    glow = np.empty((len(y),3),np.float32)
    for j in range(3):
        base = haze*c["haze"][j]+soap*c["soap"][j]+amber*c["sun"][j]+lemon*c["lemon"][j]
        base += edge*(1-sun)*c["edge"][j]
        glow[:,j] = base*power*(1-.24*voice)+hero*tone[j]
    rgb[st["face"]] = np.minimum(glow,np.array([1.,.89,.92],np.float32))
