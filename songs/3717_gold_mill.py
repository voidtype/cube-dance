"""Around and around. A black millstone edged in copper drags a wedge of wet ore
round the floor. Seen head on, the wheel turns upright too. Haze takes up the slack
one bright link at a time and the hooves dig into the front sill. In the breaks
the chain sags and the wedge dwindles. For a single revolution the stone lifts,
revealing gold between the flagstones. Next time two stones turn against each other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Around - Extended Version", "artist": "Noir, Haze", "bpm": 125.0, "seconds": 464}
SWATCHES = {"ore": "#bd3909", "brass": "#ff9009", "gold": "#ffdb35",
            "chain": "#74c9cd", "glint": "#fffae1"}
KNOBS = {"stride": Knob(1, .45, 1.65), "grind": Knob(1, .55, 1.55)}
PADS = {"lift": Pad("fire", "gold"), "tug": Pad("fire", "chain")}


def rim(x, y):
    r = np.maximum(np.abs(x), np.abs(y))
    a, b = x/r, y/r
    return np.where(abs(x)>abs(y), np.where(x>0, 3+b, 7-b),
                    np.where(y>0, 5-a, 1+a)).astype(np.float32)


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    face = np.flatnonzero(z>.76)
    bed = np.flatnonzero((y<-.77) & (z<=.76))
    gravel = (.55+.45*g.grain).astype(np.float32)
    # Uneven courses, the mortar jogs sideways from strip to strip.
    u = 2.2*x+1.6*z+2*y+.13*np.sin(9*x-6*y+5*z)+.19*g.lane
    v = 1.8*x-2.3*z-1.5*y+.13*np.cos(7*y+4*z)
    seam = (abs(u-np.rint(u))<.115) | (abs(v-np.rint(v))<.088) | cube.diagonals
    return dict(score=Score(), hero=Hero("voice",275,620), g=g,
                wheel=[(face,rim(x[face],y[face])), (bed,rim(x[bed],-z[bed]))],
                seam=seam, grit=gravel, turn=.42, pull=0., link=0, voice=9.,
                flight=99., heel=9., clap=9., foot=1, side=1, low=0., origin=0,
                reflection=np.flatnonzero(z<-.78), rear=rim(x[z<-.78],y[z<-.78]), ordinal=0,
                hoof=np.flatnonzero((y<-.76)&(z>.74)),
                scatter=np.flatnonzero((x*x>.58)&(z>-.76)),
                axle=np.flatnonzero((abs(x)>.75)&(abs(y)>.75)&(z<.76)))


def ink(rgb, i, colour, amount):
    j = np.flatnonzero(amount>.006)
    rgb[i[j]] += colour*amount[j,None]


def render(f, rgb):
    a, c = f.state, f.colour
    if f.discontinuity:
        a.update(hero=Hero("voice",275,620), turn=.42, pull=0., link=0, voice=9.,
                 flight=99., heel=9., clap=9., low=0., origin=0, ordinal=0)
    h, g = a["hero"], a["g"]
    s = a["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        a["ordinal"] = s.drops
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            a["ordinal"] = max(s.drops, sum(p.kind=="chorus" and
                (not j or phrases[j-1].kind!="chorus") for j,p in enumerate(phrases)
                if p.time <= (f.track.elapsed or 0)+.2*s.span))
    if s.drop or f.pad["lift"].pressed:
        a.update(flight=0., turn=1., pull=0., origin=e.beats)
    else:
        a["flight"] += b
    age = a["flight"]
    up = max(0., min(1., (9-age)*1.5))
    go = max(up, s.drive)
    n = e.beats-a["origin"]
    second = a["ordinal"]>0 and a["ordinal"]%2==0
    act = (s.scene + int(second)) % 3
    a["low"] += (e.rumble-a["low"])*(1-np.exp(-b/.19))
    bass = a["low"]
    for hit,key in ((e.kick,"heel"),(e.snap,"clap"),(h.note or f.pad["tug"].pressed,"voice")):
        a[key] = 0. if hit else a[key]+b
    if e.kick:
        a["foot"] *= -1
        a["pull"] += .17*go
    if e.snap:
        a["side"] *= -1
    if a["voice"] == 0:
        a["link"] = (a["link"] + (1 if n//8%2 else -1))%5
        a["pull"] += .19+.18*h.pitch
    tug = max(np.exp(-a["voice"]/.52), .68*h.level)
    step = a["pull"]*(1-np.exp(-b/.19))
    a["pull"] -= step
    speed = .14+(.39,.54,.29)[act]*go
    if age<8:
        a["turn"] = 1+age
    elif not f.freeze:
        a["turn"] += f.knob["stride"]*(b*speed+step)*(-1 if f.reverse else 1)
    turn = a["turn"]
    # The long end of the beam trails the wheel. Bass drives it home,
    # shifting from the floor to the lintel as the stone comes off the bed.
    i = a["axle"]
    pivot = np.cos(np.pi*turn/4)
    arm = abs(g.z[i]-.64*pivot*np.sign(g.x[i]))
    high = (up>.5) or (act==1 and n//16%2)
    wood = (arm<.19+.46*bass)*(g.y[i]*(1 if high else -1)>0)
    ink(rgb,i,c["brass"],wood*(.23+.52*bass)*go)

    # A heavy double hoof print. A clap throws wet grit up one cheek
    # and outward down the two rails, and the next one answers it.
    i = a["hoof"]
    heel = a["heel"]
    d = abs(g.x[i] - a["foot"]*(.25+.42*min(1.,heel*1.8)))
    print_ = ((d<.33)&(d>.075)) | ((d<.41)&(heel<.12))
    ink(rgb,i,c["brass"],print_*max(0.,1.1-heel)*(.45+.55*go))
    i = a["scatter"]
    k = a["clap"]
    if k<1.3:
        fall = 1.65-1.65*(1-k*1.45)**2
        d = g.y[i]+1+.7*(1-g.z[i])+.32*(a["grit"][i]-.7)
        spray = (abs(d-fall)<.32)*np.where(g.x[i]*a["side"]>0,1.,.38)
        ink(rgb,i,c["chain"],spray*a["grit"][i]*go*min(1.,1.3-k))
    # A dark wet reflection of the crushed ore under the far end of the beam.
    # The timber casts a longer shadow when the low end takes over.
    i = a["reflection"]
    lag = a["rear"]+turn-2
    lag -= 8*np.rint(lag/8)
    wet = (lag>.54)&(lag<1.9+1.05*bass)&(~a["seam"][i])
    ink(rgb,i,c["ore"],wet*(.24+.26*go)*(.75+.25*a["grit"][i])*(1-up))
    if up:
        # The seams stay put while the gleam travels through them.
        i = np.flatnonzero(a["seam"] & ((g.y<-.72)|(g.z>.74)|g.post|
                                        ((g.y>.75)&(second or age>3))))
        gleam = .66+.31*np.cos(4*g.x[i]+3*g.z[i]+g.y[i]*5-age*3)
        ink(rgb,i,c["gold"],gleam*up)

    # Two views of the same stone. Its dark core cuts even the seams.
    pale = min(1.,(s.opened%64)/60)
    ore = c["ore"]*(1-.55*pale)+c["brass"]*.55*pale
    for j,(i,u) in enumerate(a["wheel"]):
        if j and go<.28:
            continue
        p = turn if not (j and second) else 2-turn
        gap = u-p
        d = gap-8*np.rint(gap/8)
        if second and not j and (up or n//16%2):
            other = u+turn-2
            other -= 8*np.rint(other/8)
            d = np.where(abs(other)<abs(d),other,d)
        r = abs(d)+.12*(.8-a["grit"][i])
        size = .41+.13*bass+.10*go+.16*up
        reach = (1.45+1.5*go+.45*bass)*f.knob["grind"]
        dust = np.clip(1+d/reach,0,1)**.55*(d<0)*a["grit"][i]
        dust *= np.where(a["seam"][i],.28,1.)
        ink(rgb,i,ore,dust*(.69+.31*go)*(1-.72*up))
        black = i[r<size-.17]
        rgb[black] *= .03
        ink(rgb,i,c["brass"],(abs(r-size)<.17)*(.73+.24*e.thump))
        ink(rgb,i,c["gold"],(abs(r-size-.09)<.052)*(.55+.44*tug))
        slack = .40-.14*tug+.035*(1-go)
        link = (d-size-.19)/slack
        chain = (link>=0)&(link<5)&(abs(link-np.floor(link)-.5)<.35)
        voice = chain & (np.floor(link)==a["link"])
        ink(rgb,i,c["chain"],chain*(.35+.43*tug)*(1 if not j else .62))
        ink(rgb,i,c["glint"],voice*(.28+1.1*tug)*s.hero_light)
    rgb *= (.21+.79*min(1.,f.energy*3.5))*s.light*(.31+.69*min(1.,max(0.,s.togo/8)))
