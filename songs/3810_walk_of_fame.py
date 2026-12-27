"""Her own Walk of Fame. A pair of gold footprints strut across blue
terrazzo. Each syllable seats a brass star in another slab. At the drop a
red carpet runs up both walls, lifting the stars into the air. It unrolls
from the roof next time, then the whole boulevard turns a cartwheel."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"When I Grow Up","artist":"The Pussycat Dolls","bpm":118.5,"seconds":245}
SWATCHES = {"stone":"#065ec8","carpet":"#ec001b","brass":"#ffad0d","diamond":"#fff5bd"}
KNOBS = {"stride":Knob(1.,.45,1.5),"points":Knob(1.,.45,1.6)}
PADS = {"stamp":Pad("fire","brass"),"roll":Pad("fire","carpet")}


def setup(cube):
    x,y,z = cube.xyz.T/1.3
    # Four sides of the pavement, measured from the centre of the floor.
    # A slab is half a beam. Its points sit on separate truss chords.
    edge = abs(x)>abs(y)
    u = np.where(edge,np.where(x>0,2+y,6-y),np.where(y>0,4-x,x))%8
    i = np.flatnonzero(z>.75)
    lane = (z[i]>.91)
    # Starbursts centred on a slab. Black seams between the slabs remain
    # visible even after they have been covered with carpet.
    tile = np.floor(u[i]+.5).astype(int)%8
    d = abs((u[i]+.5)%1-.5)
    j = np.flatnonzero((abs(z)<.77)&cube.rails)
    k = np.flatnonzero((z<-.77)&cube.edges)
    return dict(hero=Hero("voice",350,1190),score=Score(),
                walk=(i,u[i],tile,d,lane,cube.diagonals[i],cube.corners[i]),
                sides=(j,z[j],y[j]>0,x[j]>0),back=(k,u[k]),
                hot=np.zeros(8,np.float32),pressed=np.zeros(8,np.float32),
                count=0,start=0,step=0,foot=0,pulse=9.,clap=9.,roll=99.,take=0,
                time=0.,sway=0.,height=.5,tick=0.,spin=0.,turn=0.)


def paint(rgb,i,col,a):
    mask = np.flatnonzero(a>.009)
    if mask.size:
        rgb[i[mask]] += col*a[mask,None].astype(np.float32)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(count=0,start=0,step=0,foot=0,pulse=9.,clap=9.,roll=99.,take=0,
                 time=0.,sway=0.,height=.5,tick=0.,spin=0.,turn=0.,hero=Hero("voice",350,1190))
        v["hot"][:] = v["pressed"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["roll"] += b
    v["time"] += b
    v["tick"] += b
    if s.drop:
        v.update(start=e.beats,take=s.drops,step=0,turn=0.,spin=0.)
        if f.track and f.track.phrase:
            v["take"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                 for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1))
    if s.drop or f.pad["roll"].pressed:
        v["roll"] = 0.
        v["pressed"][:] = 1.
        v["hot"][[1,7] if v["take"]!=2 else [3,5]] = 1.
    n = e.beats-v["start"]
    mirror = n//8%2
    act = (s.scene+v["take"])%3
    t = v["time"]
    roll = v["roll"]
    opening = min(1.,max(0.,(13-roll)/4))
    show = max(opening,min(1.,max(0.,(29-roll)/6)) * s.storm)
    drive = max(s.drive,opening)
    live = min(1.,.25+3*f.energy)
    # Step-ball-change. The kick puts the heel down, the snare swings
    # the other shoe through. Bass sets how much carpet bunches up.
    v["pulse"] = 0. if e.kick or s.drop else v["pulse"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.kick or s.drop:
        v["foot"] ^= 1
    if e.beat and v["take"]>=3 and show>.1:
        v["turn"] += .5 if not mirror else -.5
    v["spin"] += (v["turn"]-v["spin"])*(1-np.exp(-b/.31))
    heel = max(0.,1-v["pulse"]/.85)
    clap = max(0.,1-v["clap"]/.75)
    v["sway"] += (e.rumble-v["sway"])*(1-np.exp(-b/.16))
    bass = v["sway"]
    # The autograph lands exactly on a new syllable, with an extra punch
    # on changes of register even when the sung vowel doesn't break.
    v["hot"] *= np.exp(-b/.48)
    v["pressed"] *= np.exp(-b/(2.8 if drive>.45 else 1.8))
    if h.note or (h.on and v["tick"]>.26 and abs(h.pitch-v["height"])>.21) or f.pad["stamp"].pressed:
        v.update(height=h.pitch,tick=0.,count=v["count"]+1)
        order = ((0,1,7,2,6,3,5,4),(3,1,5,7,4,2,0,6),(1,2,3,4,5,6,7,0))[act]
        at = order[(v["count"]*(-1 if mirror else 1))%8]
        v["step"] = at
        v["hot"][at] = v["pressed"][at] = 1.
        if show>.48:
            v["pressed"][(at+4)%8] = 1.
            v["hot"][(at+4)%8] = .7
    if h.on:
        v["hot"][v["step"]] = max(v["hot"][v["step"]],.68*h.level)
    i,u,tile,d,lane,lace,corner = v["walk"]
    # Hinged stone slabs tilt from heel to toe, leaving a black grout line.
    origin = 4 if v["take"]==2 else v["spin"]*show
    q = abs((u-origin+4)%8-4)
    pair = (tile%2==mirror)
    seam = d<.425
    reveal = min(1.,.2+n/26.) if not v["take"] else 1.
    # Keep a dark pocket around the newest star. The two rows of
    # paving alternate under the dancers, changing feet every eight.
    stone = seam & (q<1.34+2.66*reveal) & ~lace & (pair==lane)
    stone &= (d>.14) & (v["hot"][tile]<.44)
    scale = (.46+.54*drive)*(.56+.37*bass)
    tip = np.where(pair,heel,clap)
    paint(rgb,i,c["stone"],stone*scale*(.55+.61*tip+.22*lane)*(1-.86*show))
    # Carpet first gathers underfoot. Its brass roller breaks in two
    # and shoots up the posts. Then it peels back, exposing the stars.
    reach = .35+.5*bass+.34*heel
    front = min(4.,1.04+1.5*roll)
    if roll>2:
        front = 4.-.79*(1-np.cos((roll-2)*np.pi/2))
    reach += (front-reach)*show
    fold = reach-q
    cloth = (fold>0)&(fold<.51+1.21*show+.27*bass)&~lace&(~corner | lane)
    edge = (abs(fold)<.075+.08*heel)&(~corner | lane)
    paint(rgb,i,c["carpet"],cloth*(.54+.44*drive)*(.62+.38*lane))
    paint(rgb,i,c["brass"],edge*(.54+.44*show))
    foot = (1 if v["foot"] else -1)*(.28+.39*heel)*f.knob["stride"]
    stride = (u-origin-foot+4)%8-4
    print_ = (abs(stride)<.135)|(abs(stride-.23)<.045)
    paint(rgb,i,c["diamond"],print_*heel*(.48+.52*drive))
    # Snare sends the stanchions apart along the ceiling. Hats run
    # through the tassels down the two sides of the carpet.
    split = abs(q-4+.96*(1-clap))
    paint(rgb,i,c["carpet"],(split<.24)*~corner*clap*drive)
    j,z,high,right = v["sides"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else v["pulse"]%1
    hat = max(0.,1-abs(phase-.5)*5)*min(1.,3*e.air)
    sweep = np.where(high,clap,heel)
    paint(rgb,j,c["stone"],(abs(z-.65+1.17*sweep)<.18+.13*bass)*drive)
    paint(rgb,j,c["brass"],(np.cos(z*21+mirror*np.pi)>.43)*hat*(right==bool(v["foot"])))
    paint(rgb,j,c["carpet"],(z>.72-.93*show)*(high==bool(v["foot"]))*show*.76)
    k,r = v["back"]
    paint(rgb,k,c["stone"],(abs(abs((r-origin+4)%8-4)-reach)<.48)*show*.46)
    dim = .21+.79*min(1.,max(0.,s.togo/8))
    rgb *= s.light*live*dim
    # Inlaid stars. Each has a long centre ray and four short points
    # divided across truss rows. On the chorus they lift off the paving.
    lift = show*min(1.,roll/2)
    star = (u+lift*(.56*np.sin(t*1.5)+.53*np.sin(t*.76+tile*np.pi))+.5)%8
    who = star.astype(int)
    r = abs(star-who-.5)
    hot = v["hot"][who]
    set_in = v["pressed"][who]
    size = f.knob["points"]*(.19+.18*hot+.09*opening)
    rays = (r<size)*((r<.078)|lane|lace|(abs(r-.19)<.049))
    rays &= (~corner | (lace & lane) | (hot>.53) | ((opening>.65) & lane))
    shine = rays*(.43*set_in+.89*hot+.43*opening)*(.48+.52*dim)
    paint(rgb,i,c["brass"],shine*live*s.hero_light)
    paint(rgb,i,c["diamond"],(r<.105)*(~corner | lane)*hot*live*s.hero_light)
