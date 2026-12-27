"""Don't Stop The Party. Dawn keeps trying to get in under the DJ table.
Four dancers, with bright heads and hands on separate rods, jump on the kick
and shove it down on the shout. Their hands fly up at the clap. The chorus
squeezes the sun out at one side and right up the post. It comes to rest
above them as a spinning tiled mirror ball. Next time it escapes both ways
and the two balls swing apart, trading their reflections.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Don't Stop The Party", "artist": "Pitbull/TJR", "bpm": 127.0, "seconds": 207}
SWATCHES = {"day": "#ff6500", "heel": "#ff125e", "shirt": "#00ebce", "tile": "#fff1cb"}
KNOBS = {"bounce": Knob(1.,.35,1.7), "disco": Knob(1.,.35,2.)}
PADS = {"launch": Pad("fire","day"), "hands": Pad("hold","shirt")}


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)
    p = np.flatnonzero(cube.posts)
    r = np.flatnonzero(cube.rails)
    j = np.flatnonzero(cube.corners)
    u = np.where(np.abs(z[r])>1, x[r], z[r])
    # Distance along the front face on either escape route, from the
    # floor centre to the roof centre. Angle round the hanging mirror.
    path = np.where(cube.posts,2+y,np.where(y>0,4-np.abs(x),np.abs(x)))
    path[cube.corners] = np.where(y[cube.corners]>0,3,1)
    outer = (np.abs(x)>1.14).astype(np.float32)
    return dict(score=Score(), hero=Hero("stab",420,940), p=p,r=r,j=j,
                u=u, x=x,y=y,z=z, outside=outer[p], nearest=z[p]>0,
                sole=(y<-.97)&(z>-.22), toes=np.maximum(np.abs(x),.6-.55*z),
                horizon=(y[r]<0)*np.where(z[r]>1,1.,np.where(z[r]<-1,.36,.07)).astype(np.float32),
                high=y[p]>0, base=(y[p]+1)%1-.31, lower=(np.abs(z[j])>1.1),
                path=path, right=np.sign(x), angle=np.arctan2(y-1.15,x),
                rings=np.hypot(y-1.15,x), diagonal=cube.diagonals[j],
                floor=y[r]<0, front=z[r]>1., roof=(y[r]>0)&(z[r]>1.),
                time=0., pulse=9., clap=9., note=9., low=0., palm=-1,
                start=0, flight=999., turns=0., act=0,  crowd=0.)


def paint(rgb, ink, strength):
    for k in range(3):
        rgb[:,k] += ink[k]*strength


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(time=0.,pulse=9.,clap=9.,note=9.,low=0.,palm=-1,start=0,flight=999.,
                 act=0,turns=0.,crowd=0.,hero=Hero("stab",420,940))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    if s.drop:
        v.update(act=s.drops,start=e.beats)
        if f.track and f.track.phrase:
            v["act"] = sum(q.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                           for i,q in enumerate(f.track.phrases) if q.time<=(f.track.elapsed or 0)+.08) or s.drops
    if s.drop or f.pad["launch"].pressed:
        v.update(flight=0., turns=0.)
    else:
        v["flight"] += b
    v["pulse"] = 0. if e.kick or s.drop else v["pulse"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["note"] += b
    if h.note:
        v.update(note=0.,palm=-v["palm"])
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.11))
    age,k,clap,t = v["flight"],v["pulse"],v["clap"],v["time"]
    twin = v["act"]>=2
    first = np.clip((10-age)/2,0,1)
    dance = max(s.drive,first)
    disco = max(float(age<12),float(s.storm>.6 and s.drops>0 and s.togo>12))
    v["crowd"] += (disco-v["crowd"])*(1-np.exp(-b/.62))
    ball = v["crowd"]
    n = e.beats-v["start"]
    v["turns"] += b*(1.3+.6*v["low"]+.73*e.thump)*f.knob["disco"]*(-1 if n//8%2 else 1)
    spin,low = v["turns"],v["low"]
    shout = max(np.exp(-v["note"]/.42),.46*h.level)
    wave = max(float(f.pad["hands"].held),np.exp(-clap/.48))
    # A jump has a quick spring and a heavy landing. A shout brings
    # the two hands down to stamp out the rising sun.
    leap = min(1.,k/.88)
    lift = 4*leap*(1-leap)*f.knob["bounce"]*dance
    p,r,j = v["p"],v["r"],v["j"]
    x,y,z = v["x"],v["y"],v["z"]
    high = v["high"]
    far = ~v["nearest"]
    partner = (x[p]>0)^high
    active = partner==bool(n//8%2)
    hip = v["base"]-.19*lift*(.68+.32*active)-.075*np.sin(2.2*t+3*partner)
    arms = v["outside"]>.5
    side = v["right"][p]==v["palm"]
    hand = .18+.22*wave+.10*np.sin(t*3+3*partner)-.29*shout*side*(1-ball)
    # Split the truss into two dancers. The back pair answer on the offbeat.
    body = (np.abs(hip-.06)<.18)&~arms
    arm = (np.abs(hip-hand*.58)<.10+np.abs(hand)*.26)&arms
    feet = (np.abs(hip+.215)<.057)&(arms==active)
    head = (np.abs(hip-.32)<.064)&~arms
    hands = (np.abs(hip-hand)<.078)&arms
    bright = (.58+.34*dance+.17*first)*np.where(far,.06+.13*first,1.)
    bright *= (.45+.55*min(1.,age/2.1))
    bright *= np.where(high,.5+.46*dance,1.)
    figures = np.zeros((len(p),3),np.float32)
    pink = partner ^ bool(n//16%2)
    clothes = bright*(body|arm|feet)
    paint(figures,c["heel"],clothes*pink)
    paint(figures,c["shirt"],clothes*~pink)
    paint(figures,c["tile"],bright*(head*.86+hands*(.25+.65*wave)))
    rgb[p] = figures

    # Tangerine sunrise framed by a thin hot pink sky. Bass fattens
    # the disc, and each new shout squashes it against the floor.
    u,front,floor = v["u"],v["front"],v["floor"]
    dawn = .5-.5*np.cos(t*np.pi/(4 if n//32%2 else 8))
    squish = (1-.67*shout)*(.28+.51*dawn+.38*low)
    radius = min(1.2,squish+.28*e.thump)
    rim = np.abs(u-.17*np.sin(.68*t))
    rails = np.zeros((len(r),3),np.float32)
    horizon = v["horizon"]
    paint(rails,c["day"],horizon*(rim<radius)*(1-ball)*(.54+.43*low))
    paint(rails,c["tile"],horizon*(np.abs(rim-radius)<.07)*(1-ball)*.72)
    paint(rails,c["heel"],v["roof"]*(rim<dawn*.91)*(1-ball)*(.24+.48*e.crack))
    # On each kick the soles land together, sending a pair of skid marks
    # outwards. The clap sends the raised hands inwards along the roof.
    shock = (np.abs(np.abs(u)-k*1.52)<.27)*max(0.,1-k)
    paint(rails,c["shirt"],floor*shock*dance*(.11+.89*front))
    slap = (np.abs(np.abs(u)-1+1.56*clap)<.28)*max(0.,1-clap)
    paint(rails,c["tile"],~floor*slap*dance*(.08+.87*front))
    rgb[r] = rails

    # Corner crosses are the dancers seen from above. Each call picks
    # a different pair, alternating hands above and feet below.
    selected = ((x[j]>0)^(y[j]>0))==bool(n%2)
    power = (z[j]>0)*dance*(.39+.46*low+.24*first)*min(1.,age/2.5)
    rgb[j] = ((power*v["diagonal"]*selected)[:,None]*c["heel"]+
              (power*~v["diagonal"]*v["lower"]*~selected*e.thump)[:,None]*c["shirt"])

    if age<3.4:
        path = v["path"]
        pos = min(4.,age*1.65)
        line = ((x>0)==bool(v["act"]%2)) | twin | (pos<.48) | (pos>3.52)
        tail = pos-path
        hot = (z>.98)*line*np.clip((tail+.42)*10,0,1)*np.clip((1.37-tail)*1.3,0,1)
        rgb *= (1-.95*hot[:,None])*(.74+.26*min(age/1.7,1.))
        if age<1.3:
            # The crowd lands as a single bank of heels. The black gap
            # opens from the middle of the sun as it squirts sideways.
            stamp = v["sole"]*(v["toes"]>age*1.15)*max(0.,1.-.62*age)
            paint(rgb,c["day"],stamp*(1-hot))
        paint(rgb,c["day"],hot*1.23)
        paint(rgb,c["tile"],hot*(np.abs(tail)<.17))
    if ball>.01:
        # A tiled sun splits into spotlights. The beams rotate in depth
        # as the ball swings. Only the facets facing the crowd catch fire.
        awake = ball*min(1.,max(0.,age-1.45))
        dots = np.sin((5+n//32%3)*v["angle"]+spin+.92*z+v["rings"]*2.6)
        glitter = (dots>.89-.09*low)*(v["rings"]>.52)*awake
        paint(rgb,c["shirt"],glitter*(.08+.69*(z>.35)))
        paint(rgb,c["heel"],(dots<-.96)*awake*(z>-.47)*(.52+.43*e.thump))
        swing = (.54+.2*np.sin(1.73*t)) if twin else .44*np.sin(.94*t)
        gap = np.abs(u-swing)
        if twin:
            gap = np.minimum(gap,np.abs(u+swing))
        cut = np.sin(19*u+spin*1.48)
        tile = cut>.36
        sun = v["roof"]*(gap<((.19 if twin else .32)+.11*low))*awake
        # Dark slits between the facets keep the two balls distinct.
        facets = cut>-.74
        rails = rgb[r]*(1-.91*sun[:,None])
        paint(rails,c["tile"],sun*facets*tile)
        paint(rails,c["day"],sun*facets*~tile)
        rgb[r] = rails
    rgb *= s.light*(.18+.82*np.clip(s.togo/8,0,1))
    # A new syllable is one complete pair of hands up in the cheap seats.
    rgb[p] += (hands*side*v["nearest"]*shout*s.hero_light)[:,None]*c["tile"]
    rgb *= min(1.,.21+3.2*f.energy)
