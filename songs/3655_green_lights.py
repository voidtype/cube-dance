"""Belo Horizonte through the windscreen. The passenger tucked into a
front shoulder leans into each turn, letting the singer's voice through
one feather at a time. On the drop every signal turns green and the wings
unfurl over the streets. They change shoulders, then wrap down both posts."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Angel On My Shoulder - EDX's Belo Horizonte at Night Remix",
        "artist": "Kaskade/Tamra", "bpm": 128.0, "seconds": 287}
SWATCHES = {"lamp": "#ff920c", "sodium": "#ff5304", "go": "#00f278",
            "pearl": "#fff6e4", "shade": "#4298ae"}
KNOBS = {"feathers": Knob(1., .5, 1.55), "traffic": Knob(1., .3, 2.)}
PADS = {"fly": Pad("fire", "pearl"), "green": Pad("hold", "go")}


def setup(cube):
    x,y,z = (cube.xyz/1.22).astype('f').T
    street = np.flatnonzero(cube.posts | (y<0))
    roof = np.flatnonzero((y>0) & ~cube.posts)
    post = np.flatnonzero(cube.posts)
    # Roads run out to either side of the dashboard and climb the hills.
    i = street
    road = np.where(cube.posts[i],1. + (1+y[i])*.86,
                    np.where(abs(x[i])<abs(z[i]), abs(x[i]), 2-z[i]))
    lane = (abs(x[i])+abs(z[i])+abs(y[i]) - abs(np.where(cube.posts[i],y[i],
            np.where(abs(x[i])<abs(z[i]), x[i], z[i]))))>1.98
    # Two distances round the parapet, one for each shoulder.
    wings = []
    for side in (-1,1):
        a,b = 1-side*x[roof], 1-z[roof]
        wings.append((np.maximum(a,b)+.88*np.minimum(a,b), a>b))
    return dict(score=Score(), hero=Hero("voice",300,825), street=i, roof=roof,
                post=post, x=x, y=y, z=z, lace=cube.diagonals[roof], wings=wings,
                road=road, lane=lane, roadside=np.sign(x[i]), grade=np.where(z[i]>.72,1.,.38).astype('f'),
                t=0., glide=0., kick=9., clap=9., pitch=.5, note=9., flap=9.,
                left=True, green=0., reach=.3, bend=0., bass=0., n=0, start=0, act=0)


def ink(rgb,i,col,a):
    j = np.flatnonzero(a>.012)
    if j.size:
        rgb[i[j]] += col*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",300,825), kick=9., clap=9., pitch=.5, note=9., flap=9.,
                 green=0., reach=.3, bend=0., bass=0., n=0, start=0, act=0, t=0., glide=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v["act"] = s.drops
        if f.track and f.track.phrase:
            ph = f.track.phrases
            v["act"] = max(s.drops,sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                                       for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.3*s.span))
        v.update(start=e.beats, glide=0., green=1., reach=.48)
    v["t"] += dt
    v["flap"] = 0. if s.drop or f.pad["fly"].pressed else v["flap"]+dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["note"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.15 and v["note"]>.32):
        v.update(note=0.,pitch=h.pitch,n=v["n"]+1)
    t,k,a,r = v["t"],v["kick"],v["clap"],v["flap"]
    n,act = e.beats-v["start"],v["act"]
    turn = (-1,1,1,-1)[(n//8+act)%4]
    fork = n//16%2
    side = (act==2) ^ bool(s.scene%2)
    bank = np.sin(.42*t+.6*turn)
    fly = min(1.,max(0.,10-r))
    drive = max(s.drive,fly)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.13))
    bass = v["bass"]
    v["bend"] += (turn*(.15+.64*bass)-v["bend"])*(1-np.exp(-dt/.36))
    change = max(fly, float(f.pad["green"].held), s.storm*(.42+.32*fork) if act else 0)
    v["green"] += (change-v["green"])*(1-np.exp(-dt/.68))
    green = v["green"]
    v["glide"] += dt*(.046+drive*(.24+.24*bass))*f.knob["traffic"]
    # The rows separate in perspective. A kick sends two headlights apart
    # at the fork. On the backbeat a cross street cuts through the hill.
    i = v["street"]
    d, hand, grade = v["road"],v["roadside"],v["grade"]
    far = v["z"][i]<-.76
    # Keep one side street on the inside of the bend. Leave the far
    # side in shadow except for the high lamps at the crest.
    grade = grade*((v["z"][i]>.65) | ((hand==turn) & (v["z"][i]>-.54))
                   | (far & (d>1.53) & (fly>.5)))
    u = d+.25*hand*v["bend"]+.086*v["lane"]
    if s.scene%3==1:
        u = u+.11*np.sin(4*d+2*t)
    spacing = (2.42 if fork else 3.12)+.33*far
    row = (u+v["glide"]*(1+.18*hand*turn))*spacing
    lamps = abs(row-np.rint(row))<.084+.049*bass+.023*fly
    height = 1.19+.34*drive+.79*bass+.39*hand*v["bend"]+.22*bank
    visible = ((d<height) | ~f.cube.posts[i]) & (~far | (drive>.48))
    lit = lamps*visible*grade*(.36+.39*drive+.24*(hand==turn))
    colour = c["lamp"]*(1-green)+c["go"]*green
    ink(rgb,i,colour,lit)
    if k<1.05:
        front = abs(d-(.09+2.27*k))
        streak = (front<.19+.13*bass)*(.27+.73*drive)*grade*max(0.,min(1.,(1.05-k)*4))
        ink(rgb,i,c["sodium"]*(1-green)+c["go"]*green,streak)
        ink(rgb,i,c["pearl"],(front<.065)*streak*.65)
    if a<1:
        slash = abs(d-(2.46-1.95*a+.22*hand*turn))
        ink(rgb,i,colour,(slash<.207)*(.29+.71*drive)*(1-a)*grade)
    # Breaking through the last rise, the green runs all the way downhill.
    if fly:
        ink(rgb,i,c["go"],(abs(d-(2.7-r%2*1.5))<.32)*grade*fly*.74)
    rgb *= (.3+.7*min(1.,max(0.,s.togo/8)))*s.light
    # At rest only the first few feathers stir. Open them in a fan, then
    # fold one side to bank over a street. Later the far wing answers first.
    i = v["roof"]
    dist,across = v["wings"][int(side)]
    song = max(h.level,np.exp(-v["note"]/.44))
    call = v["n"]%2
    stretch = .4+.33*drive+.3*h.shine+.32*song
    if act and s.storm>.52:
        stretch = 2.21+.68*bank+.58*song
    stretch = min(3.95,stretch*f.knob["feathers"])
    if r<8:
        stretch = min(4.,.63+1.38*r) if act!=2 else min(4.,1.05+2*r)
    v["reach"] += (stretch-v["reach"])*(1-np.exp(-dt/.16))
    lag = .5*(across==bool(call))*(1-fly)+.28*(~across)*np.cos(t*.78)
    openwing = dist+lag < v["reach"]
    quill = dist*(2.62 if act!=2 else 3.1)+.16*np.sin(t*2-dist*3)+.12*v["lace"]
    barb = quill-np.floor(quill)
    edge = np.where(across,1.,.67).astype('f')
    shade = openwing*edge*(.31+.32*drive+.28*fly)
    ink(rgb,i,c["shade"],(barb<.51)*shade)
    ink(rgb,i,c["pearl"],(barb<.25+.10*song)*shade*(.54+.42*song))
    # Each syllable picks out a different feather. The pearl sits in
    # a little dark hollow at the root with a bright tilted cross.
    tip = .24+v["pitch"]*min(2.,v["reach"])
    gleam = abs(dist-tip-.12*bank)
    ink(rgb,i,c["pearl"],(gleam<.11)*(.42+.55*song)*edge)
    root = (dist<.31+.12*song)*(.4+.6*v["lace"])
    ink(rgb,i,c["pearl"],root*(.67+.3*song))
    if fly or (act>=3 and drive>.6):
        i = v["post"]
        fall = (1-v["y"][i])+.28*np.sign(v["x"][i])*bank
        wing = abs(fall-(.16+1.82*(r%2)/2))
        ink(rgb,i,c["pearl"],(wing<.23)*(v["z"][i]>0)*(.34+.33*song))
    if r<1.4:
        # A green wave runs out from directly in front of the passenger.
        step = abs(dist-2.62*r)
        ink(rgb,v["roof"],c["go"],(step<.42)*np.clip(1.4-r,0,1))
    rgb *= min(1.,.15+3*f.energy)*s.hero_light
    np.minimum(rgb,.82,out=rgb)
