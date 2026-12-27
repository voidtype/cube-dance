"""Don't Go. Silver carriage doors close on a strip of honey light. The
voice jams a tangerine shoe between the doors and a chime runs up both
jambs. At the drop the seal holds. The train accelerates past and the
shoe is chasing it along the platform. On the return an express rushes
the other way through the windows. At the last departure the runner rides.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Don't Go", "artist": "Justin Martin", "bpm": 119.0, "seconds": 301}
SWATCHES = {"steel":"#7893a8", "glass":"#1c70b7", "lamp":"#ffce7a",
            "shoe":"#ff3500", "bell":"#ddfaff"}
KNOBS = {"speed":Knob(1,.26,2.), "door gap":Knob(1,.35,1.45)}
PADS = {"wedge":Pad("fire","shoe"), "depart":Pad("fire","lamp")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    front = z>.76
    rail = np.flatnonzero(cube.rails & front)
    post = np.flatnonzero(cube.posts)
    j = np.flatnonzero(front & cube.corners)
    track = np.flatnonzero(cube.rails & ~front)
    # Platform distance goes round both ends of the carriage.
    route = np.where(z>.76,x,np.where(z<-.76,4-x,np.sign(x)*(2-z)))
    platform = np.flatnonzero((y<-.76) & ~cube.posts)
    return dict(hero=Hero("voice",290,690), score=Score(), rail=rail, x=x[rail],
                high=y[rail]>0, p=post, up=y[post]*.5+.5,
                right=x[post]>0, front=front[post], j=j, latch=cube.diagonals[j],
                onright=x[j]>0, track=track, dist=route[track], roof=y[track]>0,
                platform=platform, along=route[platform], t=0., jam=8., clap=8., kick=8.,
                opening=.7, chime=8., depart=99., station=0, origin=0, side=1, voice=.5,
                wheel=0., stride=0., position=-.6, pace=0., bass=0.)


def draw(rgb, i, swatch, level):
    k = np.flatnonzero(level>.01)
    rgb[i[k]] += swatch*level[k,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",290,690), t=0., jam=8., clap=8., kick=8.,
                 opening=.7, chime=8., depart=99., station=0, origin=0, side=1,
                 wheel=0., stride=0., position=-.6, pace=0., bass=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    b, e = f.dt/s.span, s.ear
    v["t"] += b
    v["jam"] += b
    v["chime"] += b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if s.drop or f.pad["depart"].pressed:
        v.update(depart=0., origin=e.beats, station=v["station"]+1, opening=0.,
                 position=0., kick=0., wheel=0., chime=0., pace=0.)
        if s.drop and f.track and f.track.phrase:
            v["station"] = sum(q.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                               for i,q in enumerate(f.track.phrases) if q.time <= (f.track.elapsed or 0))
    age, station = v["depart"], v["station"]
    v["depart"] += b
    n = e.beats-v["origin"]
    verse = (n//32+station)%3
    back, pair = n//8%2, n//16%2
    blast = max(0.,min(1.,(11-age)/3))
    go = max(blast,s.drive)
    moving = age<12 or (station and s.storm>.63 and s.drive>.3 and s.togo>12)
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-b/.18))
    low = v["bass"]
    v["pace"] += ((.63+.51*low if moving else 0.)-v["pace"])*(1-np.exp(-b/2.4))
    sign = -1 if station==2 else 1
    v["wheel"] += b*v["pace"]*sign*f.knob["speed"]
    v["stride"] += b*(.53+.47*go+.5*e.thump)
    t, train = v["t"], v["wheel"]
    k, clap = v["kick"], v["clap"]
    manual = f.pad["wedge"].pressed
    if manual or h.note or (h.on and v["jam"]>.29 and abs(h.pitch-v["voice"])>.19):
        v.update(jam=0., voice=h.pitch, side=-v["side"], chime=0.)
        if manual:
            v["opening"] = .51
    # The door motor takes four beats, then eight. A syllable at any
    # point slams it back against the spring and changes the foot.
    wedge = max(0.,1.-v["jam"]/1.38)
    cycle = (t/(8 if pair else 4))%1
    seek = .04+.55*(1-cycle)**1.8
    seek = max(seek,.075+wedge*(.29+.18*v["voice"]))
    if s.togo<8:
        seek *= .18+.82*max(0.,s.togo/8)
    if moving:
        seek = .0
    v["opening"] += (seek-v["opening"])*(1-np.exp(-b/(.14 if seek>v["opening"] else .42)))
    gap = min(.75,v["opening"]*f.knob["door gap"])
    i, x, top = v["rail"], v["x"], v["high"]
    dx = np.abs(x)-gap
    if not moving or gap>.045:
        seal = (dx>=0) & (dx<.10+.065*low)
        panel = (dx>.32) & (dx<.44+.18*go)
        draw(rgb,i,c["steel"],(seal | panel)*(.67+.31*go))
        draw(rgb,i,c["lamp"],(dx<-.085)*(.41+.29*h.shine))
        draw(rgb,i,c["bell"],(np.abs(dx)<.045)*(.61+.33*e.thump))
    else:
        # Just the rubber seal down the centre. Light moves past behind
        # it in rectangular windows, a second train in the opposite lane.
        u = x*(1.45 if verse!=2 else 2.3)
        w = (u-train+.5*(~top)*back)%1
        if station==2 or pair:
            w = np.where(top,w,(u+train)%1)
        view = (w<.33+.19*low) & (np.abs(x)>.07)
        draw(rgb,i,c["glass"],view*(.85+.25*blast))
        draw(rgb,i,c["lamp"],view*(w<.115)*(.72+.25*blast))
        draw(rgb,i,c["steel"],(np.abs(x)<.068+.12*blast)*(.72+.3*blast))
    # Two buffers ram the sill on each kick. A clap throws the bolts
    # from the far ends of the lintel. Then just the latch stays lit.
    buffers = np.abs(np.abs(x)-.76*min(1.,k*1.55))
    draw(rgb,i,c["glass"],(~top)*(buffers<.23)*max(0.,1-k)*go)
    bolt = np.abs(np.abs(x)-.78*max(0.,1-1.6*clap))
    draw(rgb,i,c["bell"],top*(bolt<.19)*max(0.,1-clap)*(.46+.54*go))
    j = v["j"]
    lock = v["latch"] if moving else ~v["latch"]
    draw(rgb,j,c["steel"],lock*(v["onright"]==bool(back))*(.5+.47*go))
    draw(rgb,j,c["lamp"],(~lock)*max(blast,e.crack*go))
    # Windows in the posts. The bass pulls down the shades. The
    # chime climbs from the shoe on one side, answers on the other.
    p, up, front = v["p"], v["up"], v["front"]
    edge = np.where(v["right"]==bool(pair),up,1-up)
    shade = .33+.29*low+.075*np.cos(t*1.57)
    window = (edge>.21) & (edge<shade) & ((edge<.42) | (edge>.46))
    draw(rgb,p,c["glass"],window*front*(.65+.35*go))
    trim = (edge>shade) & (edge<shade+.088)
    draw(rgb,p,c["steel"],trim*(.46+.51*go))
    distance = up-v["chime"]*1.14+.16*(v["right"]==(v["side"]>0))
    draw(rgb,p,c["bell"],(np.abs(distance)<.104)*front*max(0.,1-v["chime"]*.68))
    if moving:
        lamps = (edge*2.5+train*.5)%1<.37
        draw(rgb,p,c["lamp"],lamps*(~window)*(.48+.5*blast)*np.where(front,1.,.44))
    # Track joints heard through the floor. Offbeat hats glint overhead.
    j, d, roof = v["track"], v["dist"], v["roof"]
    joint = (d*1.7-train-.2*e.thump)%1
    draw(rgb,j,c["steel"],(~roof)*(joint<.23)*go*(.35+.65*e.thump))
    hat = max(0.,1-4.6*abs(f.audio.beat-.5))*min(1.,2.7*e.air)
    draw(rgb,j,c["lamp"],roof*(joint<.16)*go*hat)
    rgb *= s.light*(.16+.84*min(1.,max(0.,s.togo/8)))*(1-.18*wedge)
    # Orange shoe, with a separated heel. Once the door shuts the
    # runner bounds alongside, changing stride on the sung notes.
    if moving and not manual:
        stride = v["stride"]*np.pi
        target = .57*np.sin(train*1.3)+.14*np.sin(stride)+.12*v["side"]*wedge
        if station>=3:
            target = .67*np.sin(train*2.1)
        v["position"] += (target-v["position"])*(1-np.exp(-b/.13))
        toe = v["position"]
    else:
        toe = (gap-.11)*v["side"]
    j = v["platform"]
    foot = (v["along"]-toe)*(sign if moving else v["side"])
    sole = ((foot>-.14-.12*wedge) & (foot<.17)) | ((foot<-.32) & (foot>-.43))
    bright = max(.98 if moving else .84,wedge,h.level)
    # A gap around the shoe keeps the amber interior out of its silhouette.
    rgb[j[(foot>-.49) & (foot<.25)]] = 0.
    draw(rgb,j,c["shoe"],sole*bright*1.13*s.hero_light)
    draw(rgb,j,c["lamp"],(np.abs(foot-.14)<.042)*bright*s.hero_light)
    if moving and station>=3:
        rgb[i[top & (np.abs(x-toe)<.28)]] = 0.
        draw(rgb,i,c["shoe"],top*(np.abs(x-toe)<.19)*bright*s.hero_light)
    rgb *= min(1.,.29+4*f.energy)
