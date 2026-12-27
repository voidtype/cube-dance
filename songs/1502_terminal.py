"""A transit map that runs out of city. Three coloured routes grow in straight
sections, the lead names stations in white and the drums operate the points.
The signs go out one by one on the approach to the buffers. The drop punches
white track out of the terminus. At the next terminus the points reverse
and the new lines fork halfway along their run."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Terminal", "artist": "Karma", "bpm": 174.0, "seconds": 254}
SWATCHES = {"district": "#00bd70", "circle": "#f6bf05", "metro": "#bd123f",
            "tile": "#fffcef", "signal": "#ff4126"}


def map_lines(cube, flip, branch):
    # XOR reflects the whole map. Own each junction just once, including
    # the crossed LED strips that make up the interchange signs.
    paths = ((1,5,7,6), (1,3,7), (1,0,2,3))
    if branch:
        paths = ((1,5,4,6), (1,3,7,5), (1,0,2,6))
    seen = np.zeros(cube.n,bool)
    seen[cube.corner[1^flip]] = True
    result = []
    for path in paths:
        pixels,km = [],[]
        for j,(a,b) in enumerate(zip(path,path[1:])):
            i,u = cube.route(a^flip,b^flip)
            keep = ~seen[i]
            pixels.append(i[keep])
            km.append(j+u[keep])
            seen[i] = True
        i = np.concatenate(pixels)
        d = np.concatenate(km).astype(np.float32)
        depth = np.clip(.68+.46*cube.xyz[i,2],.22,1.).astype(np.float32)
        result.append((i,d,depth,cube.diagonals[i],len(path)-1))
    return result


def setup(cube):
    return dict(hero=Hero("lead",275,790),score=Score(),
                maps={(k,b):map_lines(cube,k,b) for k in (0,4) for b in (False,True)},
                start=0, trip=0, kick=8., clap=8., bass=0., clock=0., turn=0,
                stops=[], block=0, note=9., pitch=.4, rail=0., target=0.)


def ink(rgb,i,col,level):
    j = np.flatnonzero(level>.01)
    rgb[i[j]] += col*level[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",275,790),start=0,trip=0,kick=8.,clap=8.,
                 bass=0.,clock=0.,turn=0,stops=[],block=0,note=9.,pitch=.4,rail=0.,target=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,trip=s.drops,stops=[],rail=0.,target=0.)
        if f.track and f.track.phrase:
            v["trip"] = max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                         for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.12))
    n = e.beats-v["start"]
    switch, reverse, act = n//8%2,n//16%2,s.scene%4
    age = s.since
    fresh = min(1.,max(0.,(11-age)/3))
    go = max(s.drive,fresh)
    second = v["trip"]>=2
    flip = 4 if second ^ (act==3 and not fresh) else 0
    fork = second ^ bool(reverse)
    lines = v["maps"][flip,fork]
    v["clock"] += db
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+db
    v["clap"] = 0. if e.snap else v["clap"]+db
    k,slap = v["kick"],v["clap"]
    if e.kick:
        v["block"] = (v["block"]+1)%4
    if e.snap:
        v["turn"] ^= 1
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-db/.12))
    low = v["bass"]
    # The station board clicks to each distinct note, even on tied pitches.
    v["note"] += db
    for stop in v["stops"]:
        stop[0] += db
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["note"]>.32):
        line = 1-v["stops"][-1][1] if v["stops"] else switch
        v["note"],v["pitch"] = 0.,h.pitch
        v["stops"] = v["stops"][-2:] + [[0.,line,(1+round(6*h.pitch))*.25]]
        v["target"] += .25
    v["rail"] += (v["target"]-v["rail"])*(1-np.exp(-db/.12))
    # All the traffic drains back into one front corner before the breach.
    out = min(1.,max(0.,s.togo/13))
    span = .62+1.15*out
    if s.togo<8:
        span *= max(.07,s.togo/8.)
    phase = f.audio.beat if f.audio.beat_confidence>.4 else k%1
    hat = min(1.,3*e.air)*max(0.,1-abs(phase-.5)*5)
    colours = [c["circle"],c["district"],c["metro"]]
    if second:
        colours[0],colours[1] = colours[1],colours[0]
    for j,(i,d,depth,diag,length) in enumerate(lines):
        # A solid line between stations, a broken one beyond the last stop.
        # Drum fills throw the route switches. The tunnels stay unlit.
        step = .25 if act!=2 else .5
        station = abs(d-step*np.rint(d/step))
        limits = (1.10+.25*(v["block"]%3), 1.53-.25*v["turn"], .56+.42*low)
        extent = min(span,limits[j]+.32*go)
        if not v["trip"] and s.opened<16:
            extent *= (.78,.95,.5)[j]
        marker = d+.25*switch+.125*reverse
        if act==1:
            marker = abs(d-1.)
        elif act==2:
            marker += v["rail"]
        elif act==3:
            marker += .25*int(v["clock"]//2)
        block = marker*(2 if act!=3 else 1)
        gap = abs(block-np.rint(block))
        solid = (gap<.26+.08*low) & (d<extent)
        line = solid & (station>.048)
        weight = depth*(.55+.29*go)
        if j==2:
            weight *= .65+.35*go
        ink(rgb,i,colours[j],line*weight)
        # Black edging around the white enamel signs makes them legible
        # even when the coloured section behind a sign is switched on.
        ticks = (station<.018)&(d<extent+.04)&(d>.09)
        ink(rgb,i,c["tile"],ticks*depth*(.35+.29*hat))
        # Floor express leaves on a kick, two short carriages with a dark
        # coupling. The snare goes round the right-angle bend overhead.
        if j==0:
            a = (.12+min(1.,k*1.42)*1.54)
            if reverse:
                a = 1.87-a
            dist = abs(d-a)
            train = ((dist<.22)&(dist>.032)) | ((dist>.29)&(dist<.44))
            ink(rgb,i,colours[0],train*depth*go*max(0.,1.24-k))
            ink(rgb,i,c["tile"],(dist<.072)*depth*go*max(0.,1.-k))
        elif j==1:
            a = 1.+(1-2*v["turn"])*min(.89,slap*1.42)
            dist = abs(d-a)
            cut = max(0.,1.14-slap)*go
            ink(rgb,i,c["metro"],(dist<.33)*cut*depth)
            ink(rgb,i,c["tile"],(dist<.089)*cut*depth)
        else:
            ink(rgb,i,colours[2],(d<.23+1.15*low)*(.38+.43*go)*depth)
        if j<2:
            # The bass opens an entire block on one line and cuts the
            # crossed station sign out of the other.
            at = .5+.5*((v["block"]+j)%3)
            ink(rgb,i,colours[2],(abs(d-at)<.36*low)*go*(j==switch)*.94)
            ink(rgb,i,c["tile"],diag*(j!=switch)*low*go*.81)
        if fresh:
            # New white track erupts from the buffers, then cools to map
            # colours as the next junction is built. Second breach forks.
            a = .36+age*(.63+.14*j)
            if age>4:
                a = length-(age-4)*.56
            front = abs(d-a)
            if second:
                front = np.minimum(front,abs(d-(length-a)))
            ink(rgb,i,colours[j],(d<min(length,age*.86+.52))*(gap>.34)*depth*fresh*.72)
            white = np.clip((.37-front)*5,0.,1.)*fresh*depth
            ink(rgb,i,c["tile"],white*(.88 if j!=2 else .58))
        rgb[i] *= (s.light*(.22+.78*out)*np.where(d<span+.16,1.,out**3))[:,None]
        # A large station with a black surround, held while the note lasts.
        for stop in v["stops"]:
            lag,where,at = stop
            if j!=where or lag>1.65:
                continue
            lit = max(np.exp(-lag/.47),h.level if stop is v["stops"][-1] else 0.)
            dist = abs(d-at*min(1.,out*1.6))
            q = np.flatnonzero(dist<.19)
            rgb[i[q]] *= 1.-lit
            ink(rgb,i,c["tile"],(dist<.088)*lit*s.hero_light*1.15)
    i = f.cube.corner[1^flip]
    rgb[i] = c["signal"]*(.36+.60*max(low,e.thump))*s.hero_light
    rgb[i[f.cube.diagonals[i]]] = c["tile"]*max(fresh,.6*hat,.28)*s.hero_light
    # Let the enamel stay luminous for a fraction of a beat when a
    # switch changes. This also keeps the three branches from blinking
    # in unison when both new tracks cross the same interchange.
    rgb *= min(1.,.22+f.energy*3.6)
    if f.discontinuity or "after" not in v:
        v["after"] = np.zeros_like(rgb)
    # Keep a single station brighter than the junctions, where several
    # lines can overlap. Compress only the bright end of the range.
    np.minimum(rgb,1.,out=rgb)
    rgb *= .81-.095*fresh
    np.maximum(rgb,v["after"]*np.exp(-db/.245),out=rgb)
    v["after"][:] = rgb
