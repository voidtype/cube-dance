"""Blodeuwedd. Oak catkins, broom and meadowsweet blow in on three paths.
On the lead they tuck into a swaying bride, one green post with a crown of
flowers. The bass spreads her skirts and the breakbeat pulls petals free.
At the drop her crown splits into two amber eyes. The pale petals turn
over to show violet flight feathers. She beats both wings, then banks.
The second flight comes towards the crowd, one wing ahead of the other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Beautiful, Remastered (Nu:Tone Remix)", "artist":"Phuturistix",
        "bpm":168.0, "seconds":334}
SWATCHES = {"oak":"#83bd25", "broom":"#ffbd08", "cream":"#fff2bc",
            "amber":"#ff7704", "dusk":"#6626dc", "down":"#e0c4ff"}
KNOBS = {"bloom":Knob(1.,.48,1.4),"wingspan":Knob(1.,.55,1.35)}
PADS = {"bouquet":Pad("fire","broom"),"fly":Pad("hold","down")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Flowers can arrive along a lintel, up the stem or out of the depth.
    walks = []
    for side in (-1,1):
        corner = 3 if side<0 else 7
        paths = []
        for bit in (4,2,1):
            i,u = cube.route(corner^bit,corner)
            paths.append((i,u))
        walks.append(paths)
    sockets = (z>.72)&(y>.72)&(abs(x)>.72)
    i = np.flatnonzero(sockets)
    radius = np.hypot(abs(x[i])-.907,y[i]-.907)
    vertical = cube.posts | (cube.corners & (abs(y)<np.minimum(abs(x),abs(z))))
    return dict(hero=Hero("lead",350,1180),score=Score(),walks=walks,
                eyes=i,radius=radius,top=np.flatnonzero(~vertical & (y>0)),
                floor=np.flatnonzero(~vertical & (y<0)),posts=np.flatnonzero(vertical),
                along=np.where(abs(x)<abs(z),x,z), x=x,y=y,z=z,
                angle=np.arctan2(z-.91*np.sign(z),x-.91*np.sign(x)),
                lane=((abs(x)>.93)*.09+(abs(z)>.93)*.12).astype(np.float32),
                time=0.,beat=9.,clap=9.,note=9.,call=0, pitch=.5, side=1,
                pos=np.array([.09,.42,.65]),bass=0.,wind=0.,owl=0.,take=0, bouquet=9.)


def paint(rgb,i,colour,strength):
    j = np.flatnonzero(strength>.012)
    if j.size:
        rgb[i[j]] += colour*strength[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",350,1180),time=0.,beat=9.,clap=9.,note=9.,call=0,
                 side=1,pitch=.5,bass=0.,wind=0.,owl=0.,take=0,bouquet=9.)
        v["pos"][:] = (.09,.42,.65)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(owl=1.,take=s.drops,note=0.)
        if f.track and f.track.phrase:
            v["take"] = sum(p.kind=="chorus" and (k==0 or f.track.phrases[k-1].kind!="chorus")
                            for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.18)
    v["time"] += b
    t = v["time"]
    v["beat"] = 0. if e.kick or s.drop else v["beat"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["bouquet"] = 0. if f.pad["bouquet"].pressed else v["bouquet"]+b
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.29):
        v.update(note=0.,call=v["call"]+1,pitch=h.pitch)
    if e.beat and e.beats%32==0:
        v["side"] *= -1
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.19))
    v["wind"] += (e.thump-v["wind"])*(1-np.exp(-b/.12))
    burst = min(1.,max(0.,(11-s.since)/3))
    flight = max(burst,float(f.pad["fly"].held),min(1.,max(0.,(s.storm-.55)*2.8)) if s.drops else 0.)
    v["owl"] += (flight-v["owl"])*(1-np.exp(-b/.83))
    gift = max(0.,1-v["bouquet"]/3.)
    owl = v["owl"]*(1-gift)
    bride = 1-owl
    go = max(s.drive,burst)
    second = v["take"]>=2
    bass,wind = v["bass"],v["wind"]
    beat,clap = v["beat"],v["clap"]
    voice = max(h.level,np.exp(-v["note"]/.44))
    sway = .17*np.sin(.74*t)+.095*np.sin(t*1.6)
    size = f.knob["bloom"]
    # Lower hem. The kick tears two petals from its centre and bass fans out the leaves.
    i = v["floor"]
    u = v["along"][i]
    near = np.where(v["z"][i]>.61,1.,.17)
    reach = abs(u-.18*np.sin(.57*t))
    skirt = (reach<.21+.48*bass)&(np.cos(u*11+2*sway)>.02)
    paint(rgb,i,c["oak"]*bride+c["dusk"]*owl,skirt*near*(.42+.63*go))
    toss = abs(abs(u)-.08-1.29*beat)
    paint(rgb,i,c["broom"]*bride+c["down"]*owl,(toss<.143)*near*go*max(0.,1.15-beat))
    if bride>.03:
        i = v["posts"]
        y,x,z = v["y"][i],v["x"][i],v["z"][i]
        left = x*v["side"]>0
        face = np.where(z>0,1.,.15*go)
        stem = np.cos(v["angle"][i]+y*2.6+4*sway)
        paint(rgb,i,c["oak"],left*(stem>.24)*face*bride*(.53+.34*bass))
        # The opposite sleeve catches loose florets tossed up by the snare.
        fall = y+.8-1.9*clap+.45*v["lane"][i]
        paint(rgb,i,c["cream"],(abs(fall)<.18)*face*bride*go*max(0.,1.14-clap))
        bud = y-.42-sway+.32*np.cos(1.28*t+v["angle"][i])
        paint(rgb,i,c["broom"],(abs(bud)<.22*size)*left*face*bride*.83)
        # Catkin, broom and meadowsweet have different speeds and petal counts.
        for k,(i,u) in enumerate(v["walks"][int(v["side"]>0)]):
            active = (v["call"]%3==k)
            v["pos"][k] = (v["pos"][k]+b*(.034+.013*k+.035*go+.135*active*voice))%1
            pos = 1-(1-v["pos"][k])**1.45
            d = abs(u-pos)
            petal = (.059+.02*go+.054*voice*active+.09*gift)*size
            fringe = (d<petal)&(np.cos(d*(52+21*k))>-.56)
            light = bride*(.64+.32*go+.34*voice*active)
            paint(rgb,i,c[("broom","cream","oak")[k]],fringe*light)
            paint(rgb,i,c["cream"],(d<.037)*light)
            paint(rgb,i,c["broom"],(u>.925-.06*voice-.04*gift)*bride*(.47+.38*voice))
    # Clap unfolds the crown across the brow, the melody picks out an individual spray.
    i = v["top"]
    u,x,z = v["along"][i],v["x"][i],v["z"][i]
    near = np.where(z>.69,1.,.15)
    fan = abs(abs(u)-.72+clap*1.26)
    paint(rgb,i,c["broom"]*bride+c["down"]*owl,(fan<.122)*go*near*max(0.,1.12-clap))
    lead = abs(u-(v["pitch"]-.5)*1.32)
    paint(rgb,i,c["cream"],(lead<.074+.135*voice)*near*(.32+.72*voice))
    if owl>.03:
        # Fold the two wings round the sides. A second flight comes out of the depth.
        turn = (e.beats//8)%2
        bank = s.scene%3==1 or second
        phase = s.since if s.drops else t
        if second:
            phase += .6
        stroke = .55*np.cos(phase*np.pi/2)+.28*wind
        depth = 1-z
        long = np.where(abs(z)<abs(x),1.+.5*depth,abs(x))
        spread = (.73+.38*wind+.52*min(1.,phase/1.6))*f.knob["wingspan"]
        if second:
            long = 2-long
        band = np.cos(12*long+stroke*3.3+x*turn)
        feather = (long<spread)&(band>.16)
        paint(rgb,i,c["dusk"],feather*owl*(.72+.33*bass))
        paint(rgb,i,c["down"],(band>.68)*feather*owl*.48)
        i = v["posts"]
        x,y,z = v["x"][i],v["y"][i],v["z"][i]
        weight = np.where(z>0,1.,.165)*owl
        offset = .31*x*np.sin(.74*phase) if bank else 0.
        if second:
            # Bank almost vertically. One wing is outstretched as the other folds in.
            stroke = .64*x*np.cos(phase*np.pi/2)+.16*wind
        length = (.89+.41*bass+.27*voice)*f.knob["wingspan"]
        tip = y-.17-stroke+offset+.85*v["lane"][i]
        plume = np.cos((10+2*turn)*tip+.44*x)
        cover = (abs(tip)<length*.53)&(plume>-.27)
        paint(rgb,i,c["dusk"],cover*weight*1.18)
        paint(rgb,i,c["down"],(plume>.52)*cover*weight*(.36+.33*voice))
        primary = abs(tip+length*.51-.22*voice)
        paint(rgb,i,c["cream"],(primary<.11)*weight*(.55+.29*wind))
    rgb *= (.63+.22*go+.18*burst)*s.light*(.25+.75*min(1.,max(0.,s.togo/8)))
    # Two annuli on the actual crossed lacing. Black centres stay clear of the wings.
    if owl>.03:
        i,r = v["eyes"],v["radius"]
        rgb[i] *= 1-owl
        halo = (r>.056)&(r<.153+.02*voice)
        paint(rgb,i,c["amber"],halo*owl*s.hero_light*(.91+.42*voice))
        paint(rgb,i,c["cream"],(abs(r-.102)<.021)*owl*s.hero_light*(.4+.62*voice))
    rgb *= min(1.,.17+3.8*f.energy)
