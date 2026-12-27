"""The Last Dance. Chairs turn upside down in a closing café. Clare sings into the
last rose bulb, and the broom on the front post wears a fan of pale bristles.
The kick sweeps dust along the skirting and the snare makes it leap. At the drop
the chairs fall off the tables and waltz in pairs. On the next, the partners
trade heights, then dance along the floor while the lamp swings overhead."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "The Last Dance - Danny Byrd Remix", "artist": "Clare Maguire", "bpm": 175.0, "seconds": 326}
SWATCHES = {"rose":"#ff2969", "pool":"#a3073e", "shade":"#ffb4cd", "wood":"#962cff", "straw":"#ffdb94"}
KNOBS = {"swing": Knob(1., .1, 1.6), "bristles": Knob(1., .35, 1.75)}
PADS = {"dip": Pad("fire","straw"), "encore": Pad("hold","wood")}


def setup(cube):
    g = Place(cube)
    x,y,z = cube.xyz01.T
    p = np.flatnonzero(cube.posts)
    floor = np.flatnonzero((y<.15) & (~cube.posts) & (z>.15))
    roof = np.flatnonzero((y>.85) & (~cube.posts) & (z>.22))
    # Footprints fold round the two front corners onto the side rails.
    path = np.where(np.abs(x-.5)<np.abs(z-.5),x,np.where(x<.5,z-1,2-z))
    path = np.where(cube.corners,x+np.sign(x-.5)*(1-z),path)
    lane = ((abs(x[p]-.5)>.45).astype(int)+2*(abs(z[p]-.5)>.45))
    return dict(score=Score(), hero=Hero("voice",285,960), p=p, y=y[p], lane=lane,
                seat=(x[p]>.5).astype(int)+2*(z[p]<.5), floor=floor, roof=roof,
                top=path[roof], foot=path[floor], grain=g.grain[floor], rod=g.lane[p].astype(np.float32),
                mesh=cube.diagonals[roof], lace=cube.diagonals[floor], time=0., step=0., swivel=0.,
                kick=9., snap=9., dip=9., call=9., side=0, pitch=.5, start=0, dance=0,
                 tilt=0., up=np.zeros(4,np.float32), weight=0., arm=0., lamp=.5)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",285,960),time=0.,step=0.,swivel=0.,kick=9.,snap=9.,
                  dip=9.,call=9.,side=0,start=0,dance=0,tilt=0.,weight=0.,arm=0.,lamp=.5)
        st["up"].fill(0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        st.update(start=e.beats,dance=s.drops,step=0.,swivel=0.)
        if f.track and f.track.phrase:
            st["dance"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                    for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed))
    n = e.beats-st["start"]
    act = (s.scene+(0,0,1,2,1)[min(4,st["dance"])])%3
    pair = n//8%2
    go = max(s.drive, min(1.,max(0.,(12-s.since)/3)))
    dance = max(float(f.pad["encore"].held), s.storm if st["dance"] and go>.43 else 0.)
    landing = max(0.,1-s.since/2)**2
    build = min(1.,max(0.,1-s.togo/12))
    live = min(1.,.16+f.energy*3)
    power = live*s.light*(1-.73*build)
    st["time"] += b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["snap"] = 0. if e.snap or s.drop else st["snap"]+b
    st["dip"] = 0. if f.pad["dip"].pressed or s.drop else st["dip"]+b
    st["call"] += b
    st["weight"] += (min(1.,e.rumble)-st["weight"])*(1-np.exp(-b/.17))
    low = st["weight"]
    if e.kick:
        st["step"] += -1 if f.reverse else 1
    if h.note:
        st.update(call=0.,side=1-st["side"],pitch=h.pitch)
    voice = max(h.level,np.exp(-st["call"]/.7))
    st["swivel"] += (st["step"]-st["swivel"])*(1-np.exp(-b/.26))
    st["tilt"] += b*(.41+go*.31+.46*dance)
    turn = st["tilt"]+st["swivel"]*.77
    leap = np.sin(np.pi*min(1.,st["snap"]/1.23))
    bow = np.sin(np.pi*min(1.,st["dip"]/2.4))
    scale = f.knob["swing"]
    # Seat, two narrow legs and feet. Rotate the lit rods to twirl a chair.
    which,y,lane = st["seat"],st["y"],st["lane"]
    front = which<2
    order = np.array([1,0,3,2])
    stacked = (n%32>=order*5+2) | (build>0)
    st["up"] += (stacked-st["up"])*(1-np.exp(-b/.55))
    angle = np.arange(4)*np.pi + (np.arange(4)>1)*1.57 + turn
    if act==1:
        angle[1::2] = -turn+np.pi/2 + np.arange(2)*np.pi
    heights = .34+.18*np.sin(angle)*scale+.17*leap+.09*low
    if act==2:
        heights = .23+.36*np.abs(np.sin(angle*.56))+.2*leap
    if st["dance"]>=4 and n<16:
        heights = .48+.28*np.sin(1.4*turn+np.arange(4)*np.pi)+.09*leap
    level = (.30+.42*st["up"])*(1-dance)+dance*(heights*(1-landing)+landing*.78)
    flip = np.where(st["up"]>.5,-1.,1.) if dance<.5 else np.where(np.cos(angle)>.52,-1.,1.)
    dh = ((level[which]-y)*flip[which]).astype(np.float32)
    rod = (lane-np.floor(angle[which]*.64).astype(int))%4
    seat = abs(dh)<.053+.045*low+.038*dance
    legs = (dh>.06)&(dh<.26+.09*low)&((rod%2)==0)
    heel = legs & (dh>.21+.09*low)
    back = (dh<-.069)&(dh>-.32)&(rod==1)
    weight = np.where(front,1.,.10+.55*go)*(.52+.22*go+.25*dance)
    violet = (seat+legs*.78+back*.55)*weight
    rose = (heel*.73+seat*.22+back*.28)*weight
    # One hand pulls the broom over to the answering post on every vocal attack.
    partner = st["side"] ^ pair
    slant = .26+.18*np.sin(turn*.76)+.28*bow
    hem = .17+.21*leap+.10*slant+.08*st["pitch"]-.14*bow
    bend = y-hem
    strands = (bend<.09)&(bend>-.12*f.knob["bristles"]+.064*st["rod"])
    shaft = (bend>=.09)&(bend<.76-slant*.35)&(lane==int(turn*1.25)%4)
    brush = (which==partner) | (front & (dance>.58))
    broom = brush*(strands*.94+shaft*.64)*(.49+.45*voice+.18*e.crack)
    # On impact the stacked seats slide down together, trailing rose velvet.
    velvet = (dh<0)&(dh>-.29)&(rod!=3)
    rose += velvet*dance*(.25+.65*landing+.19*e.thump)
    shade = np.where(brush & front & (bend<.14),.13,1.)
    paint = violet[:,None]*c["wood"] + rose[:,None]*c["rose"]
    rgb[st["p"]] = paint*shade[:,None]*power + (broom*s.hero_light*live*(1-.56*build))[:,None]*c["straw"]

    # Across the dance floor, two arcs of scuff marks turn in opposite directions.
    u = st["foot"]
    kick = min(1.,st["kick"])
    along = u if st["step"]%2 else 1-u
    broom_at = -.08+1.24*(1-(1-kick)**2)
    trail = broom_at-along
    dust = (trail>0)&(trail<.47*f.knob["bristles"])&(st["grain"]>.29+trail*.95)
    shoe = abs(abs(u-.5)-(.38+.38*np.cos(turn)))
    partners = (shoe<.11+.15*low+.10*dance)
    runner = (abs(trail)<.13+.05*e.thump)
    shine = (partners*(.34+.50*dance)+runner*.62)
    skirt = (st["lace"] & (abs(u-.5)<.67))*(.04+low*.38)*(.23+.77*dance)
    floor = (shine+skirt)[:,None]*c["pool"] + (partners*(.24+.62*dance))[:,None]*c["rose"]
    floor += (dust*(.31+.65*go)*(1-kick*.66)+runner*e.thump*.38)[:,None]*c["straw"]
    rgb[st["floor"]] = floor*power

    # The singer tugs the light cord. A little ivory filament in a much wider rose bulb.
    x = st["top"]
    goal = .5+(.22+.37*st["pitch"])*(1-2*st["side"])*scale
    st["arm"] += ((goal-st["lamp"])*3.4-2.7*st["arm"])*b
    st["lamp"] += st["arm"]*b
    centre = min(1.09,max(-.09,st["lamp"]))
    dist = abs(x-centre)
    oval = dist<.155+.12*voice
    lamp = np.clip(1.18-dist/(.32+.15*voice),0,1)
    pull = (dist<.032+.041*voice)&(~st["mesh"])
    rim = (abs(dist-.139-.12*voice)<.018)
    light = (lamp*(.56+.46*voice)*oval)[:,None]*c["rose"]
    light += (rim*.67)[:,None]*c["rose"]
    light += (pull*(.36+.61*voice))[:,None]*c["shade"]
    if dance>.15:
        twin = np.abs(x-(1-centre))
        light += ((twin<.15+.105*low)*dance*.88)[:,None]*c["wood"]
    rgb[st["roof"]] = light*live*s.hero_light*(1-.48*build)
