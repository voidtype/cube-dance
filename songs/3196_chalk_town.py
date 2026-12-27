"""Kidman. A theatre of chalk marks and doorways with no walls. A honey spot
paces the apron, opening another door on every phrase of the voice. Lavender
curtains descend and snow shakes loose. At the drop the chalk plan springs
upright, trapping a square of black where the spot escaped. Next time the
houses unfold in pairs from opposite sides and erase their own foundations."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Kidman (feat. Zoe Klinck)", "artist":"Tokyo Prose", "bpm":174.0, "seconds":313}
SWATCHES = {"chalk":"#c2e3ff", "dusk":"#7655da", "velvet":"#342075",
            "honey":"#ff940d", "snow":"#f1eaff"}
KNOBS = {"pace":Knob(1,.38,1.85), "curtain":Knob(1,.4,1.65)}
PADS = {"door":Pad("fire","honey"), "snowfall":Pad("hold","snow")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    post = np.flatnonzero(cube.posts)
    floor = np.flatnonzero(~cube.posts & (y<0))
    fly = np.flatnonzero(~cube.posts & (y>0))
    along = np.where(np.abs(x)<np.abs(z),x,z)
    # Only one rod of each beam has chalk on it. Cross ticks divide the lots.
    chalk = (np.abs(cube.xyz)>1.24).sum(axis=1)>=2
    road = along[floor]
    plots = np.minimum.reduce([np.abs(road-q) for q in (-.78,-.51,.13,.54,.78)])
    return dict(score=Score(),hero=Hero("voice",315,750), x=x,y=y,z=z,
                post=post,floor=floor,fly=fly,along=along,plots=plots,chalk=chalk,
                fold=(np.abs(x[post])>.93).astype(np.float32),
                dust=cube.rng.random(len(post)).astype(np.float32),
                air=cube.rng.random(len(post)).astype(np.float32),
                foot=-.64, dest=-.64, step=0, door=9., side=1, kick=9., snap=9.,
                time=0., low=0., walk=0., base=0, snow=0., pitch=.4, act=0)


def paint(rgb, i, hue, amount):
    j = np.flatnonzero(amount>.008)
    rgb[i[j]] += hue*amount[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",315,750),foot=-.64,dest=-.64,door=9.,side=1,
                  step=0,kick=9.,snap=9.,low=0.,walk=0.,base=0,snow=0.,act=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["time"] += b
    if s.drop:
        st["base"],st["act"] = e.beats,s.drops
        if f.track and f.track.phrase:
            st["act"] = max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.25*s.span))
    n = e.beats-st["base"]
    second = st["act"]%2==0 and st["act"]>0
    scene = (n//32+st["act"])%4
    reverse = n//8%2
    paired = n//16%2
    r = s.since
    stand = min(1.,max(0.,(12-r)/3))
    go = max(stand,s.drive)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.18))
    low,t = st["low"],st["time"]
    st["snow"] += b*(.22+.31*go+.43*e.air)
    # Each address is a stop on the front apron. A syllable trips a door
    # even mid-stride. In the instrumental an understudy takes slower steps.
    st["door"] += b
    st["walk"] += b*f.knob["pace"]
    call = h.note or (h.on and st["door"]>.37 and abs(h.pitch-st["pitch"])>.19)
    if call or f.pad["door"].pressed or st["walk"]>3.6-1.9*go or s.drop:
        st["walk"],st["door"],st["pitch"] = 0.,0.,h.pitch
        st["step"] = (st["step"]+1)%8
        target = (-.84,-.55,-.17,.25,.72,.92,.46,-.34)[st["step"]]
        st["dest"] = -target if second else target
        st["side"] = 1 if st["dest"]>0 else -1
        if s.drop:
            st["dest"] = st["side"]*1.12
    st["foot"] += (st["dest"]-st["foot"])*(1-np.exp(-b*f.knob["pace"]/(.38-.21*go)))
    foot = st["foot"]
    heard = max(h.level,np.exp(-st["door"]/.63))
    opened = min(1.,.42+st["door"]*4)*max(heard,.3)
    # Chalk rectangles interrupted at every door. The foundations vanish
    # behind the escaping spot and are redrawn by the sub.
    i = st["floor"]
    x,z,q = st["x"][i],st["z"][i],st["along"][i]
    road = z>.78
    d = np.abs(x-foot)
    wing = (z>-.05)&(x*st["side"]<0)
    end = (.23+.56*low)
    lots = st["plots"]
    erase = np.clip((d-.12-.24*opened)*8,0,1)
    if stand:
        erase *= 1-stand*(np.sign(foot)*x<abs(foot))
    plan = ((st["chalk"][i] & (lots>.07)) | (lots<.026))
    paint(rgb,i,c["chalk"],plan*erase*np.where(road,.56,.29*wing)*(.64+.33*go))
    # Bass opens windows between the property marks.
    bays = (np.abs(q)<end)&(lots>.082)&(~st["chalk"][i])
    paint(rgb,i,c["dusk"],bays*(.28+.67*low)*go*np.where(road,1.,.54*wing))
    # Drops lift the walls from their actual chalk lines. A kick repeats
    # the lift a storey at a time, with a bright sill above the dark windows.
    j = st["post"]
    a,y,v = st["x"][j],st["y"][j],st["z"][j]
    front = v>0
    near = np.where(front,1.,.04+.44*stand)
    u = (y+1)*.5
    k = st["kick"]
    if second:
        delay = .43*(a*v<0)
    else:
        delay = .26*(v<0)
    if stand:
        lift = np.minimum(1.,.17+1.55*np.maximum(0.,r-delay))
    else:
        lift = np.clip(.18+.76*go+.11*low+.13*a*(1-2*reverse),0,1)
    ledge = np.clip((k-.12*(a<0)*paired)*1.38,0,1)
    if st["act"]>=3 and stand:
        # The final set flies in upside down, from the roof to the stage.
        lift = np.clip(.12+1.22*(r-.31*(a>0)),.05,1.)
        u = 1-u
    window = np.abs(u-(.24+.42*low+.11*a*(1-2*reverse)))
    cut = (a*st["side"]>0)&front&(window<.105+.17*opened)
    floors = (u<lift)&~cut&((u<.18+.24*low)|(stand>.04))
    level = (.08+.38*go+.47*stand)*near
    # Lavender fabric pools in low scallops and is drawn to the roof by
    # the snare. A travelling hem can still be seen in the quiet passage.
    pleat = st["fold"]
    drop = (.19+.16*np.cos(t*.39+a*.81+v*1.4)+.095*pleat)*f.knob["curtain"]
    hem = 1-drop*(1-.77*e.crack)
    drape = (u>hem)&(~cut)
    paint(rgb,j,c["dusk"],drape*(.27+.35*pleat)*near*(1-.69*stand))
    paint(rgb,j,c["chalk"],(np.abs(u-hem)<.035)*near*(.33+.43*e.crack)*(~cut))
    lath = st["chalk"][j] if scene!=3 else pleat<.5
    paint(rgb,j,c["dusk"],floors*level*(.72+.28*pleat)*(window>.10))
    paint(rgb,j,c["chalk"],floors*lath*near*(.38*go+.56*stand))
    rise = np.abs(u-ledge)
    paint(rgb,j,c["chalk"],(rise<.136)*(~cut)*near*max(0.,1.2-k)*(.32+.66*go))
    paint(rgb,j,c["snow"],(np.abs(u-lift)<.045)*near*go)
    # Snow travels down each rod at a slightly different speed.
    snow = (u+st["snow"]*(.7+.3*st["air"])+st["dust"]*2.5)%1
    many = .018+.039*e.air+.13*f.pad["snowfall"].held
    paint(rgb,j,c["snow"],(snow<many)*near*(.46+.41*e.crack))
    # Overhead fly bars part on the snare. When the walls reach them
    # lintels unfold, leaving one doorway missing on the front elevation.
    l = st["fly"]
    q,z = st["along"][l],st["z"][l]
    view = np.where(z>.75,1.,stand*.46*(z>-.44))
    split = np.abs(q) if not paired else np.abs(q-.25*st["side"])
    edge = np.abs(split-min(1.,st["snap"]*1.64))
    paint(rgb,l,c["dusk"],(edge<.16)*view*max(0.,1.25-st["snap"])*(.33+.73*go))
    paint(rgb,l,c["snow"],(edge<.07)*view*max(0.,1.15-st["snap"])*go)
    slots = np.abs(q-foot)>.19
    paint(rgb,l,c["dusk"],slots*(np.abs(split-.54*low)<.09+.18*stand)*view*go*.63)
    if stand:
        arch = (split>max(0.,.95-1.44*r))&slots
        paint(rgb,l,c["chalk"],arch*view*stand*(.53+.37*st["chalk"][l]))
    build = .22+.78*min(1.,max(0.,s.togo/8))
    # Until the set stands up, the rafters are bare beyond the moving
    # door. The wings of the stage vanish between curtain calls.
    if stand<.02:
        rgb[l[np.abs(q)>.77]] *= .055
        rgb[i[(~road)&(~wing)]] *= .03
    # As long as the drums keep going one house stays standing. A knock
    # at its door leaves the lintel suspended above a dark, empty post.
    if go>.38 and stand<.95:
        neighbour = 1-2*((n//4)%2)
        landing = (.48+.24*np.sin(.76*t)) if scene%2 else (.26+.56*low)
        wall = (a*neighbour>0)&(np.abs(u-landing)<.24)&(~cut)
        paint(rgb,j,c["dusk"],wall*go*np.where(front,.60,.39))
        lintel = (q*neighbour>.76)&(z>.75)
        paint(rgb,l,c["chalk"],lintel*go*(.22+.58*e.crack))
    rgb *= build*s.light*(1-.22*h.shine)
    # The honey spot and its pale collar stay in front of the scenery.
    light = s.hero_light*(.67+.33*heard)
    paint(rgb,i,c["honey"],road*(d<.18+.17*heard)*light)
    paint(rgb,i,c["snow"],road*(d<.065)*light)
    rgb[j[cut]] *= .08
    paint(rgb,j,c["honey"],cut*(.55+.52*opened)*s.hero_light)
    paint(rgb,j,c["snow"],cut*(window<.055)*heard*s.hero_light)
    rgb *= min(1.,.25+3*f.energy)
