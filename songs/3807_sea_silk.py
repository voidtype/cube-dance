"""Sea silk. A pearl diver goes down one front post, clips a fan shell
and surfaces with one brown hair. A sung syllable leaves a bead of air
in her wake. Kicks open the shell, bass rolls the ink and the snare
whips a comb through the catch. At the drop every winding of the dull
thread catches the sun at once. First a single length sways above the
water, then two skeins swing through one another."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Girl And The Sea - Main Mix", "artist": "The Presets", "bpm": 125.99, "seconds": 256}
SWATCHES = {"ink": "#311172", "sea": "#1b519e", "pearl": "#baffff",
            "hair": "#883818", "silk": "#ffaf08", "sun": "#fff6a1"}
KNOBS = {"swell": Knob(1.,.18,1.6), "twist": Knob(1.,.4,1.8)}
PADS = {"surface": Pad("fire","pearl"), "gild": Pad("hold","silk")}


def setup(cube):
    a = Place(cube)
    x,y,z = cube.xyz.T
    # One trip goes down a post and back up, then across the sea to
    # the next shell. u is distance on the folded frame in edge lengths.
    i = np.flatnonzero(z>.96)
    u,v = x[i],y[i]
    r = np.maximum(abs(u),abs(v))
    u,v = u/r,v/r
    loop = np.where(abs(v)>=abs(u),np.where(v>0,.5+.5*u,2.5-.5*u),
                    np.where(u>0,1.5-.5*v,3.5+.5*v))
    outside = ((abs(x)>1.22)&cube.posts)|((abs(y)>1.22)&cube.rails)
    floor = np.flatnonzero((y<-.98)&(~cube.posts))
    roof = np.flatnonzero((y>.98)&(~cube.posts))
    return dict(h=Hero("voice",355,1010),score=Score(),a=a,x=x,y=y,z=z,i=i,loop=loop,
                outer=outside[i],stripe=(z[i]>1.22),
                post=np.flatnonzero(cube.posts),floor=floor,roof=roof,diag=cube.diagonals,
                far=1.3-np.minimum(abs(x),abs(z)),time=0.,phase=0.,low=0.,kick=9.,
                slap=9.,breath=[],shine=0.,turn=0,start=0,note=9.,pitch=.5,spool=0.,way=1)


def add(rgb,i,tone,v):
    j = np.flatnonzero(v>.007)
    rgb[i[j]] += tone*v[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(time=0.,phase=0.,kick=9.,slap=9.,low=0.,breath=[],shine=0.,
                  turn=0,start=0,note=9.,spool=0.,way=1,h=Hero("voice",355,1010))
    h = st["h"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["time"] += b
    st["note"] += b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["slap"] = 0. if e.snap else st["slap"]+b
    if e.snap:
        st["way"] *= -1
    if s.drop:
        st.update(shine=1.,turn=s.drops,start=e.beats,spool=0.)
        if f.track and f.track.phrase:
            st["turn"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n,t,k,clap = e.beats-st["start"],st["time"],st["kick"],st["slap"]
    later = st["turn"]>=2
    reveal = min(1.,max(0.,(12-s.since)/3))
    go = max(s.drive,reveal)
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.20))
    low = st["low"]
    want = max(reveal,float(f.pad["gild"].held),s.storm if st["turn"] and s.storm>.6 else 0.)
    st["shine"] += (want-st["shine"])*(1-np.exp(-b/(.23 if want else 2.)))
    gold = st["shine"]
    # One swallow of air at the top, a slow dive, a pause on the floor,
    # a much faster ascent. As the music builds she comes up for light.
    st["phase"] += b*(.7+.3*go+.28*(s.scene%3==2))
    if f.pad["surface"].pressed:
        st["phase"] = 16*(st["phase"]//16)+9.
    phase = st["phase"]%16
    side = 1 if int(st["phase"]//16)%2 else -1
    down = min(1.,phase/7.)
    up = min(1.,max(0.,(phase-9)/4.))
    depth = .5*(1-np.cos(np.pi*down))*(1-up*up)
    depth *= min(1.,max(0.,s.togo/7.))
    if s.since<12:
        depth *= 1-reveal
    cross = min(1.,max(0.,(phase-13)/3.))
    pos = (1+depth-cross if side>0 else -depth+cross)%4
    new = h.note or (h.on and abs(st["pitch"]-h.pitch)>.16 and st["note"]>.27)
    if new:
        st.update(note=0.,pitch=h.pitch)
        st["breath"] = st["breath"][-5:]+[[pos,side,0.,h.pitch]]
        st["spool"] += .13+.18*h.pitch
    # Fan shells. The ridges radiate from each lower corner. One
    # kick spreads them apart, then the shell snaps back to the sand.
    i = st["floor"]
    x,z,d = st["x"][i],st["z"][i],st["far"][i]
    choose = (x*side>0) | (n//8%2==1)
    spring = max(0.,1-k/.93)**2
    radius = .30+.24*low+.63*spring+.24*choose
    flutes = np.cos(27*d/(.62+.59*spring)+2*st["a"].lane[i])
    fan = (d<radius)&((flutes>-.25)|st["diag"][i])
    weight = np.where(z>0,1.,go*.08)*(.46+.54*go)*(1-.55*gold)
    add(rgb,i,c["sea"],fan*weight)
    add(rgb,i,c["hair"],(d<.38)*weight*(st["a"].grain[i]>.49)*(~st["diag"][i]))
    add(rgb,i,c["pearl"],(abs(d-radius)<.107)*choose*weight*(.27+.73*spring))
    # A deep swell bends across the posts. She pulls a single fibre
    # out of the blades on the way up, never wider than one strip.
    i = st["post"]
    x,y,z = st["x"][i],st["y"][i],st["z"][i]
    swell = .25*np.sin(1.47*t+x*1.6)*f.knob["swell"] + .45*low
    water = y-swell
    bands = np.sin(8*water+2*t+1.4*x)
    layer = (water<.24)&(bands>-.4)
    power = np.where(z>0,.89,.10*go)*(1-.75*gold)
    add(rgb,i,c["ink"],layer*power*(.66+.49*low))
    add(rgb,i,c["sea"],(abs(water-.24)<.105+.20*low)*power*(.53+.46*go))
    rope = (x*side>0)&(z>1.21)&(abs(x)>1.21)&(y<1-2*depth)
    add(rgb,i,c["hair"],rope*float(phase>8)*(1-gold))
    # Comb teeth travel over the loose catch. The clap sweeps them the
    # other way. On the offbeat the tips turn edge-on in the light.
    i = st["roof"]
    x,z,d = st["x"][i],st["z"][i],st["far"][i]
    y_top = st["y"][i]
    teeth = np.sin(30*d-4*t)>-.15
    rake = abs(x*st["way"]+1.2-3.4*clap)<.40
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,e.air*3)
    add(rgb,i,c["hair"],teeth*(z>.54)*(y_top>1.21)*(.39+.37*go)*(1-gold))
    add(rgb,i,c["pearl"],rake*(z>0)*max(0.,1-clap)*(.41+.58*go))
    add(rgb,i,c["sun"],teeth*(z>0)*hat*.55)
    rgb *= s.light*(.14+.86*min(1.,max(0.,s.togo/8)))
    # The skein is wound around the four chords of the front truss.
    # Light the crest of each turn. Two independent pitches of winding
    # make the turns separate then lie on top of one another.
    i,u = st["i"],st["loop"]
    st["spool"] *= np.exp(-b/.55)
    swing = (.58*np.sin(t*.66)+.11*np.sin(t*1.51)+.29*st["spool"]+.37*spring*gold)*f.knob["twist"]
    strands = 2 if gold>.15 and (later or n//16%2) else 1
    for j in range(strands):
        v = u if not j else 4-u
        theta = (2*np.pi*(2+j)*v+2.5*swing+1.1*j)
        wave = np.sin(theta + np.pi*st["stripe"] + 1.55*st["outer"])
        cord = (wave>.32-.32*reveal)&((st["stripe"] & st["outer"]) if gold<=.15 else True)
        light = (.33+.31*go)*min(1.,max(0.,s.togo/10))
        add(rgb,i,c["hair"],cord*light*(1-gold)*s.light)
        if gold>.01:
            add(rgb,i,c["silk"],cord*gold*(.81+.19*low)*s.light)
            lustre = np.cos(6.28*v-3*swing-1.4*t+2*j)
            add(rgb,i,c["sun"],cord*(lustre>.50)*gold*(.39+.51*h.level)*s.hero_light)
    if reveal:
        i = st["roof"]
        fold = np.sin(9*st["far"][i]+5*swing+st["a"].lane[i]*3)
        add(rgb,i,c["silk"],(fold>-.08)*reveal*np.where(st["z"][i]>0,.85,.29))
    # The pearl and the beads of air. A bead climbs the post it was
    # breathed out on, turns at the surface and rolls towards the comb.
    i = st["i"]
    for bubble in st["breath"]:
        bubble[2] += b
        start,direction,age,pitch = bubble
        gap = abs((u-start+direction*age*(.27+.17*pitch)+2)%4-2)
        add(rgb,i,c["sun" if gold>.5 else "pearl"],(gap<.048+.045*pitch)*np.exp(-age/1.14)*s.hero_light)
    st["breath"] = [q for q in st["breath"] if q[2]<3.]
    gap = abs((u-pos+2)%4-2)
    halo = (gap<.154+.091*h.level)
    rgb[i[halo]] *= .055
    add(rgb,i,c["pearl"],(gap<.077+.072*h.level)*(.78+.5*np.exp(-st["note"]/.45))*s.hero_light)
    rgb *= min(1.,.18+3*f.energy)
