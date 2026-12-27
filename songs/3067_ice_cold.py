"""Ice cold. The eight suits in the Hey Ya! band are frozen into one ice tray.
A call cracks a pink seam into one mould. Its answer strikes the mould across
from it. At the drop the tray twists loose and the whole frozen band rattles
in a cocktail shaker. First they bounce in unison, then contrary pairs clap
together, then the tin turns sideways and the ice breaks into smaller pieces."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title": "Hey Ya!", "artist": "LEOWI, Lucky Luke", "bpm": 175.0, "seconds": 188}
SWATCHES = {"ice": "#00dafa", "deep": "#064ae2", "suit": "#95ff15",
            "shout": "#ff0061", "chip": "#dcffff"}
KNOBS = {"throw": Knob(1., .3, 1.2), "ice size": Knob(1., .58, 1.4)}
PADS = {"shake": Pad("fire", "ice"), "split": Pad("toggle", "shout")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    axis = np.abs(cube.xyz).argmin(1)
    # All ice travels along a real bar. Two ends of each bar share the same track.
    i = np.flatnonzero(cube.edges)
    u = np.choose(axis[i], (x[i], y[i], z[i]))
    u = u/max(abs(u))
    face = (z[i]>.71) & (axis[i]!=2)
    side = axis[i]==2
    across = axis[i]==0
    left = np.where(across,y[i],x[i])<0
    # The two horizontal rails, left post and right post each have their own pair.
    start = np.where(across, np.where(y[i]>0,3,1),np.where(x[i]>0,5,1))
    end = start ^ np.where(across,4,2)
    start = np.where(side,a.near[i]&6,start-(z[i]<0))
    end = np.where(side,start+1,end-(z[i]<0))
    depth = np.where(face,1.,np.where(side,.56,.23)).astype(np.float32)
    j = np.flatnonzero(cube.corners)
    wire = cube.diagonals[j]
    return dict(score=Score(), hero=Hero("voice",330,1390), edge=(i,u,face,side,across,left,start,end,depth),
                mould=(j, a.near[j],wire,z[j]>.72), cold=np.zeros(8,np.float32),
                hot=np.zeros(8,np.float32), last=3, note=9., kick=9., clap=9.,
                beat=0., pitch=.45, call=0, drop=0, base=0, shake=99., bass=0., flip=1)


def render(f, rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",330,1390), note=9., kick=9., clap=9.,
                  call=0, drop=0, base=0, shake=99., beat=0., bass=0., flip=1)
        st["cold"].fill(0)
        st["hot"].fill(0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    st["beat"] = 0. if e.beat else st["beat"]+b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["clap"] = 0. if e.snap else st["clap"]+b
    st["shake"] += b
    st["note"] += b
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-b*7))
    st["hot"] *= np.exp(-b/.57)
    st["cold"] *= np.exp(-b/1.8)
    if s.drop:
        st["drop"] = s.drops
        if f.track and f.track.phrase:
            st["drop"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                             for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    if s.drop or f.pad["shake"].pressed:
        st.update(shake=0.,base=e.beats,beat=0.,call=0,flip=1)
        st["cold"][:] = 1.
    if e.snap:
        st["flip"] *= -1
    n = e.beats-st["base"]
    impulse = min(1.,max(0.,(10-st["shake"])/2))
    drive = max(s.drive,impulse)
    live = max(impulse, min(1., (s.storm+.35*drive)*drive))
    act = (max(0,st["drop"]-1)+s.scene)%3
    paired = (act==1 or n//16%2==1) ^ f.pad["split"].active
    kick, clap = st["kick"], st["clap"]
    bass = st["bass"]
    # Call and response. High voices take the top moulds. The answering
    # syllable swaps ends and leaves the previous singer frozen at the back.
    if h.note or (h.on and st["note"]>.30 and abs(h.pitch-st["pitch"])>.2):
        st["call"] += 1
        k = (3 if h.pitch>.38 else 1) ^ (4 if st["call"]%2 else 0)
        st["cold"][st["last"]^1] = 1.
        st["hot"][k] = 1.
        st.update(last=k,note=0.,pitch=h.pitch)
    j, who, wire, front = st["mould"]
    hot = st["hot"][who]
    frost = st["cold"][who]
    # Crossed lapels are suspended inside the ice. On the bridge the
    # suits stop dancing, leaving a single answering voice at the front.
    freeze = s.calm>3 or (s.togo<16 and s.drops>0)
    step = (who*3+n)%8
    lapel = wire*front*(step<3)*(.5+.46*drive)*(not freeze)*(1-live)
    ice = (~wire)*(step < 3+2*impulse)*(.26+.4*drive+.28*impulse)
    if freeze:
        ice = (~wire)*(.16+.25*frost)
    ice *= np.where(front,1.,.33)
    rgb[j] = (ice[:,None]*c["ice"]+lapel[:,None]*c["suit"]+
              (wire*frost*.64)[:,None]*c["chip"] + (hot*(.42+.78*wire))[:,None]*c["shout"])

    i,u,face,side,across,left,start,end,depth = st["edge"]
    # One shared stroke while the tray comes free. On the return the
    # opposite ends of the shaker move against each other. The springy
    # rebound takes the first quarter of the next stroke.
    theta = (n+min(1.,st["beat"]))*np.pi
    if act==2:
        theta *= 1.5
    rock = np.clip(1.4*np.cos(theta),-1,1)
    bounce = .16*np.sin(11*min(kick,.57))*np.exp(-2*kick)
    shift = f.knob["throw"]*live*(.45*rock+bounce)
    swap = left if paired else across
    if n//8%2:
        swap = ~swap
    if act==0 and n>=8:
        swap = swap ^ left
    stroke = np.where(swap,shift,-shift).astype(np.float32)
    meet = max(0.,1-1.36*clap)**2*drive
    loose = .79-.32*live
    # Two solid blocks, a dark cut and a bright bevel on the leading face.
    width = (.115+.096*bass+.061*impulse)*f.knob["ice size"]
    g1 = u-((stroke-loose)*(1-meet))
    g2 = u-(((-stroke if paired else stroke)+loose)*(1-meet))
    near = abs(g1)<abs(g2)
    offset = np.where(near,g1,g2)
    gap = abs(offset)
    owner = np.where(near,start,end)
    active = face | (side & ((u>0) | (impulse>.1))) | ((~side) & (n//8%2==1) & (live>.4) & (left==bool(n//4%2)))
    lit = depth*active
    if not impulse:
        lit *= (face | ~side | (left==bool(n//4%2)))
    body = (gap<width)*lit*(.55+.27*drive+.25*impulse)
    seam = (gap<.046+.035*bass)
    if act==2:
        body *= ~seam
    edge = (gap>width*.68) & (offset*st["flip"]>0)
    bevel = body*(edge | (seam & (meet>.35)))
    shell = (gap<width+.097*bass)*(gap>=width+.025)*lit*drive
    # Green coat embedded in the trailing half of the block.
    coat = (offset<-.028)*body*(1-.20*impulse)
    # Bass and kick shoot ice chips out of the feet. Hats catch only
    # the thin facets on the depth rails between the frozen suits.
    toe = abs(u+1-2.45*kick)
    if n//8%2:
        toe = abs(u-1+2.45*kick)
    spray = (toe<.175)*lit*drive*(~across | left)*(.42+.32*(gap>width))
    hat = max(0.,1-5*abs(f.audio.beat-.5))*min(1.,4*e.air)
    glint = side*(np.cos(27*u)>.42)*hat*drive*.65
    # Each singer stays inside their own block even when it breaks loose.
    # The snare sends a single pink fracture out from the collision point.
    crack = (abs(abs(u)-1.8*clap)<.12)*lit*drive*across
    voice = st["hot"][owner]
    call = ((gap<width+.105)*voice*lit*1.35+crack*.84)
    if st["note"]<1.4:
        pos = (1 if st["last"]>4 else -1)*(.83-min(1.6,1.55*st["note"]))
        call += (abs(u-pos)<.19+.18*h.level)*face*across*(left==(st["last"] in (1,5)))*np.exp(-st["note"]*.72)
    aqua = (body-coat*.92)*(1-.88*voice)*(1-.45*edge)
    for k in range(3):
        rgb[i,k] = (aqua*c["ice"][k] + shell*c["deep"][k]*.7 + coat*c["suit"][k]
                    + (.57*bevel+glint+spray)*c["chip"][k] + call*c["shout"][k])
    rgb *= s.light*(.25+.75*min(1.,s.togo/8))*min(1.,.22+3*f.energy)
