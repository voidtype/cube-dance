"""I Remember. Rain finds an old ghost sign on the brickwork. Syllables
restore cream serifs one stroke at a time. A green bottle shoulder swells
behind them and dries to rust. In the downpour a whole letter reappears.
The next storm strips it away to show the older sign, painted the other way."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "I Remember", "artist": "Culture Shock", "bpm": 174.0, "seconds": 331}
SWATCHES = {"rust": "#d34a14", "bottle": "#00bb48", "cream": "#ffedb6",
            "enamel": "#9bec32", "rain": "#b5ffed"}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # The four margins of the sign and the return around each end of the wall.
    wall = (z>.785) & (g.corner|g.post|(np.abs(x)<.82))
    i = np.flatnonzero(wall)
    post = g.post[i]
    u,v = x[i],y[i]
    left,top = u<0,v>0
    # A compositor's tray. Long stems, feet, and full-width cross strokes.
    parts = np.stack((post & left,post & ~left,~post & top,~post & ~top,
                      ~post & left & (u<-.42),~post & ~left & (u>.42)))
    # Cracks follow the mortar and flake off in small islands.
    axis = np.where(post,v,u)
    chips = cube.rng.random(97).astype(np.float32)[((axis+1)*46).astype(int)]
    brick = (np.abs(np.sin(axis*10.7+.8*np.sign(u+v)))>.48) & (chips>.36)
    dry = (.4+.6*chips)*brick
    weather = (.6+.4*chips)*(.7+.3*(g.grain[i]>.26))
    # Water runs in separate channels on each truss chord.
    j = np.flatnonzero(~wall & (g.post | np.isin(g.edge,[3,7,9,11])))
    run = np.where(g.post[j],1-y[j],np.where(y[j]>0, z[j], 2-z[j]))
    return dict(hero=Hero("voice",294,890),score=Score(),front=i,post=post,
                parts=parts,u=u,v=v,axis=axis,absx=np.abs(u),absy=np.abs(v),
                dry=dry,weather=weather,chip=chips,shadow=j,run=run,
                offset=g.lane[j].astype(np.float32),shaft=g.post[j],
                phase=g.lane[i].astype(np.float32),clock=0.,fall=0.,
                wet=np.zeros(i.size,np.float32),type=np.zeros(6,np.float32),
                mark=0,note=9.,kick=9.,snap=9.,start=0,hand=1,bass=0.)


def paint(rgb,colour,amount):
    for k in range(3):
        rgb[:,k] += colour[k]*amount


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(clock=0.,fall=0.,mark=0,note=9.,kick=9.,snap=9.,start=0,hand=1,bass=0.)
        st["wet"].fill(0)
        st["type"].fill(0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        st.update(start=e.beats,kick=0.,snap=0.,mark=0)
        st["wet"].fill(1.)
        st["type"].fill(0.)
    n = e.beats-st["start"]
    block = n//8%4
    older = s.drops>=2
    page = (s.scene+2*older)%4
    flood = min(1.,max(0.,(10-s.since)*.5))
    active = max(flood,s.drive)
    drive = active*min(1.,.18+s.opened/46+flood)
    alive = min(1.,3*f.energy)
    st["clock"] += dt
    st["fall"] += dt*(.26+.68*drive+.38*e.air)
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-6*dt))
    for key in ("kick","snap","note"):
        st[key] += dt
    if e.kick:
        st["kick"] = 0.
        st["hand"] *= -1
    if e.snap:
        st["snap"] = 0.
    i = st["front"]
    u,v,post = st["u"],st["v"],st["post"]
    a,b = st["absx"],st["absy"]
    surface = rgb[i]
    wet,parts = st["wet"],st["parts"]
    # A crooked curtain of rain. The wet film stays behind and evaporates.
    lean = (.33,-.46,.74,-.68)[page]*(1-2*(block%2))
    cut = v+lean*u+.32*st["phase"]+st["fall"]
    drip = cut-np.floor(cut)
    drop = drip < (.023+.084*drive+.058*e.air)
    wet *= np.exp(-dt*(.82-.46*drive))
    np.maximum(wet, drop*(.25+.75*drive),out=wet)
    # On a snare the wetting front scours a broad diagonal through the old layer.
    scratch = np.abs(v-.66*st["hand"]*u-1.65+2.27*st["snap"])
    if st["snap"]<1.7:
        np.maximum(wet,(scratch<.43)*drive,out=wet)
    # Rust comes up where the paper wears away.
    paint(surface,c["rust"],st["dry"]*(.64-.26*drive)*(1-wet))
    # The bottle label has a double rule and a bitten-out notch for the neck.
    shoulder = .33+.5*st["bass"]+.08*np.sin(st["clock"]*.77)
    outline = np.where(post, np.abs(v+.13), a)
    if page in (1,3):
        outline = 1-outline
    glass = (outline<shoulder)&(outline>.14)&(np.abs(outline-shoulder+.18)>.049)
    paint(surface,c["bottle"],glass*(.2+.86*wet)*(.6+.4*drive))
    paint(surface,c["enamel"],(np.abs(outline-shoulder)<.065)*wet*(.54+.44*drive))

    # The kick splashes up from the pavement, then curls onto the lintel.
    path = np.where(post,v+1,np.where(v<0,1-a,3-a))
    if block>=2:
        path = np.where(post,1-v,np.where(v>0,1-a,3-a))
    gap = path-1.9*st["kick"]+.19*st["hand"]*u
    splash = np.clip((.41-np.abs(gap))*8,0,1)
    paint(surface,c["bottle"], splash*drive)
    paint(surface,c["rain"], (np.abs(gap)<.085)*drive*.82)
    paint(surface,c["rain"], (scratch<.19)*drive*st["weather"])
    paint(surface,c["rain"],drop*(.17+.48*e.air)*active)

    # Rain runs from the parapet down the blind side and along the ground.
    j = st["shadow"]
    shadow = rgb[j]
    stripe = st["run"]+.47*st["offset"]-st["fall"]
    delta = stripe-np.floor(stripe)
    paint(shadow,c["bottle"], (delta<.12+.145*flood)*drive*.79)
    paint(shadow,c["rain"], (delta<.04+.05*e.air)*drive*.61)
    paint(shadow,c["enamel"], (np.abs(st["run"]-1.78*st["snap"])<.19)*drive*.71)
    shade = alive*s.light*min(1.,.18+.105*max(0.,s.togo))*(.75+.24*s.storm+.35*flood)
    rgb[j] = shadow*shade
    surface *= shade*(1-.23*h.shine)

    # Each syllable restores one segment. The previous paint survives, but
    # only where it is still wet. Each letter has its own stroke order.
    order = ((4,0,4,1,5,3),(2,0,3,4),(0,2,1,5),(1,3,5,2))[page]
    ink = st["type"]
    ink *= np.exp(-dt/(.84+1.31*drive))
    if h.note:
        ink *= .47
        st["note"] = 0.
        st["mark"] += 1
        part = order[st["mark"]%len(order)]
        if block%2:
            part ^= 1
        ink[part] = 1.
    if flood:
        letter = (0,4) if not older else (1,2,0)
        for part in letter:
            ink[part] = max(ink[part],flood*.8)
    printed = np.zeros_like(wet)
    for strength,mask in zip(ink,parts):
        if strength>.03:
            np.maximum(printed,mask*strength,out=printed)
    paint(surface,c["cream"],printed*st["weather"]*(.48+.69*wet+.42*h.level)*s.hero_light*alive)
    # A strip of the new poster peels away from each edge. The bare brick
    # between the curls keeps consecutive strokes distinct even in the rain.
    peel = .42*np.sin(1.57*st["clock"]+.8*block)
    cutout = np.abs(st["axis"]-np.where(post,peel,-peel)) < .22-.07*(1-drive)
    surface[cutout & (printed<.55)] = 0.
    if flood<.01:
        surface[(st["chip"]<.12)&(printed<.55)] = 0.
    rgb[i] = surface
