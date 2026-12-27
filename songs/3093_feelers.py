"""A snail feels its way along the sill. Two pearl eyes cautiously unfold,
one after the other. A singing note tilts one forward, a snare scares it
back into its stalk, leaving a line of blue dew. At the big bridge a second
snail peers down from the lintel. All four eyes meet, recoil and grow back
in apricot. When the drums recede only the wet footprints remain above."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Never Felt So", "artist": "Mitekiss", "bpm": 173.98, "seconds": 295}
SWATCHES = {"foot": "#b05634", "dew": "#00bdb6", "deep": "#00697f",
            "pearl": "#fff9d5", "apricot": "#ff7441"}
KNOBS = {"reach": Knob(1,.64,1.28), "crawl": Knob(1,.25,2.)}
PADS = {"startle": Pad("fire","dew"), "visitor": Pad("hold","apricot")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    p = np.flatnonzero(cube.posts & (z>0))
    edges = []
    for sign in (-1,1):
        i = np.flatnonzero((cube.rails|cube.corners)&(y*sign>0)&(z>.14))
        u = np.where(abs(x)<.76,x,np.sign(x)*(1.65-z))
        edges.append((i,u[i],abs(y[i])>.91,z[i]>.72,cube.diagonals[i]))
    trail = np.flatnonzero(cube.rails & (abs(x)>.76) & (z<.15) & (y<0))
    return dict(trail=trail,trackway=z[trail]+.17*np.sign(x[trail]),
                score=Score(),hero=Hero("voice",303,848),posts=p,
                y=y[p]/.77, right=x[p]>0, outer=abs(x[p])>.91, 
                edges=edges, grain=cube.rng.random(cube.n).astype(np.float32),
                pulse=9., snap=9., syllable=9., pitch=.5, singer=0, retreat=np.full(4,20.),
                height=np.array([.34,.79,.8,1.2]), wet=np.zeros(4), meet=999.,
                duet=0., middle=False, clock=0., crawl=0., start=0, low=0., turn=0)


def colour(rgb,i,tone,amount):
    j = np.flatnonzero(amount>.01)
    rgb[i[j]] += amount[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(pulse=9.,snap=9.,syllable=9.,meet=999.,duet=0.,middle=False,
                 start=0,low=0.,turn=0,hero=Hero("voice",303,848))
        v["retreat"].fill(20.)
        v["wet"].fill(0.)
        v["height"][:] = (.34,.79,.8,1.2)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    # This arrangement has no marked chorus. Only the bridges touching
    # verse four belong to the big drum break. The last bridge is quiet.
    track = f.track
    part = track.phrase if track else None
    nxt = track.next_phrase if part else None
    name = part.name if part else ""
    def heavy(p,q):
        return bool(p and (p.name=="Verse 4" or (p.kind=="bridge" and q and q.name=="Verse 4")))
    together = heavy(part,nxt) if part else (s.storm>.5 or (s.drive>.78 and s.opened>48))
    togo = 99.
    if name=="Verse 3" and nxt and nxt.kind=="bridge" and track.next_phrase_in is not None:
        togo = track.next_phrase_in/s.span
    v["meet"] += b
    if (together and not v["middle"] and (e.beat or e.kick or h.note) and f.energy>.08) or s.drop:
        v.update(meet=0.,start=e.beats,middle=True)
    if not together:
        v["middle"] = False
    age = v["meet"]
    n = e.beats-v["start"]
    swap,echo,act = n//8%2,n//16%2,n//32%4
    opening = max(0.,min(1.,(12-age)/4))
    goal = max(float(v["middle"] or f.pad["visitor"].held),opening)
    v["duet"] += (goal-v["duet"])*(1-np.exp(-b/(.14 if goal else 5)))
    duet = v["duet"]
    # Give the quieter bookends room to breathe, even on a steady beat.
    quiet = name in ("Verse 5","Verse 6","Outro","Intro") or (name=="Bridge" and not together)
    go = max(opening, s.drive*(.52 if quiet else 1.),duet*.73)
    v["clock"] += b*(0 if f.freeze else 1)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    low = v["low"]
    v["crawl"] += (0 if f.freeze else -1 if f.reverse else 1)*b*(.057+.19*low)*f.knob["crawl"]
    v["syllable"] += b
    if h.note or (h.on and v["syllable"]>.35 and abs(h.pitch-v["pitch"])>.19):
        v.update(singer=(v["singer"]+1)%(4 if duet>.5 else 2),pitch=h.pitch,syllable=0.)
    song = max(.70*h.level,np.exp(-v["syllable"]/.54))
    v["pulse"] = 0. if e.kick else v["pulse"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    k,t = v["pulse"],v["snap"]
    v["retreat"] += b
    v["wet"] *= np.exp(-b/4)
    if e.snap and age>5:
        v["turn"] += 1
        j = (v["turn"]+swap)%(4 if duet>.5 else 2)
        if v["retreat"][j]>3.4:
            v["retreat"][j] = 0.
            v["wet"][j] = 1.
    if f.pad["startle"].pressed:
        v["retreat"].fill(0.)
        v["wet"].fill(1.)
    # Touch, recoil, then a much slower unrolling. Each eye has its own
    # breathing cycle. They fall into unison for the first embrace.
    probe = np.arange(4)
    wave = np.sin(v["clock"]*np.array([.44,.33,.57,.26])+probe*1.87)
    active = (probe==v["singer"])
    reach = (1.04+.33*wave+.27*low+.35*song*active)*f.knob["reach"]
    if duet>.04:
        lean = (.24+.19*echo)*np.sin(.45*v["clock"]+probe%2*(np.pi if act!=2 else 0))
        reach += (1+lean*np.array([1,1,-1,-1])-reach)*duet
    extend = np.clip((v["retreat"]-.42)/2.7,0,1)
    reach = .12+(np.clip(reach,.2,1.88)-.12)*extend
    if age<5:
        reach[:] = 1.0 if age<.58 else .09+1.54*min(1.,max(0.,(age-1.15)/3.1))
    v["height"] += (reach-v["height"])*(1-np.exp(-b/np.where(reach<v["height"],.12,.36)))
    p,y,outer = v["posts"],v["y"],v["outer"]
    side = v["right"].astype(int)
    for other in (0,1):
        if other and duet<.025:
            continue
        idx = 2*other+side
        u = 1-y if other else 1+y
        height = v["height"][idx]
        rod = outer!=bool(other)
        power = duet if other else 1.
        behind = height-u
        stalk = (behind>.13)&rod
        brave = v["wet"][idx]
        warm = duet*np.clip(1.6-(behind-.54*(age%4)),0,1)
        colour(rgb,p,c["foot"], stalk*power*(.60+.27*go)*(1-.86*warm))
        colour(rgb,p,c["apricot"], stalk*power*warm*(.83+.17*opening))
        colour(rgb,p,c["dew"], (behind<-.21)*(behind>-.83)*rod*brave*power*(.21+.38*go))
        # A kick squeezes both feet. A pressure wave runs up every stalk.
        bump = abs(u-1.86*k)
        colour(rgb,p,c["dew"], (bump<.22)*max(0.,1-k)*go*power*(1-.84*duet))
        colour(rgb,p,c["apricot"], (bump<.26)*max(0.,1-k)*duet*power*rod*.85)
        # The singing eye swells and its neighbour stays small.
        voice = active[idx]*song
        tip = abs(behind)
        pearl = np.clip((.118+.16*voice+.06*opening-tip)*30,0,1)
        colour(rgb,p,c["pearl"], pearl*power*(.75+.31*voice)*np.where(rod,1.,1-.96*duet))
    # A soft rolling sole creeps out onto the side rails. The clap knocks
    # loose a pair of dew drops that slide from the corners and collide.
    for other,(i,x,rim,near,lace) in enumerate(v["edges"]):
        pos = .55*np.sin(v["crawl"]+np.pi*other)
        slide = x-pos
        r = abs(x)
        scale = np.where(near,1.,.38)
        body = abs(slide)<.41+.39*low+.16*e.thump
        sole = np.sin(slide*9.2-v["crawl"]*3)
        contact = body*(~lace)*scale*(.56+.31*low)*np.where(rim,1.,.14 if other else .33)
        if other:
            colour(rgb,i,c["apricot"], contact*duet)
        else:
            colour(rgb,i,c["foot"], contact)
        dew = (sole>.54)*(r<1.34)*(rim|lace)
        colour(rgb,i,c["dew"], dew*scale*(.26+.51*low)*(.54+.46*go))
        gap = abs(r-.96+1.1*t)
        splash = (gap<.164)*max(0.,1-t)*(.2+.57*go)
        colour(rgb,i,c["dew"], splash)
        colour(rgb,i,c["pearl"], splash*(gap<.054)*.57)
        if opening:
            warmth = abs(r-(age%4)*.52)
            colour(rgb,i,c["apricot"], (warmth<.41)*scale*opening)
        # The top rail remembers the visitor as isolated drops of dew.
        if other:
            sparkle = (v["grain"][i]>.96)*(.5+.5*np.sin(6*x+v["clock"]))
            colour(rgb,i,c["pearl"], sparkle*(.26+e.air)*scale)
            colour(rgb,i,c["deep"], (r<.68)*(sole<-.46)*(.29+.47*low)*~rim*go)
    # With the visitor gone a wet track is left behind on the two
    # lower rails. Separate patches catch the light as the foot slides.
    if duet<.93:
        q = v["trackway"]
        ripple = np.sin(9*q+2*v["crawl"])
        film = np.clip((ripple+.28)*4,0,1)*(1-duet)
        colour(rgb,v["trail"],c["deep"],film*(.56+.35*low))
        colour(rgb,v["trail"],c["dew"],film*(ripple>.9)*(.24+.25*song))
    rgb *= (.24+.76*min(1.,max(0.,togo/8)))*s.light*min(1.,.31+3*f.energy)
