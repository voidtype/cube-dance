"""Marsh gas. The ballad coaxes silver bubbles up out of the peat, each leaving
a blue tongue of fire. Under the duckweed a pair of eyes keeps looking away.
On the chorus two immense weed-covered shoulders stand up, streaming moss.
Later the eyes climb to the roof, the gas catches in the hair, and in the last
chorus the bog looks back out of the top corners before sinking into the mud."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01-white_noise-ballad_of_the_swamp_thing (2)", "artist": "", "bpm": 120.0, "seconds": 223}
SWATCHES = {"reed": "#669610", "moss": "#b9eb28", "gas": "#0979ff",
            "film": "#a3efff", "eye": "#ffb829"}
KNOBS = {"buoyancy": Knob(1., .4, 2.), "moss": Knob(1., .35, 1.45)}
PADS = {"bubble": Pad("fire","film"), "peek": Pad("hold","eye")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    p = np.flatnonzero(cube.posts | cube.corners)
    r = np.flatnonzero(cube.rails)
    u = np.where(abs(x[r])<abs(z[r]),x[r],z[r])
    # A bubble touches the inside of a post, then rolls round its corner.
    arcs = []
    for side in (-1,1):
        q = np.flatnonzero((x*side>.52)&(z>.56))
        arcs.append((q,y[q],(x[q]-.865*side)**2+(z[q]-.89)**2,g.grain[q]))
    return dict(score=Score(), hero=Hero("voice",315,535), p=p, r=r, y=y[p], side=np.sign(x[p]),
                front=z[p]>0, lane=g.lane[p].astype(np.float32), fleck=g.grain[p],
                grain=g.grain[r], top=y[r]>0, near=z[r]>.76, u=u, ripple=np.hypot(x[r],z[r]-.92),
                crosses=np.flatnonzero(cube.diagonals & cube.top),
                arcs=arcs, clock=0., kick=9., snap=9., song=9., sidekick=0, last=0, air=[],
                chin=-.72, pitch=.5, breath=0., bass=0., stage=0, start=0, stare=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",315,535), clock=0., kick=9., snap=9., song=9., sidekick=0,
                 last=0, air=[], chin=-.72, pitch=.5, breath=0., bass=0., stage=0, start=0, stare=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    t = v["clock"]
    if s.drop:
        v.update(stage=s.drops, start=e.beats, chin=.28, stare=1.)
        if f.track and f.track.phrase:
            v["stage"] = max(1,sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                             for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.25*s.span))
    n = e.beats-v["start"]
    stage = v["stage"]
    rise = max(0.,min(1.,(13-s.since)/5))
    go = max(s.drive,rise)
    hush = max(0.,min(1.,s.togo/8))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["sidekick"] ^= 1
    v["song"] += b
    v["breath"] += b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.22))
    low = v["bass"]
    # A syllable starts a new bubble or fattens the one still in the mud.
    say = h.note or (h.on and abs(v["pitch"]-h.pitch)>.15 and v["song"]>.28)
    if say:
        v.update(song=0., pitch=h.pitch)
    if s.drop:
        v["air"] = [[0,.63,.38],[1,.63,.38]]
    elif f.pad["bubble"].pressed or (say and v["breath"]>.73) or (e.kick and v["breath"]>3):
        v["last"] ^= 1
        v["air"] = v["air"][-3:]+[[v["last"],0.,.21+.13*v["pitch"]]]
        v["breath"] = 0.
    elif say and v["air"]:
        v["air"][-1][2] = min(.39,v["air"][-1][2]+.07)
    voice = max(np.exp(-v["song"]/.56),h.level)
    v["stare"] = max(float(f.pad["peek"].held),rise,v["stare"]*np.exp(-b/2))
    stare = v["stare"]
    # The eyes emerge a little further for every breath. A full chorus
    # leaves them peering over the upper rail, then they slip under again.
    high = -.65+.52*low+.24*voice+.15*np.sin(.49*t)+.17*(n//8%2)
    target = high*(1-stare)+stare*(.87 if stage%2==0 else .62)
    v["chin"] += (target-v["chin"])*(1-np.exp(-b/(.41 if stare>.5 else 1.3)))
    p = v["p"]
    y,side,lane = v["y"],v["side"],v["lane"]
    lean = .14*np.sin(.63*t)*side*(1-.63*stare)
    chin = v["chin"]+lean
    strand = .22*np.sin(41*lane+side+.66*t)+.1*np.sin(23*y-2*t+lane*9)
    length = (.35+.32*low+.43*stare)*f.knob["moss"]
    d = chin-y
    weed = np.clip((length+strand-d)*15,0,1)*(d>.09)
    comb = .33+.67*(np.sin(13*y+24*lane+2.2*t)>.23)
    skin = (.4+.6*v["fleck"])*comb
    # Kick knocks the bog up the legs. The clap strikes a blue match in the reeds.
    k = v["kick"]
    splash = np.clip(1.6-abs(y+.92-k*1.87+strand*.41)*6,0,1)*max(0.,1-k*.91)
    hit = v["snap"]
    lit = ((side>0)==bool(v["sidekick"])) | (stare>.6)
    spark = np.clip(1.4-abs(d-.6+hit*1.85+.6*strand)*5,0,1)*max(0.,1-hit)*lit
    depth = np.where(v["front"],1.,.07+.13*go+.21*rise).astype(np.float32)
    depth[~v["front"] & ((side>0)==bool(n//8%2))] *= .13
    body = weed*skin*(.63+.45*go+.3*rise)*depth
    shoulder = np.clip(1.25-abs(d-.25-.23*strand)*6,0,1)*depth
    tips = shoulder*(.41+.52*low+.28*stare)+splash*depth*go
    blue = spark*depth*(.33+.8*go)
    dim = s.light*(.26+.74*hush)

    # Rafts of duckweed. The lowest string bows in the bass, open water
    # between the mats shows a reflection of the last bubble.
    r = v["r"]
    u,top,near = v["u"],v["top"],v["near"]
    water = np.sin(6.2*u+np.sin(3*u+.43*t)+.68*t)+.51*np.sin(14*u-.31*t)
    mat = (water>.14-.24*low)*(.44+.56*v["grain"])
    wave = np.clip(1.4-abs(v["ripple"]-k*2.8)*4.8,0,1)*max(0.,1-.8*k)
    level = np.where(near,1.,.15+.37*go).astype(np.float32)
    pool = mat*level*(.67+.36*low)*(~top)
    gleam = wave*level*(~top)*(.32+.62*go)
    # Blue flame crawls across the hair in later choruses.
    crown = np.clip((water+.29)*2,0,1)*top*level*max(.29*go*e.air,stare)
    flame = crown*(.41+.59*v["grain"])*(.65+.42*(stage>=3))
    if stage>=4:
        flame *= .4+.6*(np.sin(9*u-2*t)>.12)


    # The gaze has dark pupils. When the monster stands, two more eyes open overhead.
    watch = abs(d)
    open_ = .058+.048*voice+.065*stare
    eye = (watch<open_)*(watch>.021)*depth*(.48+.42*voice+.19*stare)
    eye *= s.hero_light
    for j in range(3):
        rgb[p,j] = (c["reed"][j]*body+c["moss"][j]*tips+c["gas"][j]*blue)*dim+c["eye"][j]*eye
    shade, gaze = dim, 0.
    if stare>.03:
        gap = abs(abs(u+.1*np.sin(1.8*t))-.36)
        stare_at = top*near*(gap<.16)*(gap>.046)*stare
        shade = ((1-.97*stare*(gap<.23)*top)*dim).astype(np.float32)
        gaze = (stare_at*s.hero_light).astype(np.float32)
    for j in range(3):
        rgb[r,j] = (c["reed"][j]*pool+c["moss"][j]*gleam+c["gas"][j]*flame)*shade+c["eye"][j]*gaze

    # Hollow film, a tiny reflection, then a ragged blue flame at the burst point.
    for bubble in v["air"]:
        which,a,size = bubble
        bubble[1] += b*(.26+.13*go)*f.knob["buoyancy"]
        j,yy,rad,grain = v["arcs"][which]
        height = -.96+1.69*min(1.,a)**1.49
        if a<1:
            radius = size*(.64+.43*min(1.,a*3))+.04*np.sin(14*a)
            dist = np.sqrt((yy-height)**2+rad)
            shell = np.clip(1.38-abs(dist-radius)*16,0,1)
            shine = shell*(.10+.58*(yy>height)+.17*voice)
            for channel in range(3):
                rgb[j,channel] += (c["gas"][channel]*shell+c["film"][channel]*shine)*s.hero_light
        else:
            gap = yy-.49-.41*(a-1)
            burn = np.clip((.38-abs(gap)+.27*(grain-.5))*5,0,1)*max(0.,1-(a-1)*1.7)
            for channel in range(3):
                rgb[j,channel] += c["gas"][channel]*burn*s.hero_light
    v["air"] = [q for q in v["air"] if q[1]<1.6]
    if stage>=4 and rise>.02:
        # Deep-set amber crosses behind the two blue arcs of fire.
        corners = v["crosses"]
        rgb[corners] = rgb[corners]*(1-.87*rise)+c["eye"]*rise
    rgb *= min(1.,.13+3*f.energy)
