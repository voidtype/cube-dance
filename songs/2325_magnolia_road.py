"""Magnolias flower on bare branches above a charcoal road. Each clear
pluck splits a furry bud into a cream cup with a wine stain at its foot.
A passing car bows the entire avenue and strips off a shower of petals.
On its return the car sweeps the fallen petals back up into the trees."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Magnolia Road", "artist": "HolyU", "bpm": 120.0, "seconds": 304}
SWATCHES = {"bark":"#695669", "bud":"#a6928d", "wine":"#d20b45",
            "petal":"#ff8791", "cream":"#fff2ca", "lamp":"#ffb340"}
KNOBS = {"bloom":Knob(1,.5,1.45), "breeze":Knob(1,.3,2.2)}
PADS = {"petals":Pad("fire","petal"), "updraft":Pad("hold","cream")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    lane = np.zeros(cube.n, np.float32)
    for r in cube.runs:
        lane[r] = cube.rng.random()
    # Four trees. Each crown forks into the two adjacent roof beams.
    crown = np.flatnonzero((y>.20)&((y>.72)|cube.posts))
    post = np.flatnonzero(cube.posts)
    road = np.flatnonzero((~cube.posts)&(y<0)&(z>-.38))
    side = (x>0).astype(int)+2*(z<0)
    reach = np.maximum(1-abs(x),np.maximum(1-abs(z),1-y))
    branch = np.where(cube.posts,0,np.where(abs(x)<abs(z),1,2))
    site = side+4*branch
    return dict(score=Score(), hero=Hero("lead",340,785),
                crown=(crown, reach[crown], site[crown], lane[crown], x[crown], z[crown],
                       cube.rng.random(len(crown)), cube.diagonals[crown]),
                trunks=(post, y[post], z[post], side[post], lane[post]),
                road=(road,x[road],z[road],lane[road],cube.diagonals[road]),
                bloom=np.zeros(12), touch=np.zeros(12), time=0., count=0, age=8.,
                last=.5, gust=99., kick=5., clap=5., start=0, turn=0, bass=0., drift=0.)


def lay(rgb,i,colour,light):
    a = np.flatnonzero(light>.012)
    rgb[i[a]] += light[a,None]*colour


def render(f,rgb):
    v,c = f.state, f.colour
    if f.discontinuity:
        v["touch"].fill(0)
        v["bloom"].fill(0)
        v.update(count=0, age=8., gust=99., kick=5., clap=5., start=0, turn=0, bass=0., hero=Hero("lead",340,785))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    t = v["time"]
    if s.drop:
        v.update(start=e.beats,turn=s.drops,gust=0.)
        if f.track and f.track.phrase:
            ph = f.track.phrases
            v["turn"] = max(s.drops,sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                            for j,p in enumerate(ph) if p.time <= (f.track.elapsed or 0)+.16))
        v["bloom"][:] = 1
    n = e.beats-v["start"]
    swap = n//8%2
    act = (s.scene+v["turn"])%4
    rush = min(1.,max(0.,(14-s.since)/5))
    growth = 1. if v["turn"] else min(1.,.09+s.opened/45)
    go = max(s.drive*growth,rush)
    back = v["turn"]>=2
    windy = max(rush,go*s.storm)
    v["gust"] = 0. if f.pad["petals"].pressed else v["gust"]+b
    shower = min(1.,max(0.,(10-v["gust"])/3))
    wind = max(windy,shower)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    k,clap = v["kick"],v["clap"]
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-b/.15))
    bass = v["bass"]
    v["age"] += b
    v["touch"] *= np.exp(-b/.68)
    v["bloom"] *= np.exp(-b/(5+9*go))
    # Each attack chooses the near or the far fork by pitch. The note
    # opens a single cup in front, then its smaller echo across the road.
    if h.note or (h.on and v["age"]>.42 and abs(h.pitch-v["last"])>.21):
        v.update(age=0.,last=h.pitch,count=v["count"]+1)
        tree = (v["count"]+swap)%2
        fork = 4 if h.pitch>.34 else 0
        if v["count"]%4==0:
            fork = 8
        a = tree+fork
        v["touch"][a],v["bloom"][a] = 1.,1.
        v["bloom"][a^3] = .82*go
        if windy>.5:
            v["touch"][a^1] = .7
    v["drift"] += b*(.095+.17*go+.25*wind+.1*bass)*f.knob["breeze"]
    flow = v["drift"]
    wave = np.exp(-clap/.48)
    bow = np.sin(1.55*min(4.,v["gust"]))*np.exp(-v["gust"]*.42)
    lean = .25*bow*(-1 if back else 1) + .05*np.sin(flow*2)
    # Dark crooked boughs and silvery hairs on the unopened buds.
    i,r,site,lane,x,z,fuzz,cross = v["crown"]
    near = np.where(z>.55,1.,.45)
    active = (site%4<2) | (rush>.1) | ((site%2==swap)&(go>.25)) | (v["bloom"][site]>.48)
    opened = np.maximum(v["bloom"][site], .18+.37*go+.4*rush)
    touch = v["touch"][site]
    axis = site//4
    # The canopy sheds from the back towards the audience. A fresh
    # branch takes over every eight beats as the flowers return.
    bare = (v["gust"]>.42+.47*z)&(v["gust"]<3.8+axis+z)
    active &= (((axis==(swap+act)%3)|(v["bloom"][site]>.46)|(rush>.3)|
               ((go>.55)&(axis!=((act+swap+1)%3)))) & (~bare)) | (touch>.36)
    off = r+lean*np.sign(x)+.033*np.sin(7*r+3*flow+site)
    sprig = (off<.47)&((lane<.16)|cross)&active
    lay(rgb,i,c["bark"],sprig*near*(.54+.36*bass))
    base = .235+.087*(site%2)+.08*(axis==1)+.075*np.sin(site*4.3)
    # A hollow cup, drawn in profile. The outside strips reach higher,
    # with a fine cream rim that opens away from the burgundy throat.
    depth = (.098+.22*opened+.08*touch+.065*bass)*f.knob["bloom"]
    u = (off-base)/depth
    cup = (u>-.24)&(u<.7+.4*lane)&active
    bud = (abs(off-base)<.075)&(fuzz>.26)
    lip = (.64+.44*lane)-u
    lay(rgb,i,c["bud"],bud*active*(1-opened)*near*.74)
    lay(rgb,i,c["wine"],cup*(u<.48)*near*(.38+.62*opened))
    lay(rgb,i,c["petal"],cup*(u>=.48)*(lip>.19)*opened*near*(.62+.34*wind))
    lay(rgb,i,c["cream"],cup*(lip<.19)*opened*near*(.72+.28*wind))
    # The snare shakes a petal off each bough and along the roof.
    rip = abs(off-.18-1.18*clap)
    lay(rgb,i,c["petal"],(rip<.102)*near*wave*(.34+.88*go))
    lay(rgb,i,c["wine"],cross*active*near*(.23+.64*bass)*go)
    # Long falling petals roll from pink to ivory as they turn edge-on.
    j,y,deep,tree,lane = v["trunks"]
    facing = np.where(deep>0,1.,.54*max(go,wind)*(tree%2==swap))
    rise = (back and (rush or act==0)) or f.pad["updraft"].held
    sign = -1 if rise else 1
    phase = flow+(.42*tree+.21*swap)*(1-shower)+.09*np.sin(3*flow+tree)
    w = (.68+.28*(act in (1,3)))*y*sign+phase
    delta = w-np.rint(w)
    turn = np.sin(3.7*flow+np.rint(w)*2+lane*2)
    flap = abs(delta+.053*turn)
    width = (.068+.038*go+.102*wind)*(.8+.32*turn)
    fall = max(wind,.06+.54*go+.19*wave)
    lay(rgb,j,c["petal"],(flap<width)*facing*fall)
    lay(rgb,j,c["cream"],(flap<width*.61)*(turn>-.15)*facing*fall)
    lay(rgb,j,c["bark"],(lane<.17)*(y<.18)*facing*(.38+.38*go))
    # Kick sends the suspension of the car down then up, caught in
    # the trunks. The two headlights sweep out from under the canopy.
    hop = abs(y+.91-1.68*k)
    lay(rgb,j,c["wine"],(hop<.18)*max(0.,1-k*.88)*go*facing)
    j,xr,zr,lane,lace = v["road"]
    front = np.where(zr>.55,1.,.46)
    pool = abs(xr-.16*np.sin(flow+zr*6))
    line = np.where(abs(xr)<abs(zr),xr,zr)
    leaves = abs(np.sin(8*line+lane*2+np.sin(flow*2)))
    lay(rgb,j,c["wine"],(leaves<.13+.26*bass)*front*(.26+.62*go))
    lay(rgb,j,c["petal"],(leaves<.16)*front*wind*.72)
    lamp = abs(pool-(.24+.54*min(1.,k*1.5)))
    lay(rgb,j,c["lamp"],(lamp<.155)*front*max(0.,1-k)*go)
    if rush:
        sweep = zr*(-1 if back else 1)+1.18-1.37*s.since
        lay(rgb,j,c["cream"],((abs(sweep)<.48)|((pool<.62)&(lane>.62)))*rush*.94)
        lay(rgb,j,c["lamp"],lace*(zr>0)*rush*.85)
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/9)))
    lay(rgb,i,c["cream"],cup*touch*near*s.hero_light*1.26)
    rgb *= min(1.,.16+f.energy*2.8)*(.65+.25*growth+.10*rush)
