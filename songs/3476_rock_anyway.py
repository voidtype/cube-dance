"""Two fists pump one, two, three. Blue keeps throwing scissors across the
front and chipping them on the same red rock. Each synth stab opens the jaws.
In the break a sheet unfolds over the roof. At the drop the stone comes up
through it, battering down on the kicks while the torn corners flap on claps.
Next contest both players throw rock and the fragments fly in opposite directions.
"""
import numpy as np
from cube_dance.songkit import Place, Hero, Score

API = 1
SONG = {"title": "03-ferry_corsten-rock_your_body_rock_(space_motion_extended_remix)", "artist": "", "bpm": 126.0, "seconds": 396}
SWATCHES = {"clay": "#f13912", "fault": "#ff9252", "shale": "#90150a", "ice": "#2bb7ff",
            "edge": "#aff1ff", "paper": "#fff8ec", "fold": "#506fa4"}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    # Path distance along the front and round its two bends, with the first
    # stretch of each return included so the fists have thickness.
    cross = cube.rails & (abs(x)<.77)
    side = cube.rails & ~cross
    face = (z>.765) | (side & (z>.24))
    reach = np.where(side,.77-z,np.where(cross,.77-abs(x),0.))
    red = face & (x<0)
    blue = face & ~red
    fists = []
    for mask in (red,blue):
        fists.append((np.flatnonzero(mask),np.clip(y[mask],-.78,.78),reach[mask],
                      .06*np.sin(38*x[mask]+13*y[mask]+26*z[mask]),cube.diagonals[mask]))
    jaws = cross & (z>0)
    roof = (g.corner | cube.rails) & (y>.74)
    sidepos = (.77-z[side])/1.54
    lace = g.corner & (z>0)
    back = g.post & (z<0)
    return dict(score=Score(), lead=Hero("lead",320,756), fists=fists, jaws=np.flatnonzero(jaws),
                reach=(.77-x[jaws])/1.54, top=y[jaws]>0, outer=abs(y[jaws])>.88,
                roof=np.flatnonzero(roof), sheet=x[roof]*.67+z[roof]*.33,
                crease=x[roof]*7.5+z[roof]*4.3, silk=cube.diagonals[roof],
                side=np.flatnonzero(side), sidepos=sidepos, right=x[side]>0, up=y[side]>0,
                lace=np.flatnonzero(lace), xbar=cube.diagonals[lace], high=y[lace]>0,
                winner=x[lace]<0, back=np.flatnonzero(back), yy=y[back], sign=np.sign(x[back]),
                kick=9., cut=9., clap=9., arm=0., count=0, clock=0., low=0., prior=0,
                snaps=0, paper=0., pitch=.45, grip=0.)


def draw(rgb, ix, col, value):
    on = np.flatnonzero(value > .004)
    dest, val = ix[on],value[on].astype(np.float32)
    for ch in range(3):
        rgb[dest,ch] += col[ch]*val


def render(f,rgb):
    a,c = f.state,f.colour
    h = a["lead"]
    s = a["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if f.discontinuity:
        a.update(kick=9., clap=9., cut=9., count=0, low=0., paper=0., grip=0., prior=0, arm=0.)
        if f.track and f.track.elapsed is not None:
            a["prior"] = sum(p.kind=="chorus" and q.kind!="chorus" and q.time<=f.track.elapsed
                             for p,q in zip(f.track.phrases,f.track.phrases[1:]))
    if s.drop:
        a.update(count=0,kick=0.,clap=0.,paper=0.)
    elif e.beat:
        a["count"] += 1
    a["clock"] += dt
    a["kick"] = 0. if e.kick else a["kick"]+dt
    a["clap"] = 0. if e.snap else a["clap"]+dt
    if e.snap:
        a["snaps"] += 1
    a["cut"] += dt
    if h.note:
        a["pitch"] = h.pitch
        a["cut"] = 0.
    n,t,k,j = a["count"],a["clock"],a["kick"],a["clap"]
    block,game = n//8%4,n//32%4
    second = a["prior"]+s.drops >= 2
    blow = min(1.,max(0.,(12-s.since)/4))
    go = max(blow,s.drive)
    # The final build still has a pulse. Let it shake the sheet instead
    # of starting another contest when the low end comes back briefly.
    fold = min(1.,max(0.,(18-s.togo)/4)) if s.since>18 else 0.
    if f.track and f.track.phrase and f.track.phrase.kind == "down" and s.drive < .5:
        fold = 1.
    go *= 1.-fold
    live = min(1.,3.6*f.energy)
    a["low"] += (e.rumble-a["low"])*(1.-np.exp(-dt/.14))
    bass = a["low"]
    a["grip"] += (go-a["grip"])*(1-np.exp(-dt/.45))
    stone = max(blow, a["grip"])
    sharp = np.exp(-a["cut"]/.43)
    throwing = n%4 == 3 or (block%2 and n%4 == 1)
    broken = s.drops and (s.storm>.57 or game==3)
    # One elastic wind-up for every kick, with the contact at its beginning.
    # The last throw hangs at the crossbar for the scissors.
    rebound = 4*min(1.,k)*(1-min(1.,k))
    y = -.755 + (1.05+.26*bass+.17*blow)*rebound
    if s.since < 1.6:
        y = -.78+1.66*np.sin(np.pi*s.since/1.6)
    elif throwing and not broken:
        y = .73-.22*min(1.,k)
    elif k>1:
        y = -.755+.92*min(1.,k-1)
    y = stone*y+(1-stone)*(-.35+.23*np.sin(t*.75))
    for index,(ix,axis,reach,chips,diagonal) in enumerate(a["fists"]):
        rival = index==1
        mirror = rival and (block>=2 or second or game==1)
        centre = -y if mirror else y
        if rival and throwing and not broken:
            centre = .71
        size = .205+.17*stone+.095*bass+.11*blow
        if broken and not rival:
            size += .13
        if rival and not second:
            size *= .86
        dist = abs(axis-centre)+reach+chips
        d = size-dist
        paint = np.clip(29*d+.5,0,1)
        if broken:
            fault = abs(axis-centre+2.1*chips+.06*np.sin(t*6.28))
            paint *= np.where(fault<.062,.08,1.)
        vein = (np.abs(d-.07)<.047) | (diagonal & (d>0))
        warm = not rival or (second and broken)
        draw(rgb,ix,c["clay" if warm else "ice"],paint*(.48+.50*stone+.17*blow))
        draw(rgb,ix,c["fault" if warm else "edge"],vein*(.38+.4*e.thump+.17*blow))

    # The bass line propels two red counterweights. The snap flicks a paper
    # corner towards the audience, followed by the torn section behind it.
    sign = a["sign"] if game%2 else 1.
    chunk = np.abs(a["yy"]-sign*(1.19*bass-.59)) < .17+.16*bass
    draw(rgb,a["back"],c["clay"],chunk*go*(.53+.36*bass))
    z = a["sidepos"]
    fly = abs(z-(.83-1.47*j)) < .2+.09*blow
    pair = (a["right"]==a["up"]) == bool(a["snaps"]%2)
    draw(rgb,a["side"],c["paper"],fly*(.35+.58*pair)*go)
    slab = (z < .12+.42*bass) & (a["up"]==bool(block%2))
    draw(rgb,a["side"],c["shale"],slab*go)
    cross = a["xbar"] & (a["high"] == bool((n+block)%2))
    hat = max(0.,1.-abs(f.audio.beat-.53)*5)*e.air
    draw(rgb,a["lace"],c["edge"],cross*hat*go)
    if broken:
        torn = a["xbar"] | (a["high"] != a["winner"])
        draw(rgb,a["lace"],c["paper"],torn*go*(.20+.46*np.exp(-j/.42)+.18*blow))

    # The two blades have a shared hinge. Their tips follow different
    # strokes and shatter into short teeth against the stone.
    extension = .17+.47*a["pitch"]+.33*sharp
    if throwing:
        extension = max(extension,1.-.33*min(1.,k))
    a["arm"] += (extension-a["arm"])*(1.-np.exp(-dt/.09))
    reach = a["reach"]
    if second and broken:
        reach = 2*np.minimum(reach,1-reach)
    gap = a["arm"] - reach - np.where(a["top"],0.,.19*(1.-sharp))
    tooth = (np.sin(reach*42+6*min(1.,k)) > .18)
    blade = (gap>0) & ((gap<.40+.23*blow) | (throwing & tooth))
    spine = a["outer"] == (a["top"] if game<2 else ~a["top"])
    # The pause is a single plane spreading from the blue player's hand.
    a["paper"] += ((1.-go)-a["paper"])*(1-np.exp(-dt/(3. if go<.4 else .35)))
    paper = max(fold,a["paper"])
    if paper>.02:
        crease = np.sin(a["crease"]+t*1.55+.42*np.sin(t*5))
        across = a["sheet"] + paper*2.2 - 1.
        # A hard fold runs back and forth in time with the remaining drum.
        foldline = abs(a["sheet"]-.76*np.sin(t*1.57))
        draw(rgb,a["roof"],c["paper"],(foldline<.21+.09*e.thump)*paper)
        draw(rgb,a["roof"],c["fold"],(across>0)*paper*(.42+.34*(crease>0)))
        draw(rgb,a["roof"],c["paper"],((abs(across)<.16)|((crease>.07)&(across>0)&~a["silk"]))*paper*.7)
    if blow:
        tear = np.abs(a["sheet"]-.37*np.sin(3.14*s.since)) < .40
        draw(rgb,a["roof"],c["fault"],tear*blow*.82)
    fade = min(1.,s.togo/8) if s.since>12 else 1.
    rgb *= s.light*(.22+.78*fade)*(1.+.23*blow-.2*sharp)
    draw(rgb,a["jaws"],c["ice"],blade*go*fade*(.52+.44*spine)*(.67+.4*h.level))
    draw(rgb,a["jaws"],c["edge"],(abs(gap)<.084)*(.37+.75*sharp)*(1.-fold))
    rgb *= live*s.hero_light
