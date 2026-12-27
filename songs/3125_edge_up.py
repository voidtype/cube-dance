"""A Saturday fade. A blue clipper rides up a front post a little higher
with every pass. The voice flicks its silver teeth out of the hair. A
snare brush knocks loose clippings onto a pleated cape that bounces on
the kick. The hook whips the cape off and tilts a pink hand mirror into
the light under a ruler-straight gold edge. Next time two mirrors play
the reflections back and forth.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"So Fresh, So Clean", "artist":"Outkast", "bpm":166.0, "seconds":240}
SWATCHES = {"chrome":"#e2f4ff", "blue":"#008eff", "smoke":"#615161",
            "skin":"#b55524", "pink":"#ff2182", "cream":"#ffe7af", "gold":"#ffab00"}
KNOBS = {"length":Knob(1,.5,1.35), "pleats":Knob(1,.4,1.8)}
PADS = {"brush":Pad("fire","cream"), "mirror":Pad("hold","pink")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    across = abs(x)<abs(z)
    p = np.flatnonzero(cube.posts)
    floor = np.flatnonzero(cube.rails & (y<0))
    top = np.flatnonzero(cube.rails & (y>0))
    corner = np.flatnonzero(cube.corners)
    # A continuous hem running from the left shoulder around to the right
    u = np.where(across,x,np.sign(x)*(2-z))
    return dict(score=Score(), hero=Hero("voice",360,1100),
                p=p, y=y[p], side=np.sign(x[p]), front=z[p]>0,
                rod=(abs(x[p])>.9), stubble=cube.rng.random(len(p)).astype(np.float32),
                floor=floor, hem=u[floor], seam=abs(y[floor])>.9,
                top=top, line=u[top], outer=(z[top]>.91)&(y[top]>.9),
                near=z[top]>.7, crosses=corner, cx=x[corner], cy=y[corner],
                cz=z[corner], diagonal=cube.diagonals[corner],
                clock=0., stroke=0., count=0, swipe=4., kick=3., talk=4., tilt=.4,
                grow=0., low=0., passno=0, reel=0, bounce=0., start=0)


def ink(rgb,i,c,a):
    k = np.flatnonzero(a>.008)
    rgb[i[k]] += a[k,None]*c


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",360,1100),stroke=0.,count=0,swipe=4.,kick=3.,talk=4.,
                 low=0.,passno=0,reel=0,grow=0.,bounce=0.,start=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(reel=s.drops,start=e.beats,swipe=0.,kick=0.,stroke=0.)
        if f.track and f.track.phrase:
            v["reel"] = sum(a.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,a in enumerate(f.track.phrases) if a.time<=(f.track.elapsed or 0))
    v["clock"] += b
    v["talk"] += b
    if h.note:
        v.update(talk=0.,tilt=h.pitch,count=v["count"]+1)
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["swipe"] = 0. if e.snap or f.pad["brush"].pressed else v["swipe"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.24))
    t, k, snap, low = v["clock"],v["kick"],v["swipe"],v["low"]
    n = e.beats-v["start"]
    act = n//32%3
    mirror = n//8%2
    two = v["reel"]>=2
    lift = min(1.,max(0.,(12-s.since)/3))
    show = max(lift, float(f.pad["mirror"].held),float(s.storm>.66 and s.drops>0))
    go = max(s.drive,.63*low,lift)
    active = min(1.,.11+3*f.energy)
    trim = min(1.,max(0.,s.togo/8))
    power = s.light*(.2+.8*trim)*active
    voice = max(h.level,np.exp(-v["talk"]/.38))
    flash = np.exp(-snap/.57)
    thud = np.exp(-k/.58)
    # One long pass, a flick out and a quick return. The next stroke
    # starts higher and the finished fade stays behind on the post.
    v["stroke"] += b*(.105+.094*go+.085*h.level)
    if v["stroke"]>=1:
        v["stroke"] %= 1
        v["passno"] += 1
    step = v["passno"]%6
    which = 1-2*((v["passno"]//6)%2)
    p = v["stroke"]
    up = min(1.,p/.71,(1-p)/.23)
    tip = -.48+.093*step+up*(.61+.078*step)
    tip += .14*voice+.13*thud
    finished = -.54+.19*step
    reach = max(finished,tip-.15)
    v["grow"] += (reach-v["grow"])*(1-np.exp(-b/.52))
    i, y, side, front = v["p"],v["y"],v["side"],v["front"]
    hair = front & (side==which)
    other = front & ~hair
    cut = np.clip((v["grow"]-y)*1.35,0,1)
    skin = cut**2
    ink(rgb,i,c["smoke"],(cut-skin)*hair*power*1.7*(1-show))
    ink(rgb,i,c["skin"],skin*hair*power*.8*(1-show))
    # Metal housing, sky blue motor, pointed trimming comb. The
    # syllable opens its two rows, leaving a narrow slit of black.
    gap = tip-y+.075*v["rod"]*voice
    bar = (gap>.12)&(gap<.12+.37*f.knob["length"])
    comb = (gap<.1)&(gap>-.14)&((gap*19)%1<.65)
    gleam = abs(gap-.09-.26*voice)<.043
    lit = hair*s.hero_light*active*(.56+.44*trim)*(1-show)
    ink(rgb,i,c["blue"],bar*lit*(.78+.2*voice))
    ink(rgb,i,c["chrome"],(comb|gleam)*lit*(.51+.49*voice))
    # Brush and falling crumbs. Its warm bristles spread across the
    # other cheek, then the front corners catch what falls off.
    bristle = (y+.12*v["rod"]+1.44*snap)
    brush = (abs(bristle-.6)<.32)*((bristle*8)%1<.71)
    ink(rgb,i,c["cream"],other*brush*max(0.,1.-snap)*.77*power*(1-show))
    dust = (v["stubble"]>.83)&(abs(y+.8*snap-tip)<.47)
    ink(rgb,i,c["gold"],dust*front*flash*power*(1-show))
    stripe = abs(y-.43*np.sin(.59*t+side)-.26*low)
    ink(rgb,i,c["pink"],(stripe<.18+.12*low)*other*power*(.38+.5*go)*(1-show))

    # Lifting the mirror. Catch the face first, then hand the glint
    # round the back. The second hook tips the two glasses against one another.
    if show:
        turn = s.since if s.since<90 else t
        angle = .65*turn+.48*v["tilt"]
        if two:
            # Opposite cheeks trade a comb of pink teeth in the second mirror.
            angle += .52*np.sin(turn*1.4)
            teeth = (abs((y*3+side*turn*.29)%1-.5)<.175)
            ink(rgb,i,c["pink"],teeth*front*power*(.47+.38*low))
        center = .59*np.sin(angle+np.where(front,0.,1.7)+side*(1.55 if two else .49))
        dist = abs(y-center-.15*thud)
        aim = np.where(front,1.,.52)*power*show
        ink(rgb,i,c["pink"],(dist<.39+.09*lift)*aim*np.where(dist<.16,.31,1.))
        ink(rgb,i,c["cream"],(dist<.1+.09*voice)*aim*(.51+.35*voice))
        ink(rgb,i,c["chrome"],(abs(dist-.62)<.038)*aim*.72)

    # Pleats stretch with the sub. Each kick flares the two halves of
    # the cape away from the centre. At the chorus it flies off sideways.
    i,u = v["floor"],v["hem"]
    v["bounce"] += b*(.08+.33*low)
    cloth = abs(u) if not mirror else u
    fold = cloth*f.knob["pleats"]*(1.06+.43*low)+.17*v["seam"]-v["bounce"]
    if act==1:
        fold += .33*np.sin(.78*t+u)
    if act==2:
        fold += .45*np.sign(u)*flash
    fly = min(1.,s.since/2.2)
    width = np.where(abs(u)<1.,1.,.62)
    pink = (abs(fold-np.rint(fold))<.127+.051*go)
    ink(rgb,i,c["pink"],pink*width*power*(.46+.34*go)*(1-show*fly))
    boot = abs(abs(u)-(.11+1.65*min(k,1.)))
    ink(rgb,i,c["cream"],(boot<.225)*max(0.,1.07-k)*power*.75*(.34+.66*go))
    if show:
        wake = abs(abs(u)-2.7*fly) if two else abs(u+1.1-3.6*fly)
        ink(rgb,i,c["pink"],(wake<.52)*power*show)
        ink(rgb,i,c["cream"],(wake<.18)*power*show*.72)

    # A straight edge in a single gold rod, chalk drawn out from the
    # centre on every line of the rap. Snare flicks a towel along it.
    i,u = v["top"],v["line"]
    ruler = abs(u)<(.18+.57*h.level+.23*low+.41*show)
    ink(rgb,i,c["gold"],v["outer"]*(ruler|bool(show))*active*s.hero_light*(.6+.55*voice))
    chalk = abs(u-(1-2*(v["count"]%2))*(.16+.74*v["tilt"]))
    ink(rgb,i,c["chrome"],(chalk<.147)*voice*active*s.hero_light*.72)
    brush = abs(abs(u)-min(2.,1.75*snap))
    ink(rgb,i,c["cream"],(brush<.285)*power*max(0.,1.-snap)*.69)
    if show:
        ink(rgb,i,c["gold"],v["near"]*power*.51)
    i = v["crosses"]
    catch = (v["cx"]>0) == bool((n//2)%2)
    loose = (v["cy"]<0)&(v["cz"]>0)
    ink(rgb,i,c["pink"],loose*v["diagonal"]*power*(.27+.67*low))
    ink(rgb,i,c["cream"],catch*(v["cy"]>0)*show*power*(.35+.32*voice))
