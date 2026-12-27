"""TEVA833. Two violet dies compress a jade tablet on the front posts.
The lead shifts its height and cuts the score. Sub feeds powder along the bed,
snare kicks the slide out and the hats shake the sieve. The drop snaps the
tablet in two and ejects the halves around the corners. Next time the machine
jams sideways and punches across the lintel and sill."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "TEVA833", "artist": "Varien", "bpm": 123.0, "seconds": 258}
SWATCHES = {"die": "#8120ff", "jade": "#02ef85", "chalk": "#bdffda"}
KNOBS = {"stroke": Knob(1., .35, 1.45), "tablet": Knob(1., .65, 1.45)}
PADS = {"eject": Pad("fire", "jade"), "jam": Pad("toggle", "die")}


def setup(cube):
    # Unfold two U-shaped tracks from the centres of opposite sides.
    # At distance one the tablet turns the corner, at two it meets its twin.
    x, y, z = (cube.xyz / 1.3).T
    ax = np.abs(cube.xyz).argmin(1)
    runs = []
    for u, v, axis in ((y, x, 1), (x, y, 0)):
        rail = ax == axis
        path = np.sign(u)*np.where(rail, abs(u), 2-abs(v))
        i = np.flatnonzero((ax != 2) | cube.corners)
        runs.append((i, path[i], np.sign(v[i]), rail[i], (z[i]>0),
                     (u[i]>0), v[i]))
    side = np.flatnonzero((ax == 2) & ~cube.corners)
    return dict(score=Score(), hero=Hero("lead", 275, 575), runs=runs, side=side,
                feed=z[side], high=y[side]>0, grain=cube.rng.random(len(side)).astype(np.float32),
                clock=0., kick=9., shear=9., split=99., pitch=.5, index=0, hit=9.,
                slide=1, charge=0., start=0, drop=0, due=False, launch=99., spread=0.)


def render(f, rgb):
    w, c = f.state, f.colour
    if f.discontinuity:
        w.update(kick=9., shear=9., split=99., hit=9., index=0, start=0, drop=0,
                 due=False, launch=99., charge=0., spread=0., hero=Hero("lead", 275, 575))
    h = w["hero"]
    s = w["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    # Sometimes the first downbeat is all lead. Catch that entrance even
    # if the kick that confirms the drop arrives two beats later.
    entry = (w["due"] and f.track and f.track.phrase and
             f.track.phrase.kind=="chorus" and f.energy>.12)
    w["due"] = s.togo<1
    land = bool(entry or s.drop and w["launch"]>8)
    w["launch"] = 0. if land else w["launch"]+dt
    if land:
        w.update(start=e.beats, drop=max(1,s.drops))
        if f.track and f.track.phrase:
            w["drop"] = sum(p.kind == "chorus" and (not j or f.track.phrases[j-1].kind != "chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= f.track.elapsed)
    n = e.beats-w["start"]
    phase = f.audio.beat if getattr(f.audio, "beat_confidence", 0)>.4 else w["clock"]%1
    w["clock"] += dt
    w["kick"] = 0. if e.kick or land else w["kick"]+dt
    w["shear"] = 0. if e.snap else w["shear"]+dt
    if e.snap:
        w["slide"] *= -1
    w["hit"] += dt
    if h.note or (h.on and w["hit"]>.26 and abs(h.pitch-w["pitch"])>.21):
        w.update(hit=0., pitch=h.pitch, index=w["index"]+1)
    fly = w["launch"]<8 or f.pad["eject"].pressed
    if land or f.pad["eject"].pressed or (e.beat and n%4==0 and fly):
        w["split"] = 0.
    elif e.snap and s.storm>.58 and n%8>=4 and w["split"]>2.5:
        w["split"] = 0.
    else:
        w["split"] += dt
    sideways = (w["drop"]>=2) ^ (s.scene%3==2 and s.drive>.45 and not fly and s.calm<1)
    sideways ^= f.pad["jam"].active
    i, u, side, rail, front, high, v = w["runs"][int(sideways)]
    go = max(s.drive, min(1., (10-w["launch"])/2), .32*e.rumble)
    bass = min(1., max(f.audio.bass, e.rumble))
    w["charge"] += (bass-w["charge"])*(1-np.exp(-dt/.14))
    low = w["charge"]
    kick, snap, t = w["kick"], w["shear"], w["split"]
    impact = max(0., 1-kick/.69)**2
    depth = np.where(front, 1., .46 if fly else .09).astype(np.float32)
    drive = (.24+.76*go)*depth
    wide = float(fly)
    # The two front presses take turns, then oppose, then work as a pair.
    pair = n//16%2 or fly
    latch = 1 if w["index"]%2 else -1
    lift = (.76*(w["pitch"]-.5) if h.on else .18*np.sin(w["clock"]*.56))
    lift *= 1-min(1., e.lift*1.25)
    centre = lift*(side if pair else 1)*(0. if t<2.1 else 1.)
    strike = np.exp(-w["hit"]/.39)
    size = (.18+.077*h.level+.075*strike+.07*wide)*f.knob["tablet"]
    # Recoil after the punch. A dark gap separates the shoe and its stem.
    d = np.abs(u-centre)
    move = np.maximum(0., .48-.47*impact*f.knob["stroke"]*(1. if pair else .77+.23*side*latch))
    gap = d-size-move
    shoe = (gap>0)&(gap<.215+.09*go)&rail
    stem = (gap>.30+.09*go)&rail
    opening = min(1.,max(0.,(t-1.2)*1.5))
    violet = drive*opening*(shoe*(.76+.24*impact)+stem*.52)
    # A transverse slide flies across the die on a snare. Three notches
    # feed towards the middle of the opposite rail under bass pressure.
    cross = ~rail
    bar = 1.85*min(1.,snap*1.52)-.92
    cut = np.abs(v*w["slide"]-bar)
    slide = cross & (cut<.38) & (high | (n//8%2==1))
    grid = (abs(v)*3-.96*low-(n%4)*.25)
    blocks = cross & (~high | pair) & (abs(grid-np.rint(grid))<.105+.19*low)
    green = slide*drive*max(0.,1-snap)*1.15
    violet += blocks*drive*(.52+.46*low)
    j, feed = w["side"], w["feed"]
    hat = max(0.,1-abs(phase-.51)*5)*min(1.,3*e.air)
    w["spread"] += dt*(.14+.85*low+impact)
    flow = feed*2.3-w["spread"]
    powder = (abs(flow-np.rint(flow))<.11+.19*low)&(w["grain"]<.36+.22*go)
    rgb[j] += (powder*(.31+.43*low)*np.where(w["high"],.38+.47*hat,1.))[:,None]*c["jade"]
    rgb[j] += ((w["high"] & (w["grain"]>.72))*hat*.63)[:,None]*c["chalk"]
    light = 1. if fly else s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*(1-.22*strike)
    rgb *= light

    # The first two beats of each throw unfold across the adjacent rails.
    # On the jam they shoot from the centre of the roof and floor instead.
    path = min(1., t/1.24)
    split = 1.62*(1-(1-path)**2)*max(0.,min(1.,(2.12-t)/.88))
    ink = d-split
    reach = (size+.24*min(1.,split))*(1+.26*low)
    rim = (ink>-.11*min(1.,split)) & (ink<reach)
    score = np.abs(ink-.05-.046*strike)
    focus = np.where(front, 1., .55 if fly else .22 if n//8%2 else .08)
    emphasis = np.where((side==latch)|pair,1.,.64)
    power = focus*emphasis*(1. if fly else s.hero_light)*(.61+.25*h.level+.37*strike+.23*wide)
    mask = light*(1-.93*(rim|(d<split*.7)))
    violet *= mask
    green *= mask
    green += rim*(score>.033)*power
    chalk = rim*(ink>reach-.09)*power*(.35+.65*strike)
    if t<2.12:
        trail = (ink<-.15)&(ink>-.64)&(np.sin(ink*32)>-.35)
        violet += trail*focus*.86*light
    for channel in range(3):
        rgb[i,channel] = (violet*c["die"][channel]+green*c["jade"][channel]
                          +chalk*c["chalk"][channel])
    rgb *= min(1.,.18+3*f.energy)
