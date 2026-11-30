#!/usr/bin/env python3
"""
Extract 2D canvas positions for all LED cube fixtures.

This reconstructs the MadMapper 2D mapping surface positions from the cube net
layout. The coordinate system matches cube_net_map.html:

  - Origin (0,0) at top-left of canvas
  - X increases rightward
  - Y increases downward
  - Canvas size: 1180 x 900 px (4*280 + 2*30 x 3*280 + 2*30)

The cube net is a cross shape:
  Row 0:                [TOP]
  Row 1: [LEFT] [FRONT] [RIGHT] [BACK]
  Row 2:                [BOTTOM]

Each face is 280x280 px. Beams are 36px thick along face edges (between corners).
Corners are 36x36 px squares at the face corners.

Vertex numbering (1-8):
  Odd vertices (1,3,5,7) = bottom corners of the cube
  Even vertices (2,4,6,8) = top corners of the cube

Face vertex assignments (viewing from outside):
  FRONT:  TL=2 TR=4 BL=1 BR=3
  RIGHT:  TL=4 TR=6 BL=3 BR=5
  BACK:   TL=6 TR=8 BL=5 BR=7
  LEFT:   TL=8 TR=2 BL=7 BR=1
  TOP:    TL=8 TR=6 BL=2 BR=4
  BOTTOM: TL=1 TR=3 BL=7 BR=5
"""

import json
from dataclasses import dataclass, field, asdict
from typing import Optional

# Canvas constants (matching cube_net_map.html)
S = 280    # face size in px
C = 36     # corner size in px
B = 36     # beam thickness in px
PAD = 30   # padding around the whole net

CANVAS_W = 4 * S + 2 * PAD   # 1180
CANVAS_H = 3 * S + 2 * PAD   # 900

# Face definitions with grid positions and vertex assignments
FACES = {
    'top':    {'label': 'TOP FACE',    'row': 0, 'col': 1, 'tl': 8, 'tr': 6, 'bl': 2, 'br': 4},
    'left':   {'label': 'LEFT FACE',   'row': 1, 'col': 0, 'tl': 8, 'tr': 2, 'bl': 7, 'br': 1},
    'front':  {'label': 'FRONT FACE',  'row': 1, 'col': 1, 'tl': 2, 'tr': 4, 'bl': 1, 'br': 3},
    'right':  {'label': 'RIGHT FACE',  'row': 1, 'col': 2, 'tl': 4, 'tr': 6, 'bl': 3, 'br': 5},
    'back':   {'label': 'BACK FACE',   'row': 1, 'col': 3, 'tl': 6, 'tr': 8, 'bl': 5, 'br': 7},
    'bottom': {'label': 'BOTTOM FACE', 'row': 2, 'col': 1, 'tl': 1, 'tr': 3, 'bl': 7, 'br': 5},
}


# ── LED fixture data (from cube_net_map.html / led_cube_mapping.json) ──

LED_FIXTURES = {
    1: [
        {'name': 'Left-1',             'leds': 18, 'uni': 0,  'ch': '1-54',     'type': 'edge'},
        {'name': 'Right-1',            'leds': 18, 'uni': 0,  'ch': '367-420',  'type': 'edge'},
        {'name': 'CLeft-top-1',        'leds': 25, 'uni': 0,  'ch': '55-129',   'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-diag-left-1',  'leds': 18, 'uni': 0,  'ch': '130-183',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-bot-1',        'leds': 18, 'uni': 0,  'ch': '184-237',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-left-1',       'leds': 25, 'uni': 0,  'ch': '238-312',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-diag-right-1', 'leds': 18, 'uni': 0,  'ch': '313-366',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CRight-top-1',       'leds': 25, 'uni': 0,  'ch': '421-495',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-diag-left-1', 'leds': 18, 'uni': 0,  'ch': '496-549',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-bot-1',       'leds': 18, 'uni': 1,  'ch': '40-93',    'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-left-1',      'leds': 25, 'uni': 1,  'ch': '94-168',   'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-diag-right-1','leds': 18, 'uni': 1,  'ch': '169-222',  'type': 'corner', 'panel': 'CRight'},
    ],
    2: [
        {'name': 'Left-2',             'leds': 18, 'uni': 9,  'ch': '427-480',  'type': 'edge'},
        {'name': 'Right-2',            'leds': 18, 'uni': 10, 'ch': '283-336',  'type': 'edge'},
        {'name': 'Top-2',              'leds': 18, 'uni': 11, 'ch': '139-192',  'type': 'edge'},
        {'name': 'CLeft-top-2',        'leds': 25, 'uni': 9,  'ch': '481-555',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-diag-left-2',  'leds': 18, 'uni': 10, 'ch': '46-99',    'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-bot-2',        'leds': 18, 'uni': 10, 'ch': '100-153',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-left-2',       'leds': 25, 'uni': 10, 'ch': '154-228',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-diag-right-2', 'leds': 18, 'uni': 10, 'ch': '229-282',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CRight-top-2',       'leds': 25, 'uni': 10, 'ch': '337-411',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-diag-left-2', 'leds': 18, 'uni': 10, 'ch': '412-465',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-bot-2',       'leds': 18, 'uni': 10, 'ch': '466-519',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-left-2',      'leds': 25, 'uni': 11, 'ch': '10-84',    'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-diag-right-2','leds': 18, 'uni': 11, 'ch': '85-138',   'type': 'corner', 'panel': 'CRight'},
        {'name': 'CTop-top-2',         'leds': 25, 'uni': 11, 'ch': '193-267',  'type': 'corner', 'panel': 'CTop'},
        {'name': 'CTop-diag-left-2',   'leds': 18, 'uni': 11, 'ch': '268-321',  'type': 'corner', 'panel': 'CTop'},
        {'name': 'CTop-bot-2',         'leds': 18, 'uni': 11, 'ch': '322-375',  'type': 'corner', 'panel': 'CTop'},
        {'name': 'CTop-left-2',        'leds': 25, 'uni': 11, 'ch': '376-450',  'type': 'corner', 'panel': 'CTop'},
        {'name': 'CTop-diag-right-2',  'leds': 18, 'uni': 11, 'ch': '451-504',  'type': 'corner', 'panel': 'CTop'},
    ],
    3: [
        {'name': 'Left-3',             'leds': 18, 'uni': 17, 'ch': '301-354',  'type': 'edge'},
        {'name': 'Right-3',            'leds': 18, 'uni': 18, 'ch': '157-210',  'type': 'edge'},
        {'name': 'CLeft-top-3',        'leds': 25, 'uni': 17, 'ch': '355-429',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-diag-left-3',  'leds': 18, 'uni': 17, 'ch': '430-483',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-bot-3',        'leds': 18, 'uni': 17, 'ch': '484-537',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-left-3',       'leds': 25, 'uni': 18, 'ch': '28-102',   'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-diag-right-3', 'leds': 18, 'uni': 18, 'ch': '103-156',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CRight-top-3',       'leds': 25, 'uni': 18, 'ch': '211-285',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-diag-left-3', 'leds': 18, 'uni': 18, 'ch': '286-339',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-bot-3',       'leds': 18, 'uni': 18, 'ch': '340-393',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-left-3',      'leds': 25, 'uni': 18, 'ch': '394-468',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-diag-right-3','leds': 18, 'uni': 18, 'ch': '469-522',  'type': 'corner', 'panel': 'CRight'},
    ],
    4: [
        {'name': 'Left-4',             'leds': 18, 'uni': 26, 'ch': '91-144',   'type': 'edge'},
        {'name': 'Right-4',            'leds': 18, 'uni': 26, 'ch': '457-510',  'type': 'edge'},
        {'name': 'Top-4',              'leds': 18, 'uni': 28, 'ch': '219-272',  'type': 'edge'},
        {'name': 'CLeft-top-4',        'leds': 25, 'uni': 26, 'ch': '145-219',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-diag-left-4',  'leds': 18, 'uni': 26, 'ch': '220-273',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-bot-4',        'leds': 18, 'uni': 26, 'ch': '274-327',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-left-4',       'leds': 25, 'uni': 26, 'ch': '328-402',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-diag-right-4', 'leds': 18, 'uni': 26, 'ch': '403-456',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CRight-top-4',       'leds': 25, 'uni': 27, 'ch': '1-75',     'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-diag-left-4', 'leds': 18, 'uni': 27, 'ch': '76-129',   'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-bot-4',       'leds': 18, 'uni': 27, 'ch': '130-183',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-left-4',      'leds': 25, 'uni': 27, 'ch': '184-258',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-diag-right-4','leds': 18, 'uni': 27, 'ch': '259-312',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CTop-top-4',         'leds': 25, 'uni': 27, 'ch': '313-387',  'type': 'corner', 'panel': 'CTop'},
        {'name': 'CTop-diag-left-4',   'leds': 18, 'uni': 27, 'ch': '388-441',  'type': 'corner', 'panel': 'CTop'},
        {'name': 'CTop-bot-4',         'leds': 18, 'uni': 27, 'ch': '442-495',  'type': 'corner', 'panel': 'CTop'},
        {'name': 'CTop-left-4',        'leds': 25, 'uni': 28, 'ch': '90-164',   'type': 'corner', 'panel': 'CTop'},
        {'name': 'CTop-diag-right-4',  'leds': 18, 'uni': 28, 'ch': '165-218',  'type': 'corner', 'panel': 'CTop'},
    ],
    5: [
        {'name': 'Left-5',             'leds': 18, 'uni': 35, 'ch': '391-444',  'type': 'edge'},
        {'name': 'Right-5',            'leds': 18, 'uni': 36, 'ch': '247-300',  'type': 'edge'},
        {'name': 'CLeft-top-5',        'leds': 25, 'uni': 35, 'ch': '445-519',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-diag-left-5',  'leds': 18, 'uni': 36, 'ch': '10-63',    'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-bot-5',        'leds': 18, 'uni': 36, 'ch': '64-117',   'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-left-5',       'leds': 25, 'uni': 36, 'ch': '118-192',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-diag-right-5', 'leds': 18, 'uni': 36, 'ch': '193-246',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CRight-top-5',       'leds': 25, 'uni': 36, 'ch': '301-375',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-diag-left-5', 'leds': 18, 'uni': 36, 'ch': '376-429',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-bot-5',       'leds': 18, 'uni': 36, 'ch': '430-483',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-left-5',      'leds': 25, 'uni': 36, 'ch': '484-558',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-diag-right-5','leds': 18, 'uni': 37, 'ch': '49-102',   'type': 'corner', 'panel': 'CRight'},
    ],
    6: [
        {'name': 'Left-6',             'leds': 18, 'uni': 44, 'ch': '181-234',  'type': 'edge'},
        {'name': 'Right-6',            'leds': 18, 'uni': 45, 'ch': '37-90',    'type': 'edge'},
        {'name': 'Top-6',              'leds': 18, 'uni': 46, 'ch': '403-456',  'type': 'edge'},
        {'name': 'CLeft-top-6',        'leds': 25, 'uni': 44, 'ch': '235-309',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-diag-left-6',  'leds': 18, 'uni': 44, 'ch': '310-363',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-bot-6',        'leds': 18, 'uni': 44, 'ch': '364-417',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-left-6',       'leds': 25, 'uni': 44, 'ch': '418-492',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-diag-right-6', 'leds': 18, 'uni': 44, 'ch': '493-546',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CRight-top-6',       'leds': 25, 'uni': 45, 'ch': '91-165',   'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-diag-left-6', 'leds': 18, 'uni': 45, 'ch': '166-219',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-bot-6',       'leds': 18, 'uni': 45, 'ch': '220-273',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-left-6',      'leds': 25, 'uni': 45, 'ch': '274-348',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-diag-right-6','leds': 18, 'uni': 45, 'ch': '349-402',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CTop-top-6',         'leds': 25, 'uni': 45, 'ch': '403-477',  'type': 'corner', 'panel': 'CTop'},
        {'name': 'CTop-diag-left-6',   'leds': 18, 'uni': 45, 'ch': '478-531',  'type': 'corner', 'panel': 'CTop'},
        {'name': 'CTop-bot-6',         'leds': 18, 'uni': 46, 'ch': '22-75',    'type': 'corner', 'panel': 'CTop'},
        {'name': 'CTop-left-6',        'leds': 25, 'uni': 46, 'ch': '76-150',   'type': 'corner', 'panel': 'CTop'},
        {'name': 'CTop-diag-right-6',  'leds': 18, 'uni': 46, 'ch': '151-204',  'type': 'corner', 'panel': 'CTop'},
    ],
    7: [
        {'name': 'Left-7',             'leds': 18, 'uni': 52, 'ch': '481-534',  'type': 'edge'},
        {'name': 'Right-7',            'leds': 18, 'uni': 53, 'ch': '337-390',  'type': 'edge'},
        {'name': 'CLeft-top-7',        'leds': 25, 'uni': 53, 'ch': '35-109',   'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-diag-left-7',  'leds': 18, 'uni': 53, 'ch': '110-163',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-bot-7',        'leds': 18, 'uni': 53, 'ch': '164-217',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-left-7',       'leds': 25, 'uni': 53, 'ch': '218-292',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-diag-right-7', 'leds': 18, 'uni': 53, 'ch': '293-336',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CRight-top-7',       'leds': 25, 'uni': 53, 'ch': '391-465',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-diag-left-7', 'leds': 18, 'uni': 53, 'ch': '466-519',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-bot-7',       'leds': 18, 'uni': 54, 'ch': '50-103',   'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-left-7',      'leds': 25, 'uni': 54, 'ch': '104-178',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-diag-right-7','leds': 18, 'uni': 54, 'ch': '179-232',  'type': 'corner', 'panel': 'CRight'},
    ],
    8: [
        {'name': 'Left-8',             'leds': 18, 'uni': 62, 'ch': '271-324',  'type': 'edge'},
        {'name': 'Right-8',            'leds': 18, 'uni': 63, 'ch': '127-180',  'type': 'edge'},
        {'name': 'Top-8',              'leds': 18, 'uni': 64, 'ch': '493-546',  'type': 'edge'},
        {'name': 'CLeft-top-8',        'leds': 25, 'uni': 62, 'ch': '325-399',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-diag-left-8',  'leds': 18, 'uni': 62, 'ch': '400-453',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-bot-8',        'leds': 18, 'uni': 62, 'ch': '454-507',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-left-8',       'leds': 25, 'uni': 62, 'ch': '508-582',  'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CLeft-diag-right-8', 'leds': 18, 'uni': 63, 'ch': '73-126',   'type': 'corner', 'panel': 'CLeft'},
        {'name': 'CRight-top-8',       'leds': 25, 'uni': 63, 'ch': '181-255',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-diag-left-8', 'leds': 18, 'uni': 63, 'ch': '256-309',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-bot-8',       'leds': 18, 'uni': 63, 'ch': '310-363',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-left-8',      'leds': 25, 'uni': 63, 'ch': '364-438',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CRight-diag-right-8','leds': 18, 'uni': 63, 'ch': '439-492',  'type': 'corner', 'panel': 'CRight'},
        {'name': 'CTop-top-8',         'leds': 25, 'uni': 64, 'ch': '37-111',   'type': 'corner', 'panel': 'CTop'},
        {'name': 'CTop-diag-left-8',   'leds': 18, 'uni': 64, 'ch': '112-165',  'type': 'corner', 'panel': 'CTop'},
        {'name': 'CTop-bot-8',         'leds': 18, 'uni': 64, 'ch': '202-255',  'type': 'corner', 'panel': 'CTop'},
        {'name': 'CTop-left-8',        'leds': 25, 'uni': 64, 'ch': '256-330',  'type': 'corner', 'panel': 'CTop'},
        {'name': 'CTop-diag-right-8',  'leds': 18, 'uni': 64, 'ch': '331-384',  'type': 'corner', 'panel': 'CTop'},
    ],
}

STRUCTURAL_FIXTURES = {
    1: [
        {'name': 'HorizBot-1',             'uni': 1,  'ch': 223, 'cat': 'beam'},
        {'name': 'HBot-Outside-bottom-1',  'uni': 2,  'ch': 70,  'cat': 'beam'},
        {'name': 'HBot-Outside-top-1',     'uni': 2,  'ch': 427, 'cat': 'beam'},
        {'name': 'HBot-Inside-outside-1',  'uni': 3,  'ch': 274, 'cat': 'beam'},
        {'name': 'Column-1',               'uni': 4,  'ch': 121, 'cat': 'beam'},
        {'name': 'C-Inside-right-left-1',  'uni': 4,  'ch': 478, 'cat': 'corner'},
        {'name': 'C-Inside-right-right-1', 'uni': 5,  'ch': 325, 'cat': 'corner'},
        {'name': 'C-Outside-left-left-1',  'uni': 6,  'ch': 172, 'cat': 'corner'},
        {'name': 'C-Outside-left-right-1', 'uni': 7,  'ch': 19,  'cat': 'corner'},
        {'name': 'C-Outside-right-left-1', 'uni': 7,  'ch': 376, 'cat': 'corner'},
        {'name': 'C-Outside-right-right-1','uni': 8,  'ch': 223, 'cat': 'corner'},
        {'name': 'C-Inside-left-left-1',   'uni': 9,  'ch': 70,  'cat': 'corner'},
    ],
    2: [
        {'name': 'HorizTop-2',             'uni': 11, 'ch': 505, 'cat': 'beam'},
        {'name': 'HTop-Inside-top-2',      'uni': 12, 'ch': 352, 'cat': 'beam'},
        {'name': 'HTop-Inside-bot-2',      'uni': 13, 'ch': 199, 'cat': 'beam'},
        {'name': 'HTop-Bottom-inside-2',   'uni': 14, 'ch': 46,  'cat': 'beam'},
        {'name': 'HTop-Bottom-outside-2',  'uni': 14, 'ch': 403, 'cat': 'beam'},
        {'name': 'HTop-Outside-bot-2',     'uni': 15, 'ch': 250, 'cat': 'beam'},
        {'name': 'HTop-Outside-top-2',     'uni': 16, 'ch': 97,  'cat': 'beam'},
        {'name': 'HTop-Top-outside-2',     'uni': 16, 'ch': 454, 'cat': 'beam'},
    ],
    3: [
        {'name': 'HorizBot-3',             'uni': 19, 'ch': 13,  'cat': 'beam'},
        {'name': 'HBot-Outside-bottom-3',  'uni': 19, 'ch': 370, 'cat': 'beam'},
        {'name': 'HBot-Outside-top-3',     'uni': 20, 'ch': 217, 'cat': 'beam'},
        {'name': 'HBot-Inside-outside-3',  'uni': 21, 'ch': 64,  'cat': 'beam'},
        {'name': 'Column-3',               'uni': 21, 'ch': 421, 'cat': 'beam'},
        {'name': 'C-Inside-right-left-3',  'uni': 22, 'ch': 268, 'cat': 'corner'},
        {'name': 'C-Inside-right-right-3', 'uni': 23, 'ch': 115, 'cat': 'corner'},
        {'name': 'C-Outside-left-left-3',  'uni': 23, 'ch': 472, 'cat': 'corner'},
        {'name': 'C-Outside-left-right-3', 'uni': 24, 'ch': 319, 'cat': 'corner'},
        {'name': 'C-Outside-right-left-3', 'uni': 25, 'ch': 166, 'cat': 'corner'},
        {'name': 'C-Outside-right-right-3','uni': 26, 'ch': 13,  'cat': 'corner'},
        {'name': 'C-Inside-left-left-3',   'uni': 26, 'ch': 370, 'cat': 'corner'},
    ],
    4: [
        {'name': 'HorizTop-4',             'uni': 29, 'ch': 295, 'cat': 'beam'},
        {'name': 'HTop-Inside-top-4',      'uni': 30, 'ch': 142, 'cat': 'beam'},
        {'name': 'HTop-Inside-bot-4',      'uni': 30, 'ch': 499, 'cat': 'beam'},
        {'name': 'HTop-Bottom-inside-4',   'uni': 31, 'ch': 346, 'cat': 'beam'},
        {'name': 'HTop-Bottom-outside-4',  'uni': 32, 'ch': 193, 'cat': 'beam'},
        {'name': 'HTop-Outside-bot-4',     'uni': 33, 'ch': 40,  'cat': 'beam'},
        {'name': 'HTop-Outside-top-4',     'uni': 33, 'ch': 397, 'cat': 'beam'},
        {'name': 'HTop-Top-outside-4',     'uni': 34, 'ch': 244, 'cat': 'beam'},
    ],
    5: [
        {'name': 'HorizBot-5',             'uni': 36, 'ch': 313, 'cat': 'beam'},
        {'name': 'HBot-Outside-bottom-5',  'uni': 37, 'ch': 160, 'cat': 'beam'},
        {'name': 'HBot-Outside-top-5',     'uni': 38, 'ch': 7,   'cat': 'beam'},
        {'name': 'HBot-Inside-outside-5',  'uni': 38, 'ch': 364, 'cat': 'beam'},
        {'name': 'Column-5',               'uni': 39, 'ch': 211, 'cat': 'beam'},
        {'name': 'C-Inside-right-left-5',  'uni': 40, 'ch': 58,  'cat': 'corner'},
        {'name': 'C-Inside-right-right-5', 'uni': 40, 'ch': 415, 'cat': 'corner'},
        {'name': 'C-Outside-left-left-5',  'uni': 41, 'ch': 262, 'cat': 'corner'},
        {'name': 'C-Outside-left-right-5', 'uni': 42, 'ch': 109, 'cat': 'corner'},
        {'name': 'C-Outside-right-left-5', 'uni': 42, 'ch': 466, 'cat': 'corner'},
        {'name': 'C-Outside-right-right-5','uni': 43, 'ch': 313, 'cat': 'corner'},
        {'name': 'C-Inside-left-left-5',   'uni': 44, 'ch': 160, 'cat': 'corner'},
    ],
    6: [
        {'name': 'HorizTop-6',             'uni': 47, 'ch': 85,  'cat': 'beam'},
        {'name': 'HTop-Inside-top-6',      'uni': 47, 'ch': 442, 'cat': 'beam'},
        {'name': 'HTop-Inside-bot-6',      'uni': 48, 'ch': 289, 'cat': 'beam'},
        {'name': 'HTop-Bottom-inside-6',   'uni': 49, 'ch': 136, 'cat': 'beam'},
        {'name': 'HTop-Bottom-outside-6',  'uni': 49, 'ch': 493, 'cat': 'beam'},
        {'name': 'HTop-Outside-bot-6',     'uni': 50, 'ch': 340, 'cat': 'beam'},
        {'name': 'HTop-Outside-top-6',     'uni': 51, 'ch': 187, 'cat': 'beam'},
        {'name': 'HTop-Top-outside-6',     'uni': 52, 'ch': 34,  'cat': 'beam'},
    ],
    7: [
        {'name': 'HorizBot-7',             'uni': 54, 'ch': 103, 'cat': 'beam'},
        {'name': 'HBot-Outside-bottom-7',  'uni': 54, 'ch': 460, 'cat': 'beam'},
        {'name': 'HBot-Outside-top-7',     'uni': 55, 'ch': 307, 'cat': 'beam'},
        {'name': 'HBot-Inside-outside-7',  'uni': 56, 'ch': 154, 'cat': 'beam'},
        {'name': 'Column-7',               'uni': 57, 'ch': 1,   'cat': 'beam'},
        {'name': 'C-Inside-right-left-7',  'uni': 57, 'ch': 358, 'cat': 'corner'},
        {'name': 'C-Inside-right-right-7', 'uni': 58, 'ch': 205, 'cat': 'corner'},
        {'name': 'C-Outside-left-left-7',  'uni': 59, 'ch': 52,  'cat': 'corner'},
        {'name': 'C-Outside-left-right-7', 'uni': 59, 'ch': 409, 'cat': 'corner'},
        {'name': 'C-Outside-right-left-7', 'uni': 60, 'ch': 256, 'cat': 'corner'},
        {'name': 'C-Outside-right-right-7','uni': 61, 'ch': 103, 'cat': 'corner'},
        {'name': 'C-Inside-left-left-7',   'uni': 61, 'ch': 460, 'cat': 'corner'},
    ],
    8: [
        {'name': 'HorizTop-8',             'uni': 64, 'ch': 385, 'cat': 'beam'},
        {'name': 'HTop-Inside-top-8',      'uni': 65, 'ch': 232, 'cat': 'beam'},
        {'name': 'HTop-Inside-bot-8',      'uni': 66, 'ch': 79,  'cat': 'beam'},
        {'name': 'HTop-Bottom-inside-8',   'uni': 66, 'ch': 436, 'cat': 'beam'},
        {'name': 'HTop-Bottom-outside-8',  'uni': 67, 'ch': 283, 'cat': 'beam'},
        {'name': 'HTop-Outside-bot-8',     'uni': 68, 'ch': 130, 'cat': 'beam'},
        {'name': 'HTop-Outside-top-8',     'uni': 68, 'ch': 487, 'cat': 'beam'},
        {'name': 'HTop-Top-outside-8',     'uni': 69, 'ch': 334, 'cat': 'beam'},
        {'name': 'HTop-Top-inside-8',      'uni': 71, 'ch': 1,   'cat': 'beam'},
    ],
}

# Special fixtures not in the vertex-indexed data above
# Channel 6: Two 1-LED control channel fixtures
SPECIAL_FIXTURES = [
    {'name': 'Channel 6', 'leds': 1, 'uni': 0,  'ch': '13-15',  'type': 'channel', 'vertex': 1},
    {'name': 'Channel 6', 'leds': 1, 'uni': 71, 'ch': '7-9',    'type': 'channel', 'vertex': 8},
]

# ── Build vertex-to-face-positions map ──
# Each vertex appears in up to 3 faces. We need to know which corner position
# (tl/tr/bl/br) each vertex occupies in each face.

def face_origin(face):
    return (PAD + face['col'] * S, PAD + face['row'] * S)


def build_vertex_face_map():
    """Map each vertex ID to list of (face_key, corner_pos, x, y) tuples."""
    vmap = {}
    for face_key, face in FACES.items():
        ox, oy = face_origin(face)
        corners = {
            'tl': (ox,         oy),
            'tr': (ox + S - C, oy),
            'bl': (ox,         oy + S - C),
            'br': (ox + S - C, oy + S - C),
        }
        for pos_name, (cx, cy) in corners.items():
            vid = face[pos_name]
            if vid not in vmap:
                vmap[vid] = []
            vmap[vid].append({
                'face': face_key,
                'corner': pos_name,
                'x': cx,
                'y': cy,
            })
    return vmap


def build_edge_map():
    """Map each vertex pair (beam) to face edges with positions.
    
    Each edge connects two vertices and sits on one or two face borders.
    Returns dict keyed by 'min_v-max_v' -> list of (face, position, x, y, w, h, horiz) tuples.
    """
    emap = {}
    beam_len = S - 2 * C
    
    for face_key, face in FACES.items():
        ox, oy = face_origin(face)
        edges = [
            ('top',    face['tl'], face['tr'], ox + C, oy,         beam_len, B, True),
            ('bottom', face['bl'], face['br'], ox + C, oy + S - B, beam_len, B, True),
            ('left',   face['tl'], face['bl'], ox,     oy + C,     B, beam_len, False),
            ('right',  face['tr'], face['br'], ox + S - B, oy + C, B, beam_len, False),
        ]
        for pos, v1, v2, x, y, w, h, horiz in edges:
            bk = f"{min(v1,v2)}-{max(v1,v2)}"
            if bk not in emap:
                emap[bk] = []
            emap[bk].append({
                'face': face_key,
                'edge_pos': pos,
                'v1': v1,
                'v2': v2,
                'x': x,
                'y': y,
                'w': w,
                'h': h,
                'horiz': horiz,
            })
    return emap


def classify_beam(v1, v2):
    """Classify a beam by its vertex types."""
    both_odd = (v1 % 2 == 1) and (v2 % 2 == 1)
    both_even = (v1 % 2 == 0) and (v2 % 2 == 0)
    if both_odd:
        return 'bottom_horiz', min(v1, v2)
    elif both_even:
        return 'top_horiz', min(v1, v2)
    else:
        return 'vertical', v1 if v1 % 2 == 1 else v2


def compute_fixture_positions():
    """Compute 2D canvas positions for all fixtures."""
    vertex_map = build_vertex_face_map()
    edge_map = build_edge_map()

    results = []
    seen_beams = set()
    seen_corners = set()
    seen_fixture_names = set()

    def add_fixture(entry):
        """Add a fixture, skipping duplicates by name."""
        if entry['name'] not in seen_fixture_names:
            seen_fixture_names.add(entry['name'])
            results.append(entry)

    def place_strips_in_beam(pop_strips, alloc_strips, ex, ey, ew, eh, horiz,
                             bk, beam_type, face_key):
        """Position strips (LED and structural) inside a beam rectangle."""
        total_strips = len(pop_strips) + len(alloc_strips)
        if total_strips == 0:
            return
        gap = 2
        if horiz:
            bar_h = min(6, (eh - 14 - gap * total_strips) / max(total_strips, 1))
            strip_y = ey + 12
            for sf, ftype, leds in pop_strips + alloc_strips:
                strip_rect = {'x': ex + 4, 'y': strip_y, 'w': ew - 8, 'h': bar_h}
                add_fixture({
                    'name': sf['name'],
                    'type': ftype,
                    'leds': leds,
                    'position': {
                        'x': strip_rect['x'] + strip_rect['w'] / 2,
                        'y': strip_rect['y'] + strip_rect['h'] / 2,
                    },
                    'bounds': strip_rect,
                    'beam': bk,
                    'beam_type': beam_type,
                    'face': face_key,
                    'vertex': int(sf['name'].split('-')[-1]),
                })
                strip_y += bar_h + gap
        else:
            bar_w = min(6, (ew - 4 - gap * total_strips) / max(total_strips, 1))
            strip_x = ex + 2
            for sf, ftype, leds in pop_strips + alloc_strips:
                strip_rect = {'x': strip_x, 'y': ey + 12, 'w': bar_w, 'h': eh - 16}
                add_fixture({
                    'name': sf['name'],
                    'type': ftype,
                    'leds': leds,
                    'position': {
                        'x': strip_rect['x'] + strip_rect['w'] / 2,
                        'y': strip_rect['y'] + strip_rect['h'] / 2,
                    },
                    'bounds': strip_rect,
                    'beam': bk,
                    'beam_type': beam_type,
                    'face': face_key,
                    'vertex': int(sf['name'].split('-')[-1]),
                })
                strip_x += bar_w + gap

    for face_key, face in FACES.items():
        ox, oy = face_origin(face)
        beam_len = S - 2 * C

        # ── BEAM FIXTURES (edges of this face) ──
        face_edges = [
            ('top',    face['tl'], face['tr'], ox + C, oy,         beam_len, B, True),
            ('bottom', face['bl'], face['br'], ox + C, oy + S - B, beam_len, B, True),
            ('left',   face['tl'], face['bl'], ox,     oy + C,     B, beam_len, False),
            ('right',  face['tr'], face['br'], ox + S - B, oy + C, B, beam_len, False),
        ]

        for edge_pos, v1, v2, ex, ey, ew, eh, horiz in face_edges:
            bk = f"{min(v1,v2)}-{max(v1,v2)}"
            if bk in seen_beams:
                continue
            seen_beams.add(bk)

            beam_type, assoc_v = classify_beam(v1, v2)

            if beam_type == 'vertical':
                odd_v = v1 if v1 % 2 == 1 else v2
                even_v = v1 if v1 % 2 == 0 else v2

                # Edge strips from BOTH vertices
                odd_fixtures = LED_FIXTURES.get(odd_v, [])
                even_fixtures = LED_FIXTURES.get(even_v, [])

                pop_strips = []
                for f in odd_fixtures:
                    if f['name'].startswith('Left-') or f['name'].startswith('Right-'):
                        pop_strips.append((f, 'led_edge_strip', f['leds']))
                for f in even_fixtures:
                    if f['name'].startswith('Left-') or f['name'].startswith('Right-') or f['name'].startswith('Top-'):
                        pop_strips.append((f, 'led_edge_strip', f['leds']))

                # Structural: Column-N from odd vertex
                struct = STRUCTURAL_FIXTURES.get(odd_v, [])
                alloc_strips = [(s, 'structural_beam', 119) for s in struct if s['name'].startswith('Column-')]

                place_strips_in_beam(pop_strips, alloc_strips, ex, ey, ew, eh, horiz,
                                     bk, beam_type, face_key)

            elif beam_type == 'bottom_horiz':
                # Collect structural fixtures from BOTH vertices of this beam
                alloc_strips = []
                for v in (v1, v2):
                    struct = STRUCTURAL_FIXTURES.get(v, [])
                    for s in struct:
                        if s['name'].startswith('HorizBot-') or s['name'].startswith('HBot-'):
                            alloc_strips.append((s, 'structural_beam', 119))

                place_strips_in_beam([], alloc_strips, ex, ey, ew, eh, horiz,
                                     bk, beam_type, face_key)

            else:  # top_horiz
                alloc_strips = []
                for v in (v1, v2):
                    struct = STRUCTURAL_FIXTURES.get(v, [])
                    for s in struct:
                        if s['name'].startswith('HorizTop-') or s['name'].startswith('HTop-'):
                            alloc_strips.append((s, 'structural_beam', 119))

                place_strips_in_beam([], alloc_strips, ex, ey, ew, eh, horiz,
                                     bk, beam_type, face_key)

        # ── CORNER FIXTURES (vertices at corners of this face) ──
        face_corners = [
            ('tl', face['tl'], ox,         oy),
            ('tr', face['tr'], ox + S - C, oy),
            ('bl', face['bl'], ox,         oy + S - C),
            ('br', face['br'], ox + S - C, oy + S - C),
        ]

        for corner_pos, vid, cx, cy in face_corners:
            if vid in seen_corners:
                continue
            seen_corners.add(vid)

            is_top = vid % 2 == 0
            corner_center_x = cx + C / 2
            corner_center_y = cy + C / 2

            # LED corner panel fixtures at this vertex
            led_fixes = LED_FIXTURES.get(vid, [])
            for f in led_fixes:
                if f['type'] == 'corner':
                    add_fixture({
                        'name': f['name'],
                        'type': 'led_corner_panel',
                        'leds': f['leds'],
                        'panel': f.get('panel', ''),
                        'position': {
                            'x': corner_center_x,
                            'y': corner_center_y,
                        },
                        'bounds': {'x': cx, 'y': cy, 'w': C, 'h': C},
                        'vertex': vid,
                        'is_top_vertex': is_top,
                        'face': face_key,
                    })

            # Structural corner fixtures
            struct = STRUCTURAL_FIXTURES.get(vid, [])
            corner_struct = [s for s in struct if s['cat'] == 'corner']
            for sf in corner_struct:
                add_fixture({
                    'name': sf['name'],
                    'type': 'structural_corner',
                    'leds': 0,
                    'position': {
                        'x': corner_center_x,
                        'y': corner_center_y,
                    },
                    'bounds': {'x': cx, 'y': cy, 'w': C, 'h': C},
                    'vertex': vid,
                    'is_top_vertex': is_top,
                    'face': face_key,
                })

    # Channel 6 fixtures (special single-LED control channels)
    # Two instances at vertices 1 and 8, same name in original data
    for sf in SPECIAL_FIXTURES:
        vid = sf['vertex']
        positions = vertex_map.get(vid, [])
        if positions:
            p = positions[0]
            add_fixture({
                'name': sf['name'],
                'type': 'control_channel',
                'leds': sf['leds'],
                'position': {
                    'x': p['x'] + C / 2,
                    'y': p['y'] + C / 2,
                },
                'bounds': {'x': p['x'], 'y': p['y'], 'w': C, 'h': C},
                'vertex': vid,
                'face': p['face'],
                'artnet': {'universe': sf['uni'], 'channels': sf['ch']},
            })

    return results


def main():
    results = compute_fixture_positions()
    
    # Build vertex position summary
    vertex_map = build_vertex_face_map()
    
    # Build face layout info
    face_layout = {}
    for face_key, face in FACES.items():
        ox, oy = face_origin(face)
        face_layout[face_key] = {
            'label': face['label'],
            'grid_row': face['row'],
            'grid_col': face['col'],
            'origin': {'x': ox, 'y': oy},
            'size': {'w': S, 'h': S},
            'center': {'x': ox + S/2, 'y': oy + S/2},
            'vertices': {
                'tl': face['tl'],
                'tr': face['tr'],
                'bl': face['bl'],
                'br': face['br'],
            },
        }
    
    # Build vertex summary
    vertex_summary = {}
    for vid, positions in sorted(vertex_map.items()):
        # Use the first face occurrence for the "primary" position
        primary = positions[0]
        vertex_summary[str(vid)] = {
            'is_top': vid % 2 == 0,
            'primary_position': {'x': primary['x'] + C/2, 'y': primary['y'] + C/2},
            'corner_bounds': {'x': primary['x'], 'y': primary['y'], 'w': C, 'h': C},
            'faces': [{'face': p['face'], 'corner': p['corner'], 
                        'x': p['x'] + C/2, 'y': p['y'] + C/2} for p in positions],
        }
    
    # Build edge (beam) summary
    edge_map = build_edge_map()
    beam_summary = {}
    for bk, edges in sorted(edge_map.items()):
        v1, v2 = map(int, bk.split('-'))
        beam_type, assoc_v = classify_beam(v1, v2)
        primary = edges[0]
        beam_summary[bk] = {
            'v1': v1,
            'v2': v2,
            'beam_type': beam_type,
            'associated_vertex': assoc_v,
            'center': {
                'x': primary['x'] + primary['w'] / 2,
                'y': primary['y'] + primary['h'] / 2,
            },
            'bounds': {
                'x': primary['x'],
                'y': primary['y'],
                'w': primary['w'],
                'h': primary['h'],
            },
            'is_horizontal': primary['horiz'],
            'faces': [e['face'] for e in edges],
        }
    
    # Group fixtures by category
    fixtures_by_type = {}
    for r in results:
        t = r['type']
        if t not in fixtures_by_type:
            fixtures_by_type[t] = []
        fixtures_by_type[t].append(r['name'])
    
    output = {
        'metadata': {
            'source': 'Reconstructed from cube_net_map.html layout (originally from led_cube_new_version.mad)',
            'coordinate_system': {
                'origin': 'top-left of canvas',
                'x_direction': 'rightward',
                'y_direction': 'downward',
                'canvas_width': CANVAS_W,
                'canvas_height': CANVAS_H,
                'face_size': S,
                'corner_size': C,
                'beam_thickness': B,
                'padding': PAD,
            },
            'net_layout': 'Cross-shaped unfolded cube: TOP above FRONT, BOTTOM below, LEFT/RIGHT flanking',
            'total_fixtures_with_positions': len(results),
            'fixtures_by_type': {k: len(v) for k, v in fixtures_by_type.items()},
        },
        'face_layout': face_layout,
        'vertex_positions': vertex_summary,
        'beam_positions': beam_summary,
        'fixtures': sorted(results, key=lambda r: r['name']),
    }
    
    out_path = '/sessions/magical-kind-ride/mnt/cube_dance/reference/fixture_2d_positions.json'
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"Wrote {len(results)} fixture positions to {out_path}")
    print(f"\nFixture type counts:")
    for t, names in sorted(fixtures_by_type.items()):
        print(f"  {t}: {len(names)}")
    
    print(f"\nCoordinate ranges:")
    xs = [r['position']['x'] for r in results]
    ys = [r['position']['y'] for r in results]
    print(f"  X: {min(xs):.1f} - {max(xs):.1f}")
    print(f"  Y: {min(ys):.1f} - {max(ys):.1f}")
    
    print(f"\nFace origins:")
    for fk, fl in face_layout.items():
        print(f"  {fl['label']:15s} row={fl['grid_row']} col={fl['grid_col']}  origin=({fl['origin']['x']}, {fl['origin']['y']})")
    
    print(f"\nVertex positions (center of corner square):")
    for vid, vs in sorted(vertex_summary.items(), key=lambda x: int(x[0])):
        vtype = 'TOP' if vs['is_top'] else 'BOT'
        p = vs['primary_position']
        faces = ', '.join(f"{fp['face']}({fp['corner']})" for fp in vs['faces'])
        print(f"  V{vid} [{vtype}] ({p['x']:.0f}, {p['y']:.0f})  faces: {faces}")
    
    print(f"\nSample fixture positions:")
    for r in sorted(results, key=lambda r: r['name'])[:20]:
        p = r['position']
        print(f"  {r['name']:30s}  ({p['x']:7.1f}, {p['y']:7.1f})  type={r['type']}")


if __name__ == '__main__':
    main()
