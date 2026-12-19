"""leg_slider's page and HTTP handler (the control loop needs the live leg): goals are clamped to each joint's range,
unknown joints and non-numbers are ignored, jogs and commands are recorded for the loop."""

import io
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from wisco_ethercat_ros2_hw import leg_slider as sl  # noqa: E402

CFG = {'right_hip_pitch': (-20.0, 30.0), 'right_knee': (-5.0, 90.0)}


def post(path):
    H = sl.make_handler(CFG)
    h = object.__new__(H)
    h.path, h.wfile, sent = path, io.BytesIO(), []
    h.send_response = lambda code: sent.append(code)
    h.send_header = lambda *a: None
    h.end_headers = lambda: None
    h.do_POST()
    return sent[0], json.loads(h.wfile.getvalue())


def test_page_lists_every_joint():
    html = sl.page(CFG)
    assert 'Right leg' in html and 'id="right_hip_pitch"' in html and 'min="-5.0" max="90.0"' in html


def test_goals_are_clamped_and_garbage_ignored():
    sl.shared.update(goal={}, jog={}, cmd=None)
    assert post('/goal?j=right_knee&deg=500')[1]['goal'] == {'right_knee': 90.0}
    post('/goal?j=right_hip_pitch&deg=-99')
    post('/goal?j=left_knee&deg=10')                       # not a joint of this leg
    post('/goal?j=right_knee&deg=nan')                     # not a number: unchanged
    assert sl.shared['goal'] == {'right_knee': 90.0, 'right_hip_pitch': -20.0}
    post('/jog?j=right_knee&dir=1')
    assert sl.shared['jog']['right_knee'][0] == 1
    post('/jog?j=right_knee&dir=0')
    assert 'right_knee' not in sl.shared['jog']
    post('/home')
    assert sl.shared['cmd'] == 'home'
