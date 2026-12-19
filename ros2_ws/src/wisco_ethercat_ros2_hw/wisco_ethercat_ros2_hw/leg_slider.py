"""leg_slider: move one leg's six motors from sliders and hold-to-move buttons in a web page (bring-up tool).

    ros2 run wisco_ethercat_ros2_hw leg_slider                 # right leg, http://192.168.77.2:8085
    ros2 run wisco_ethercat_ros2_hw leg_slider --side left --host 192.168.77.2 --port 8085

Needs `legs.launch.py side:=<side> master:=N enable_motion:=true` up (relative reference or calibration loaded). The
page is served on --host only (default the Pi's USB link to the PC). Written on the Pi on 2026-12-18 and used there for
the right leg (salvaged into the package: robots/wisco_v1/test_logs/2026-12-18_pi_session/).

Safety (the same push as leg_demo / the stop search, wisco_ethercat_ros2_hw.leg_stop_search.Searcher):
  - refuses to start unless every drive is enabled and fault-free, every drive takes its commands (0x2001 read over
    SDO, leg_soem.require_commands_reach_drives: the stuck-drive race) and every motor is inside its calibration
    window and near where the leg hung when the calibration was written (a reading that shifted at power-on would
    otherwise be "returned" to the reference's hanging pose); nothing else may publish the leg's commands;
  - sliders are degrees RELATIVE to the hanging pose of the loaded reference (commissioning start_rad; where the
    leg is when the reference is missing), start where the leg is now, limited per joint (LIMITS_DEG) and
    3 deg inside the controller's window (the ankle motors' windows are +/-2 deg unless the reference widens them,
    as 2026-12-05_v6.yaml does);
  - targets glide toward the slider at SPEED; push per joint = kp (<= the controller's max_kp) + a ramped
    feedforward, total capped at CAP_NM (and 90 % of the drive cap); every other motor is held;
  - a torque above 1.15 x a joint's cap freezes that joint where it is; a fault, a drive leaving operation enabled or
    stale feedback stops everything: the leg is brought back to where it started (if the bus is alive), then the
    tool stops commanding (the controller damps it). Ctrl-C does the same. "Release" stops commanding at once.
"""
import argparse
import json
import math
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import yaml

DEG = math.pi / 180.0
SIDE = 'right'                                              # --side
PORT = 8085                                                 # --port
SPEED = 0.15                                                # rad/s, ~8.6 deg/s
JOG_SPEED = 1.5 * SPEED                                     # hold-to-move buttons, ~12.9 deg/s (user, 2026-12-18)
JOG_TIMEOUT_S = 0.4                                         # the page re-sends every 0.1 s while held; silence stops
JOG_MAX_LEAD = 10.0 * math.pi / 180.0                       # target never runs more than this ahead of the joint
JOINTS = ['hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_motor_a', 'ankle_motor_b']
LIMITS_DEG = {j: (-300.0, 300.0) for j in JOINTS}   # user: scale unsure, check by eye (2026-12-18); the controller windows still clamp
CAP_NM = {'hip_pitch': 30.0, 'hip_roll': 28.0, 'hip_yaw': 10.0, 'knee': 18.0,
          'ankle_motor_a': 5.0, 'ankle_motor_b': 5.0}           # ankles: a light foot through a linkage
JOINT_KD = {'ankle_motor_a': 1.0, 'ankle_motor_b': 1.0}         # else SLIDER_KD
SLIDER_KD = 2.5                                             # Nm s/rad (controller max_kd 3)
SLIDER_KI = 40.0                                            # Nm/(rad s): kd*kp = 100 > J*ki ~ 1.3*40
HOST = '192.168.77.2'                                       # --host: the Pi's USB link to the PC only

lock = threading.Lock()
shared = {'goal': {}, 'jog': {}, 'cmd': None, 'state': {}, 'msg': 'starting', 'running': True}


def page(cfg):
    rows = ''.join(
        '<div class="row"><label>{n}</label><button class="j" onpointerdown="jd(event,\'{n}\',-1)">&minus;</button>'
        '<input type="range" id="{n}" min="{lo}" max="{hi}" step="0.5" value="0" oninput="send(this)" '
        'onpointerdown="drag=this.id" onpointerup="drag=null">'
        '<button class="j" onpointerdown="jd(event,\'{n}\',1)">+</button>'
        '<span class="v" id="{n}_v">0.0</span><span class="q" id="{n}_q"></span></div>'
        .format(n=n, lo=lo, hi=hi) for n, (lo, hi) in cfg.items())
    side = next(iter(cfg)).split('_', 1)[0]
    return ("""<!doctype html><html><head><meta charset="utf-8"><title>""" + side.capitalize() + """ leg sliders</title><style>
body{font:15px system-ui,sans-serif;margin:24px;max-width:760px;color:#222}
.row{display:grid;grid-template-columns:110px 44px 1fr 44px 70px 260px;gap:12px;align-items:center;margin:14px 0}
input[type=range]{width:100%} .v{font-weight:600} .q{color:#555;font-size:13px;font-variant-numeric:tabular-nums}
button{font-size:15px;padding:8px 14px;margin-right:8px} #msg{margin-top:16px;padding:10px;background:#f3f3f3}
.stop{background:#c62828;color:#fff;border:0} .j{margin:0;padding:8px 0;touch-action:none;user-select:none}</style></head><body>
<h2>""" + side.capitalize() + """ leg: joint sliders</h2><p>Degrees relative to the hanging pose; "Return to start" goes back to hanging. Targets glide at
~8.6 deg/s; push capped per joint. Hold &minus; / + to move a joint at ~12.9 deg/s; let go to stop.</p>""" + rows + """
<div><button onclick="act('hold')">Hold here</button><button onclick="act('home')">Return to start</button>
<button class="stop" onclick="act('release')">Release (leg sinks, damped)</button></div><div id="msg"></div>
<script>
let jogJ=null,jogT=null,drag=null;
function jogSend(j,d){fetch('/jog?j='+j+'&dir='+d,{method:'POST'});}
function jogStop(){if(jogT){clearInterval(jogT);jogT=null;}if(jogJ){jogSend(jogJ,0);jogJ=null;}}
function jd(e,j,d){e.preventDefault();jogStop();e.target.setPointerCapture(e.pointerId);jogJ=j;jogSend(j,d);
 jogT=setInterval(()=>jogSend(j,d),100);e.target.onpointerup=e.target.onpointercancel=e.target.onlostpointercapture=jogStop;}
window.addEventListener('blur',jogStop);
function send(el){document.getElementById(el.id+'_v').textContent=parseFloat(el.value).toFixed(1);
 fetch('/goal?j='+el.id+'&deg='+el.value,{method:'POST'});}
function act(a){fetch('/'+a,{method:'POST'}).then(r=>r.json()).then(s=>{if(a!='release')
 for(const j in s.goal){const e=document.getElementById(j);if(e){e.value=s.goal[j];
 document.getElementById(j+'_v').textContent=s.goal[j].toFixed(1);}}});}
fetch('/state').then(r=>r.json()).then(s=>{for(const j in s.goal){const e=document.getElementById(j);if(e){e.value=s.goal[j];document.getElementById(j+'_v').textContent=s.goal[j].toFixed(1);}}});
setInterval(()=>fetch('/state').then(r=>r.json()).then(s=>{document.getElementById('msg').textContent=s.msg;
 for(const j in s.goal){if(j===drag)continue;const e=document.getElementById(j);if(e){e.value=s.goal[j];
 document.getElementById(j+'_v').textContent=s.goal[j].toFixed(1);}}
 for(const j in s.state){const e=document.getElementById(j+'_q');if(e)e.textContent='at '+s.state[j].q.toFixed(1)+
 ' deg  |  '+s.state[j].tau.toFixed(1)+' Nm  (cap '+s.state[j].cap.toFixed(0)+')';}}),250);
</script></body></html>""")


def make_handler(cfg):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/' or self.path.startswith('/index'):
                body = page(cfg).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith('/state'):
                with lock:
                    self._json({'state': shared['state'], 'msg': shared['msg'], 'goal': shared['goal']})
            else:
                self._json({'error': 'not found'}, 404)

        def do_POST(self):
            u = urlparse(self.path)
            with lock:
                if u.path == '/goal':
                    q = parse_qs(u.query)
                    j, deg = q.get('j', [''])[0], float(q.get('deg', ['nan'])[0])
                    if j in cfg and math.isfinite(deg):
                        lo, hi = cfg[j]
                        shared['goal'][j] = min(max(deg, lo), hi)
                elif u.path == '/jog':
                    q = parse_qs(u.query)
                    j, d = q.get('j', [''])[0], q.get('dir', ['0'])[0]
                    if j in cfg and d in ('-1', '1'):
                        shared['jog'][j] = (int(d), time.monotonic())
                    else:
                        shared['jog'].pop(j, None)
                elif u.path in ('/hold', '/home', '/release'):
                    shared['cmd'] = u.path[1:]
                self._json({'goal': shared['goal'], 'msg': shared['msg']})
    return H


def main(argv=None):   # pragma: no cover - moves the robot
    global SIDE, HOST, PORT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--side', choices=['left', 'right'], default=SIDE)
    ap.add_argument('--host', default=HOST, help='address to serve the page on (default the Pi\'s USB link)')
    ap.add_argument('--port', type=int, default=PORT)
    args = ap.parse_args(argv)
    SIDE, HOST, PORT = args.side, args.host, args.port
    from wisco_ethercat_ros2_hw import leg_stop_search as ss
    from wisco_ethercat_ros2_hw.hardware_config import HardwareConfig
    from wisco_ethercat_ros2_hw.leg_demo import window_problems
    from wisco_ethercat_ros2_hw.leg_lines import package_file, read_in_use
    from wisco_ethercat_ros2_hw.leg_rom import RosBackend, side_spec, wisco_dir
    from wisco_ethercat_ros2_hw.leg_soem import require_commands_reach_drives

    found, calib_path = read_in_use()
    if not found:
        sys.exit('cannot tell which calibration the running launch loaded')
    calib = (yaml.safe_load(open(calib_path)) or {}) if calib_path else {}
    spec = side_spec(SIDE, None, calib_path)
    root = wisco_dir()
    hw = HardwareConfig(package_file('config', 'actuator_models.yaml'), os.path.join(root, 'config', 'legs.yaml'),
                        open(os.path.join(root, 'urdf', 'legs.urdf')).read())
    backend = RosBackend(spec)          # rclpy without its SIGINT handler: Ctrl-C leaves the context up for the return
    searcher = ss.Searcher(backend, spec.motors, {j.name: j.model_name for j in hw.joints}, speed=SPEED,
                           limits=ss.controller_limits(hw, spec.motors))
    names = ['%s_%s' % (SIDE, j) for j in JOINTS]
    drive = ss.drive_caps(hw, names)

    # ---- refuse unless enabled, fault-free, taking commands and inside every window (RosBackend waited for the
    # status words)
    from wisco_ethercat_ros2_hw.leg_rom import NOT_ENABLED_HELP
    st = backend.read()
    off = [m for m, s in st.items() if s.fault or not s.enabled]
    if off:
        sys.exit('refused: %s not enabled (or faulted): start legs.launch.py ... enable_motion:=true (%s)'
                 % (', '.join(off), NOT_ENABLED_HELP))
    try:
        from wisco_ethercat_ros2_hw.leg_rom import require_sole_commander
        require_sole_commander(backend)
        require_commands_reach_drives(hw, spec.motors)
    except RuntimeError as e:
        sys.exit('refused: %s' % e)
    problems = window_problems(st, calib)
    if problems:
        sys.exit('refused: ' + '; '.join(problems))

    ref = ((calib.get('commissioning') or {}).get('start_rad') or {})
    start = {m: float(ref.get(m, s.q)) for m, s in st.items()}       # slider zero: the hanging pose
    searcher.hold.update({m: st[m].q for m in searcher.motors if m in st})
    soft = calib.get('soft_limits_rad') or {}
    cfg, gains = {}, {}
    for j, n in zip(JOINTS, names):
        lo, hi = LIMITS_DEG[j]
        wlo, whi = soft.get(n, (-math.inf, math.inf))
        inset = min(3.0, 0.25 * (whi - wlo) / DEG)                   # a +/-2 deg window keeps +/-1 deg
        lo = max(lo, (wlo - start[n]) / DEG + inset)
        hi = min(hi, (whi - start[n]) / DEG - inset)
        cfg[n] = (round(lo, 1), round(hi, 1))
        cap = min(CAP_NM[j], 0.9 * drive[n])
        kp, ki, ff_max = searcher.push_gains(n, cap)
        gains[n] = dict(cap=cap, kp=kp, ki=min(ki, SLIDER_KI), ff_max=ff_max)
    target = {n: st[n].q for n in names}
    ff = {n: 0.0 for n in names}
    with lock:
        shared['goal'] = {n: (st[n].q - start[n]) / DEG for n in names}     # where it is: nothing moves
        shared['msg'] = 'ready: sliders live (ranges %s)' % ', '.join('%s %+.0f..%+.0f' % (n.split('_', 1)[1], *cfg[n])
                                                                       for n in names)
    srv = ThreadingHTTPServer((HOST, PORT), make_handler(cfg))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print('leg_slider: http://%s:%d  (Ctrl-C: back to start, then release)' % (HOST, PORT), flush=True)
    for n in names:
        print('  %-18s range %+.0f..%+.0f deg, cap %.1f Nm (kp %.0f, ff <= %.1f)' % (
            n, cfg[n][0], cfg[n][1], gains[n]['cap'], gains[n]['kp'], gains[n]['ff_max']), flush=True)

    dt = backend.dt
    step = SPEED * dt
    kd = dict(searcher.kd)
    for n in names:
        kd[n] = JOINT_KD.get(n.split(SIDE + '_', 1)[1], SLIDER_KD)                    # more damping than the search's 1.0: a posed leg is ~1.3 kg m^2 on the hip

    def tick():
        """One 50 Hz cycle: targets glide toward the goals, push, read, check. Returns the fresh states."""
        nonlocal st
        with lock:
            goal_deg = dict(shared['goal'])
            jog = dict(shared['jog'])
        now, jogged, expired = time.monotonic(), {}, []
        targets, kps, ffs = dict(searcher.hold), dict(searcher.kp), dict(searcher.ff)
        for n in names:
            d, t = jog.get(n, (0, 0.0))
            if d and now - t > JOG_TIMEOUT_S:              # the page stopped re-sending: stop where the target is
                d = 0
                expired.append(n)
            if d:                                          # hold-to-move: the target walks at JOG_SPEED
                nt = target[n] + d * JOG_SPEED * dt
                if d * (nt - st[n].q) > JOG_MAX_LEAD:      # the joint lags: wait for it
                    nt = target[n]
                lo, hi = cfg[n]
                target[n] = min(max(nt, start[n] + lo * DEG), start[n] + hi * DEG)
                jogged[n] = (target[n] - start[n]) / DEG   # the goal follows, so letting go stops right here
            else:
                g = start[n] + goal_deg[n] * DEG
                target[n] += max(-step, min(step, g - target[n]))
            gn = gains[n]
            ff[n] = min(max(ff[n] + gn['ki'] * (target[n] - st[n].q) * dt, -gn['ff_max']), gn['ff_max'])
            targets[n], kps[n], ffs[n] = target[n], gn['kp'], ff[n]
        if jogged or expired:
            with lock:
                shared['goal'].update(jogged)
                for n in expired:
                    shared['jog'].pop(n, None)
        backend.command(targets, kps, kd, ffs)
        backend.wait()
        st = backend.read()
        bad = [m for m, s in st.items() if s.fault or not s.enabled]
        if bad:
            raise RuntimeError('%s faulted or left operation enabled' % ', '.join(bad))
        info, note = {}, ''
        for n in names:
            if abs(st[n].tau) > 1.15 * gains[n]['cap']:          # overload: freeze this joint where it is
                target[n] = st[n].q
                with lock:
                    shared['goal'][n] = (st[n].q - start[n]) / DEG
                    shared['jog'].pop(n, None)
                note = '%s torque %.1f Nm over 1.15 x its cap: frozen where it is' % (n, st[n].tau)
            info[n] = {'q': (st[n].q - start[n]) / DEG, 'tau': float(st[n].tau), 'cap': gains[n]['cap']}
        with lock:
            shared['state'] = info
            if note:
                shared['msg'] = note
        return st

    def glide_home(timeout_s=40.0):
        """Every slider joint back to where it hung, at the slider speed, keeping the gravity feedforward."""
        with lock:
            for n in names:
                shared['goal'][n] = 0.0
            shared['jog'].clear()
            shared['msg'] = 'returning to start ...'
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            tick()
            if all(abs(st[n].q - start[n]) < 1.5 * DEG and abs(target[n] - start[n]) < 0.1 * DEG for n in names):
                return []
        return [n for n in names if abs(st[n].q - start[n]) >= 1.5 * DEG]

    released = False
    try:
        while True:
            with lock:
                cmd, shared['cmd'] = shared['cmd'], None
                if cmd:
                    shared['jog'].clear()
            if cmd == 'release':
                released = True
                break
            if cmd == 'hold':
                with lock:
                    for n in names:
                        shared['goal'][n] = (st[n].q - start[n]) / DEG
            elif cmd == 'home':
                with lock:
                    for n in names:
                        shared['goal'][n] = 0.0
            tick()
    except KeyboardInterrupt:
        print('Ctrl-C', flush=True)
    except Exception as e:                                       # noqa: BLE001
        traceback.print_exc()
        with lock:
            shared['msg'] = 'STOPPED: %s' % e
    finally:
        if not released:
            print('returning every slider joint to where it started ...', flush=True)
            try:
                stuck = glide_home()
                if stuck:
                    print('NOT back where it started: %s' % ', '.join(stuck), flush=True)
                    input('Support the leg, then press Enter to stop commanding: ')
            except BaseException as e:                           # noqa: BLE001
                print('return failed (%s): the controller now damps the leg' % e, flush=True)
        backend.release()
        with lock:
            shared['msg'] = 'released: the tool no longer commands the leg (restart it to use the sliders again)'
        print('released', flush=True)
        time.sleep(1.0)
        srv.shutdown()


if __name__ == '__main__':   # pragma: no cover
    main()
