"""Corre nav_node_sim + poseKalmanSim + mission_manager (codigo real del
workspace) en lazo cerrado contra un mundo 2D hecho con las MISMAS paredes que
Gazebo (models/e80_walls/model.sdf) y los MISMOS ArUco (config/aruco_map.yaml).

Uso (desde la raiz del workspace): python3 tools/headless_sim/run_sim.py [--route tour|docks] [--obstacles] [--no-ekf]
                        [--no-noise] [--tmax 400] [--out prefix]
"""
import argparse
import json
import math
import os
import re
import sys
import time

import matplotlib
matplotlib.use('Agg')
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, '..', '..', 'src'))

import fake_ros as fr  # noqa: E402
fr.install(SRC)
sys.path[:0] = [os.path.join(SRC, p) for p in ('nav_pkg', 'slam_pkg', 'puzzlebot_ros')]

ap = argparse.ArgumentParser()
ap.add_argument('--route', default='tour')
ap.add_argument('--obstacles', action='store_true')
ap.add_argument('--no-ekf', action='store_true')
ap.add_argument('--no-noise', action='store_true')
ap.add_argument('--tmax', type=float, default=400.0)
ap.add_argument('--out', default='run')
ap.add_argument('--seed', type=int, default=1)
A = ap.parse_args()
rng = np.random.default_rng(A.seed)

# ── mundo: paredes de Gazebo rasterizadas a 1 cm ─────────────────────
RES, X0, Y0 = 0.01, -0.40, -1.00
W, H = int(4.8 / RES), int(6.4 / RES)
occ = np.zeros((H, W), bool)
sdf = open(os.path.join(SRC, 'slam_pkg', 'models', 'e80_walls', 'model.sdf')).read()
for pose, size in re.findall(
        r'<collision[^>]*><pose>([^<]*)</pose><geometry><box><size>([^<]*)</size>', sdf):
    cx, cy, cz = map(float, pose.split()[:3]); sx, sy, sz = map(float, size.split())
    if cz - sz / 2 > 0.01:
        continue                                    # dintel: se pasa por abajo
    c0, c1 = int((cx - sx / 2 - X0) / RES), int(math.ceil((cx + sx / 2 - X0) / RES))
    r0, r1 = int((cy - sy / 2 - Y0) / RES), int(math.ceil((cy + sy / 2 - Y0) / RES))
    occ[max(r0, 0):r1, max(c0, 0):c1] = True
OBST = [(0.56, 1.50), (2.94, 2.40), (1.55, 3.96)]  # mismos que sim_nav.launch.py
if A.obstacles:
    yy, xx = np.mgrid[0:H, 0:W]
    for ox, oy in OBST:
        occ |= ((xx * RES + X0 - ox) ** 2 + (yy * RES + Y0 - oy) ** 2) <= 0.075 ** 2

ARUCO = {int(k): (v['x'], v['y'], math.radians(v['yaw_deg'])) for k, v in
         yaml.safe_load(open(os.path.join(SRC, 'slam_pkg', 'config', 'aruco_map.yaml')))['markers'].items()}


def occ_at(x, y):
    c, r = int((x - X0) / RES), int((y - Y0) / RES)
    return True if not (0 <= r < H and 0 <= c < W) else occ[r, c]


def raycast(x, y, angles, rmax=3.5, rmin=0.12):
    d = np.arange(rmin, rmax, RES)
    px = x + np.cos(angles)[:, None] * d[None, :]
    py = y + np.sin(angles)[:, None] * d[None, :]
    c = ((px - X0) / RES).astype(int); r = ((py - Y0) / RES).astype(int)
    inside = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    hit = np.ones_like(inside)
    hit[inside] = occ[r[inside], c[inside]]
    first = np.where(hit.any(1), hit.argmax(1), -1)
    out = np.where(first >= 0, d[np.clip(first, 0, None)], np.inf)
    return out


# ── robot (como el plugin diff_drive del SDF) ────────────────────────
R_WHEEL, SEP, MAX_ACC = 0.05, 0.18, 1.0      # max_wheel_acceleration: el plugin ROS2 lo aplica en m/s de rueda
ROBOT_R = 0.12
st = dict(x=0.35, y=0.35, th=0.0, wl=0.0, wr=0.0)
cmd = dict(v=0.0, w=0.0)


def on_cmd(m):
    cmd['v'], cmd['w'] = m.linear.x, m.angular.z


fr.SIM.subs.setdefault('/cmd_vel', []).append(on_cmd)

# ── nodos reales ─────────────────────────────────────────────────────
fr.SIM.params = {
    'nav_node_sim': {'show_plot': False, 'odom_topic': '/odom' if A.no_ekf else '/odom_ekf'},
    'pose_kalman_sim': {'show_view': False, 'odom_noise': not A.no_noise},
    'mission_manager': {'route': A.route, 'loop': False, 'start_delay_s': 2.0},
}
import cv2  # noqa: E402
cv2.imshow = lambda *a, **k: None
cv2.waitKey = lambda *a, **k: -1
from nav_pkg import nav_node_sim  # noqa: E402
from puzzlebot_ros import poseKalmanSim, mission_manager  # noqa: E402
nav = nav_node_sim.NavNode()
ekf = poseKalmanSim.PoseKalmanSimNode()
mis = mission_manager.MissionManager()

# ── bitacora ─────────────────────────────────────────────────────────
truth, est, dr, anch, events = [], [], [], [], []
ekf_out = {}
fr.SIM.subs.setdefault('/odom_ekf', []).append(
    lambda m: ekf_out.update(x=m.pose.pose.position.x, y=m.pose.pose.position.y,
                             th=2 * math.atan2(m.pose.pose.orientation.z, m.pose.pose.orientation.w)))
status = []
fr.SIM.subs.setdefault('/nav_status', []).append(lambda m: status.append((fr.SIM.t, m.data)))

DT = 0.01
collisions = 0
in_collision = False
n_meas = 0
t_wall = time.time()
next_odom = next_scan = next_cam = 0.0
while fr.SIM.t < A.tmax:
    fr.SIM.t = round(fr.SIM.t + DT, 6)
    # dinamica: ruedas con aceleracion limitada
    vl_t = cmd['v'] - cmd['w'] * SEP / 2          # velocidad lineal de cada rueda
    vr_t = cmd['v'] + cmd['w'] * SEP / 2
    st['wl'] += np.clip(vl_t - st['wl'], -MAX_ACC * DT, MAX_ACC * DT)
    st['wr'] += np.clip(vr_t - st['wr'], -MAX_ACC * DT, MAX_ACC * DT)
    v = (st['wl'] + st['wr']) / 2; w = (st['wr'] - st['wl']) / SEP
    nth = st['th'] + w * DT
    nx, ny = st['x'] + v * DT * math.cos(nth), st['y'] + v * DT * math.sin(nth)
    hit = any(occ_at(nx + ROBOT_R * math.cos(a), ny + ROBOT_R * math.sin(a))
              for a in np.linspace(0, 2 * math.pi, 16, endpoint=False))
    if hit:
        if not in_collision:
            collisions += 1; events.append((fr.SIM.t, 'CHOQUE', round(nx, 2), round(ny, 2)))
        in_collision = True
        st['th'] = nth   # puede girar, no atravesar
    else:
        in_collision = False
        st['x'], st['y'], st['th'] = nx, ny, nth

    if fr.SIM.t >= next_odom - 1e-9:          # /odom 50 Hz (world)
        next_odom += 0.02
        m = fr.Odometry()
        m.header.stamp = fr._Stamp(fr.SIM.t).to_msg()
        m.pose.pose.position.x, m.pose.pose.position.y = st['x'], st['y']
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(st['th'] / 2), math.cos(st['th'] / 2)
        m.twist.twist.linear.x, m.twist.twist.angular.z = v, w
        fr.SIM.queue.append(('/odom', m))
    if fr.SIM.t >= next_scan - 1e-9:          # /scan 5 Hz, 360 haces
        next_scan += 0.2
        s = fr.LaserScan()
        s.angle_min, s.angle_increment = 0.0, 2 * math.pi / 360
        s.angle_max = 2 * math.pi - s.angle_increment / 2
        s.range_min, s.range_max = 0.12, 3.5
        ang = st['th'] + np.arange(360) * s.angle_increment
        rr = raycast(st['x'], st['y'], ang)
        rr = np.where(np.isfinite(rr), rr + rng.normal(0, 0.01, rr.shape), np.inf)
        s.ranges = rr.tolist()
        fr.SIM.queue.append(('/scan', s))
    if fr.SIM.t >= next_cam - 1e-9:           # detecciones ArUco 15 Hz
        next_cam += 1 / 15
        cx, cy = st['x'] + 0.05 * math.cos(st['th']), st['y'] + 0.05 * math.sin(st['th'])
        dets = []
        for mid, (mx, my, myaw) in ARUCO.items():
            dx, dy = mx - cx, my - cy
            rng_ = math.hypot(dx, dy)
            bearing = math.atan2(math.sin(math.atan2(dy, dx) - st['th']), math.cos(math.atan2(dy, dx) - st['th']))
            facing = math.cos(myaw) * (-dx) + math.sin(myaw) * (-dy)   # >0 si la cara nos ve
            if rng_ > 4.0 or abs(bearing) > math.radians(29) or facing < rng_ * math.cos(math.radians(70)):
                continue
            d = np.arange(0.12, rng_ - 0.04, RES)
            if any(occ_at(cx + dx / rng_ * k, cy + dy / rng_ * k) for k in d):
                continue                                            # tapado
            sig = (rng_ ** 2) / (1108.5 * 0.1125) * 0.7
            meas_r = rng_ + rng.normal(0, max(sig, 0.005))
            yaw_deg = -math.degrees(bearing + rng.normal(0, math.radians(0.4)))
            dets.append({'id': mid, 'distance_m': round(meas_r, 4), 'range_sigma_m': round(sig, 4),
                         'yaw_deg': round(yaw_deg, 2)})
        n_meas += len(dets)
        fr.SIM.queue.append(('/aruco/detections', fr.String(json.dumps(dets))))

    fr.deliver()
    fr.tick_timers()

    if int(round(fr.SIM.t / DT)) % 10 == 0:
        truth.append((fr.SIM.t, st['x'], st['y'], st['th']))
        if ekf_out:
            est.append((fr.SIM.t, ekf_out['x'], ekf_out['y'], ekf_out['th']))
        dr.append((fr.SIM.t, *ekf.odo_raw))
        anch.append((fr.SIM.t, *ekf.odo))
    if mis.done and nav.state == 'IDLE':
        break

# ── resultados ───────────────────────────────────────────────────────
T = np.array(truth); E = np.array(est); D = np.array(dr)
k = min(len(T), len(E))
Te = T[-k:]; Ee = E[-k:]
pe = np.hypot(Te[:, 1] - Ee[:, 1], Te[:, 2] - Ee[:, 2])
he = np.degrees(np.abs(np.arctan2(np.sin(Te[:, 3] - Ee[:, 3]), np.cos(Te[:, 3] - Ee[:, 3]))))
dre = np.hypot(T[:, 1] - D[:, 1], T[:, 2] - D[:, 2])
C = np.array(anch)
ce = np.hypot(T[:, 1] - C[:, 1], T[:, 2] - C[:, 2])
reached = [s for s in status if s[1] == 'AREA_REACHED']
nopath = [s for s in status if s[1] == 'NO_PATH']
errors = [l for l in fr.SIM.log if l[2] == 'ERROR']
res = dict(route=A.route, obstacles=A.obstacles, nav_odom='/odom' if A.no_ekf else '/odom_ekf',
           odom_noise=not A.no_noise, sim_time_s=round(fr.SIM.t, 1),
           wall_time_s=round(time.time() - t_wall, 1), mission_done=mis.done,
           goals_reached=len(reached), goals_total=len(mis.waypoints), no_path=len(nopath),
           collisions=collisions, aruco_measurements=n_meas,
           ekf_pos_err_mean_cm=round(100 * float(pe.mean()), 1),
           ekf_pos_err_max_cm=round(100 * float(pe.max()), 1),
           ekf_head_err_mean_deg=round(float(he.mean()), 1),
           dead_reckoning_final_err_cm=round(100 * float(dre[-1]), 1),
           dead_reckoning_max_err_cm=round(100 * float(dre.max()), 1),
           anchored_odom_err_mean_cm=round(100 * float(ce.mean()), 1),
           anchored_odom_err_max_cm=round(100 * float(ce.max()), 1),
           odom_anchors=sum(1 for l in fr.SIM.log if 'ArUco recuperado' in l[3]),
           avoid_events=sum(1 for l in fr.SIM.log if 'switching to DWA' in l[3]),
           dwa_stuck=sum(1 for l in fr.SIM.log if 'DWA stuck' in l[3]),
           errors=len(errors))
print(json.dumps(res, indent=1))
for e in events[:10]:
    print('  evento', e)

# figura
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(figsize=(6.2, 7.6))
ax.imshow(~occ, cmap='gray', origin='lower', extent=[X0, X0 + W * RES, Y0, Y0 + H * RES], vmin=-0.4, vmax=1)
ax.plot(D[:, 1], D[:, 2], color='#e8912d', lw=1.2, label='Solo odometría (dead reckoning)')
ax.plot(T[:, 1], T[:, 2], color='#222222', lw=2.2, label='Trayectoria real')
ax.plot(E[:, 1], E[:, 2], color='#2d7fe8', lw=1.2, ls='--', label='EKF (odometría + ArUco)')
for mid, (mx, my, myaw) in ARUCO.items():
    ax.plot(mx, my, 's', color='#2a9d4b', ms=5)
    ax.annotate(str(mid), (mx, my), xytext=(3, 3), textcoords='offset points', fontsize=7, color='#2a9d4b')
for name, wx, wy in mis.waypoints:
    ax.plot(wx, wy, 'x', color='#c0392b', ms=8, mew=2)
if A.obstacles:
    for ox, oy in OBST:
        ax.add_patch(plt.Circle((ox, oy), 0.075, color='#d35400'))
ax.set_xlim(-0.35, 4.0); ax.set_ylim(5.15, -0.85)
ax.set_aspect('equal'); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
ax.set_title(f"Ruta '{A.route}'{' + obstáculos' if A.obstacles else ''}: EKF {res['ekf_pos_err_mean_cm']} cm promedio,"
             f" odometría sola {res['dead_reckoning_final_err_cm']} cm al final", fontsize=9)
ax.legend(loc='lower center', fontsize=7.5, bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
fig.tight_layout()
os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
fig.savefig(os.path.join(HERE, 'out', f'{A.out}.png'), dpi=130)
json.dump(res, open(os.path.join(HERE, 'out', f'{A.out}.json'), 'w'), indent=1)
