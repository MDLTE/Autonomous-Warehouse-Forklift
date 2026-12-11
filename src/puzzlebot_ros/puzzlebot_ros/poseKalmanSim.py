#!/usr/bin/env python3
"""
poseKalmanSim.py — EKF de localizacion del PuzzleBot (simulacion)

Cambio grande respecto a la version anterior:
  - Modelo de observacion RANGE-BEARING (el estandar del curso). Cada marcador
    es un landmark de posicion conocida; medimos rango y bearing y corregimos.
    YA NO se usa gamma ni se reconstruye la pose desde un solo marcador, que
    era lo que hacia que al girar en el eje el robot "orbitara" el marcador.
  - La R de cada correccion usa el range_sigma_m que publica el detector
    (crece con la distancia) -> los marcadores lejanos pesan menos solos.
  - Sin corte duro de distancia: lejos = R grande, no descarte.
  - Dibuja la elipse de covarianza (2-sigma) del EKF y las paredes de Gazebo.
  - La odometria se re-ancla al EKF cuando los ArUco dan una pose confiable:
    si se pierden, arranca desde la ultima pose buena y no con todo el error
    acumulado desde el inicio (ver anchor_step).

Sub: /aruco/detections (String/JSON), /odom (Odometry, world-frame en sim)
Pub: /odom_ekf (Odometry)
"""

import json
import math
import os
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import rclpy
from rclpy import qos
from rclpy.node import Node
from nav_msgs.msg import Odometry
from std_msgs.msg import String


# posiciones (x, y) de los marcadores del mundo e80. el bearing-only no
# necesita la orientacion del marcador, solo donde esta.
# Respaldo por si no encuentra slam_pkg/config/aruco_map.yaml. Ese yaml lo
# genera slam_pkg/tools/generate_arena.py junto con el mundo de Gazebo, asi
# que el EKF y el mundo SIEMPRE usan las mismas posiciones.
ARUCO_MAP_FALLBACK = {
    4:  (0.0020, 1.0460),
    0:  (0.0020, 3.8350),
    1:  (2.0300, 4.8480),
    2:  (3.6560, 3.8350),
    3:  (3.6560, 1.0460),
    6:  (1.2430, 2.4980),
    5:  (2.3795, 2.4980),
    7:  (1.2430, 3.5520),
    8:  (2.3795, 3.5520),
    9:  (0.3650, 0.0020),
    10: (2.8755, 0.0020),
}


def load_aruco_map():
    try:
        import yaml
        from ament_index_python.packages import get_package_share_directory
        path = os.path.join(get_package_share_directory('slam_pkg'),
                            'config', 'aruco_map.yaml')
        with open(path) as f:
            data = yaml.safe_load(f)
        m = {int(k): (float(v['x']), float(v['y']))
             for k, v in data['markers'].items()}
        return m, path
    except Exception:
        return dict(ARUCO_MAP_FALLBACK), 'respaldo interno'


ARUCO_MAP, ARUCO_MAP_SRC = load_aruco_map()


def load_walls():
    """Cajas (x0, y0, x1, y1) de las paredes, del mismo modelo que carga Gazebo."""
    try:
        from ament_index_python.packages import get_package_share_directory
        path = os.path.join(get_package_share_directory('slam_pkg'),
                            'models', 'e80_walls', 'model.sdf')
        walls = []
        for vis in ET.parse(path).getroot().iter('visual'):
            x, y, z = map(float, vis.findtext('pose').split()[:3])
            sx, sy, sz = map(float, vis.findtext('geometry/box/size').split())
            if z - sz / 2 > 0.01:
                continue            # dintel de puerta: el robot pasa por abajo
            walls.append((x - sx / 2, y - sy / 2, x + sx / 2, y + sy / 2))
        return walls
    except Exception:
        return []          # sin paredes el nodo funciona igual, solo no se dibujan


WALLS = load_walls()

# ruido de proceso (prediccion). tunables.
Q_TRANS_K = 0.10    # m de sigma por m avanzado
Q_TRANS_B = 0.005
Q_ROT_K   = 0.15    # rad de sigma por rad girado
Q_ROT_B   = 0.01

CAM_FORWARD = 0.05   # m, camara adelante del eje de giro (puzzlebot_cam/model.sdf)

# ruido de medicion
SIGMA_R_FLOOR = 0.03            # piso del sigma de rango (m)
SIGMA_BEARING = math.radians(2.0)  # sigma del bearing
BEARING_SIGN  = -1.0            # yaw_deg(+)=marcador a la derecha -> bearing(-)
GATE_CHI2_2D  = 9.21           # chi2 2 GL 99%
MAX_USE_RANGE = 4.0            # arriba de esto ni lo usamos (puro ruido)

# re-anclaje de la odometria: cuando se considera confiable la pose del EKF
ANCHOR_MIN_FRAMES = 5      # imagenes seguidas con ArUco aceptado por el gate
ANCHOR_MAX_STD    = 0.06   # m, sigma de posicion del EKF
ANCHOR_MAX_STD_TH = math.radians(4.0)
ARUCO_LOST_S      = 0.5    # s sin ArUco aceptado = perdidos

# visualizacion
_WX_MIN, _WX_MAX = -0.3, 4.0
_WY_MIN, _WY_MAX = -0.95, 5.1
PX_PER_M, MAP_PADDING = 130, 45
MAP_W = int((_WX_MAX - _WX_MIN) * PX_PER_M) + 2 * MAP_PADDING
MAP_H = int((_WY_MAX - _WY_MIN) * PX_PER_M) + 2 * MAP_PADDING
COL_WALL = (125, 115, 110)
COL_BG, COL_GRID = (30, 30, 30), (55, 55, 55)
COL_ARUCO_UNK, COL_ARUCO_VIS = (100, 100, 100), (50, 220, 50)
COL_ODO, COL_KF, COL_LINE, COL_ELLIPSE = (50, 180, 255), (255, 180, 50), (100, 180, 100), (180, 140, 255)


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_from_quat(q):
    return math.atan2(2.0 * q.w * q.z, 1.0 - 2.0 * q.z * q.z)


# ══════════════════════════════════════════════════════════════════
#  EKF range-bearing
# ══════════════════════════════════════════════════════════════════

class EKF:
    def __init__(self):
        self.x = np.zeros(3)
        self.P = np.diag([1.0, 1.0, 1.0])
        self.initialized = False

    def init_pose(self, x, y, th):
        self.x = np.array([x, y, th], dtype=float)
        # /odom de Gazebo da la pose inicial casi exacta. Con una P grande el
        # primer marcador (2 mediciones para 3 estados) movia la pose >10 cm.
        self.P = np.diag([0.03 ** 2, 0.03 ** 2, math.radians(3.0) ** 2])
        self.initialized = True

    def predict(self, v, w, dt):
        if not self.initialized or dt <= 0:
            return
        th = self.x[2]
        if abs(w) < 1e-6:
            dx = v * dt * math.cos(th)
            dy = v * dt * math.sin(th)
            dth = 0.0
            Fx = np.array([[1, 0, -v * dt * math.sin(th)],
                           [0, 1,  v * dt * math.cos(th)],
                           [0, 0, 1]])
        else:
            r = v / w
            dth = w * dt
            th2 = th + dth
            dx = r * (math.sin(th2) - math.sin(th))
            dy = r * (math.cos(th) - math.cos(th2))
            Fx = np.array([[1, 0, r * (math.cos(th2) - math.cos(th))],
                           [0, 1, r * (math.sin(th2) - math.sin(th))],
                           [0, 0, 1]])

        self.x[0] += dx
        self.x[1] += dy
        self.x[2] = wrap_angle(th + dth)

        trans = abs(v) * dt
        rot = abs(w) * dt
        Qd = np.diag([(Q_TRANS_K * trans + Q_TRANS_B) ** 2,
                      (Q_TRANS_K * trans + Q_TRANS_B) ** 2,
                      (Q_ROT_K * rot + Q_ROT_B) ** 2])
        self.P = Fx @ self.P @ Fx.T + Qd

    def update_landmark(self, mx, my, z_r, z_b, sigma_r):
        # un marcador: medicion z = [rango, bearing]
        if not self.initialized:
            return None
        x, y, th = self.x
        # la medicion sale de la camara, no del centro del robot
        ct, st = math.cos(th), math.sin(th)
        L = CAM_FORWARD
        dx = mx - (x + L * ct)
        dy = my - (y + L * st)
        q = dx * dx + dy * dy
        r = math.sqrt(q)
        if r < 1e-3:
            return None

        z_hat = np.array([r, wrap_angle(math.atan2(dy, dx) - th)])
        H = np.array([[-dx / r, -dy / r, L * (dx * st - dy * ct) / r],
                      [ dy / q, -dx / q, -1.0 - L * (dx * ct + dy * st) / q]])
        R = np.diag([sigma_r ** 2, SIGMA_BEARING ** 2])

        innov = np.array([z_r - z_hat[0], wrap_angle(z_b - z_hat[1])])
        S = H @ self.P @ H.T + R
        Sinv = np.linalg.inv(S)

        d2 = float(innov @ Sinv @ innov)
        if d2 > GATE_CHI2_2D:
            return False

        K = self.P @ H.T @ Sinv
        self.x = self.x + K @ innov
        self.x[2] = wrap_angle(self.x[2])
        self.P = (np.eye(3) - K @ H) @ self.P
        return True

    @property
    def state(self):
        return float(self.x[0]), float(self.x[1]), float(self.x[2])


# ══════════════════════════════════════════════════════════════════
#  Visualizacion
# ══════════════════════════════════════════════════════════════════

def world_to_map(wx, wy):
    px = int(MAP_PADDING + (wx - _WX_MIN) * PX_PER_M)
    py = int(MAP_H - MAP_PADDING - (wy - _WY_MIN) * PX_PER_M)
    return px, py


def draw_cov_ellipse(canvas, x, y, P2, color):
    # elipse 2-sigma de la covarianza de posicion
    try:
        vals, vecs = np.linalg.eigh(P2)
    except np.linalg.LinAlgError:
        return
    vals = np.clip(vals, 1e-6, None)
    ang = math.degrees(math.atan2(vecs[1, 0], vecs[0, 0]))
    axes = (int(2 * math.sqrt(vals[0]) * PX_PER_M),
            int(2 * math.sqrt(vals[1]) * PX_PER_M))
    cx, cy = world_to_map(x, y)
    # el eje y de la imagen va al reves, por eso -ang
    cv2.ellipse(canvas, (cx, cy), axes, -ang, 0, 360, color, 1, cv2.LINE_AA)


def make_background():
    """Cuadricula y paredes: no cambian, se dibujan una sola vez."""
    canvas = np.full((MAP_H, MAP_W, 3), COL_BG, dtype=np.uint8)
    for x in np.arange(0.0, _WX_MAX, 0.5):
        gx, _ = world_to_map(x, 0.0)
        cv2.line(canvas, (gx, MAP_PADDING), (gx, MAP_H - MAP_PADDING), COL_GRID, 1)
    for y in np.arange(-0.5, _WY_MAX, 0.5):
        _, gy = world_to_map(0.0, y)
        cv2.line(canvas, (MAP_PADDING, gy), (MAP_W - MAP_PADDING, gy), COL_GRID, 1)
    for x0, y0, x1, y1 in WALLS:
        cv2.rectangle(canvas, world_to_map(x0, y1), world_to_map(x1, y0), COL_WALL, -1)
    return canvas


def draw_map(background, kf, odo, trail_kf, trail_odo, visible, meas_r, aruco_ok):
    canvas = background.copy()

    for pt in trail_odo:
        cv2.circle(canvas, world_to_map(pt[0], pt[1]), 2, COL_ODO, -1)
    for pt in trail_kf:
        cv2.circle(canvas, world_to_map(pt[0], pt[1]), 2, COL_KF, -1)

    for mid, (mx, my) in ARUCO_MAP.items():
        px, py = world_to_map(mx, my)
        color = COL_ARUCO_VIS if mid in visible else COL_ARUCO_UNK
        cv2.rectangle(canvas, (px - 8, py - 8), (px + 8, py + 8), color, -1)
        cv2.putText(canvas, str(mid), (px + 10, py - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

    kx, ky, kth = kf.state
    rxk, ryk = world_to_map(kx, ky)
    for mid in visible:
        if mid in ARUCO_MAP:
            mpx, mpy = world_to_map(*ARUCO_MAP[mid])
            cv2.line(canvas, (rxk, ryk), (mpx, mpy), COL_LINE, 1, cv2.LINE_AA)
            if mid in meas_r:
                lx, ly = (rxk + mpx) // 2, (ryk + mpy) // 2
                cv2.putText(canvas, f"{meas_r[mid]:.2f}m", (lx + 3, ly - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 255, 180), 1)

    draw_cov_ellipse(canvas, kx, ky, kf.P[:2, :2], COL_ELLIPSE)

    ox, oy, oth = odo
    rxo, ryo = world_to_map(ox, oy)
    # anillo mas grande que el punto del EKF: se ve aunque coincidan
    cv2.circle(canvas, (rxo, ryo), 15, COL_ODO, 2, cv2.LINE_AA)
    cv2.arrowedLine(canvas, (rxo, ryo),
                    (int(rxo + 16 * math.cos(oth)), int(ryo - 16 * math.sin(oth))),
                    COL_ODO, 1, cv2.LINE_AA, tipLength=0.4)

    cv2.circle(canvas, (rxk, ryk), 11, COL_KF, -1)
    cv2.arrowedLine(canvas, (rxk, ryk),
                    (int(rxk + 22 * math.cos(kth)), int(ryk - 22 * math.sin(kth))),
                    (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.35)

    cv2.putText(canvas, "EKF", (MAP_PADDING, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COL_KF, 1, cv2.LINE_AA)
    cv2.putText(canvas, "Odometria", (MAP_PADDING + 50, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COL_ODO, 1, cv2.LINE_AA)
    status, color = (("ArUco OK: odometria corregida", COL_ARUCO_VIS) if aruco_ok
                     else ("Sin ArUco: solo odometria", (80, 80, 255)))
    cv2.putText(canvas, status, (MAP_PADDING + 160, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"KF:  x={kx:.2f} y={ky:.2f} th={math.degrees(kth):.1f}",
                (10, MAP_H - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL_KF, 1)
    cv2.putText(canvas, f"Odo: x={ox:.2f} y={oy:.2f} th={math.degrees(oth):.1f}",
                (10, MAP_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL_ODO, 1)
    return canvas


# ══════════════════════════════════════════════════════════════════
#  Nodo
# ══════════════════════════════════════════════════════════════════

class PoseKalmanSimNode(Node):
    def __init__(self):
        super().__init__('pose_kalman_sim')

        # ── parametros ───────────────────────────────────────────
        self.declare_parameter('show_view', True)
        # Ruido de odometria simulado. Gazebo da una odometria casi perfecta;
        # el robot real no (patinaje, radio de rueda mal medido, deriva de
        # giro). Con esto la odometria pura (naranja) se desvia y se ve
        # como el EKF corrige con los ArUco. Pon odom_noise:=false para quitarlo.
        self.declare_parameter('odom_noise', True)
        self.declare_parameter('v_scale', 1.03)       # 3 % de error de escala (radio de rueda)
        self.declare_parameter('w_scale', 1.06)       # 6 % de error al girar (separacion de ruedas)
        self.declare_parameter('w_bias', 0.004)       # rad/s de deriva de rumbo al avanzar
        self.declare_parameter('v_sigma', 0.01)       # m/s ruido blanco
        self.declare_parameter('w_sigma', 0.03)       # rad/s ruido blanco
        self.show_view  = bool(self.get_parameter('show_view').value)
        self.odom_noise = bool(self.get_parameter('odom_noise').value)
        self.v_scale = float(self.get_parameter('v_scale').value)
        self.w_scale = float(self.get_parameter('w_scale').value)
        self.w_bias  = float(self.get_parameter('w_bias').value)
        self.v_sigma = float(self.get_parameter('v_sigma').value)
        self.w_sigma = float(self.get_parameter('w_sigma').value)
        self.rng = np.random.default_rng(7)

        self.pose_pub = self.create_publisher(Odometry, '/odom_ekf', 10)
        self.create_subscription(String, '/aruco/detections', self.aruco_cb, 10)
        self.create_subscription(Odometry, '/odom', self.odom_cb, qos.qos_profile_sensor_data)

        self.latest_v = 0.0
        self.latest_w = 0.0
        self.odom_pose = None       # pose cruda de /odom (world-frame en sim)
        self.last_dets = None        # None = no ha llegado imagen nueva

        self.ekf = EKF()
        # odo: odometria que se re-ancla al EKF con los ArUco (anchor_step).
        # odo_raw: la misma sin corregir nunca, para medir cuanto deriva sola.
        self.odo = np.zeros(3)
        self.odo_raw = np.zeros(3)
        self.good_frames = 0         # imagenes seguidas con ArUco aceptado
        self.last_aruco_t = None     # ultimo ArUco aceptado (s)
        self.anchored = True         # arranca en la pose inicial conocida
        self.lost_since = None
        self.background = make_background()

        self.trail_kf, self.trail_odo = [], []
        self.MAX_TRAIL = 500
        self.visible, self.meas_r = [], {}

        self.last_time = self.get_clock().now()
        self.create_timer(0.05, self.loop)
        self.get_logger().info(
            f'PoseKalman SIM (range-bearing) | IDs={sorted(ARUCO_MAP)} | '
            f'mapa: {ARUCO_MAP_SRC} | ruido odom: {self.odom_noise}')

    def odom_cb(self, msg: Odometry):
        self.latest_v = msg.twist.twist.linear.x
        self.latest_w = msg.twist.twist.angular.z
        p = msg.pose.pose
        self.odom_pose = (p.position.x, p.position.y, yaw_from_quat(p.orientation))

    def aruco_cb(self, msg: String):
        try:
            self.last_dets = json.loads(msg.data)
        except json.JSONDecodeError:
            self.last_dets = None

    def init_from_odom(self):
        # /odom en este sim arranca en la pose real del mundo -> init valido
        if self.odom_pose is None:
            return
        self.ekf.init_pose(*self.odom_pose)
        self.odo = np.array(self.odom_pose, dtype=float)
        self.odo_raw = self.odo.copy()
        self.last_aruco_t = self.now_s()
        self.get_logger().info(
            f'init desde /odom: x={self.odom_pose[0]:.2f} y={self.odom_pose[1]:.2f} '
            f'th={math.degrees(self.odom_pose[2]):.1f}')

    def predict_step(self):
        now = self.get_clock().now()
        dt = (now - self.last_time).nanoseconds * 1e-9
        self.last_time = now
        if dt <= 0 or dt > 0.5:
            return
        v, w = self.latest_v, self.latest_w
        if self.odom_noise:
            moving = abs(v) > 1e-3 or abs(w) > 1e-3
            v = v * self.v_scale + (self.rng.normal(0, self.v_sigma) if moving else 0.0)
            w = w * self.w_scale + (self.w_bias + self.rng.normal(0, self.w_sigma) if moving else 0.0)
        self.ekf.predict(v, w, dt)
        for odo in (self.odo, self.odo_raw):
            self.integrate(odo, v, w, dt)

    @staticmethod
    def integrate(odo, v, w, dt):
        # dead-reckoning
        th = odo[2]
        if abs(w) < 1e-6:
            odo[0] += v * dt * math.cos(th)
            odo[1] += v * dt * math.sin(th)
        else:
            r = v / w
            th2 = th + w * dt
            odo[0] += r * (math.sin(th2) - math.sin(th))
            odo[1] += r * (math.cos(th) - math.cos(th2))
            odo[2] = wrap_angle(th2)

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def correct_step(self):
        # cada deteccion se usa UNA vez. Antes el loop (20 Hz) volvia a
        # aplicar la ultima lista aunque no llegara imagen nueva, y si el
        # detector se atrasaba corregia con mediciones viejas.
        dets, self.last_dets = self.last_dets, None
        if dets is None:
            return
        self.visible, self.meas_r = [], {}
        accepted = 0
        for d in dets:
            mid = d.get('id')
            rng = d.get('distance_m')
            yaw = d.get('yaw_deg')
            if mid not in ARUCO_MAP or rng is None or yaw is None:
                continue
            if rng > MAX_USE_RANGE:
                continue
            self.visible.append(mid)
            self.meas_r[mid] = rng

            z_r = rng
            z_b = BEARING_SIGN * math.radians(yaw)
            sigma_r = max(d.get('range_sigma_m', SIGMA_R_FLOOR), SIGMA_R_FLOOR)
            mx, my = ARUCO_MAP[mid]
            if self.ekf.update_landmark(mx, my, z_r, z_b, sigma_r):
                accepted += 1
        if accepted:
            self.good_frames += 1
            self.last_aruco_t = self.now_s()
        else:
            self.good_frames = 0

    def anchor_step(self):
        """Re-ancla la odometria al EKF mientras los ArUco den una pose confiable.

        No basta con ver un marcador: se piden varias imagenes seguidas con
        mediciones aceptadas y covarianza chica, para no copiar una pose que
        el filtro todavia esta corrigiendo."""
        now = self.now_s()
        if now - self.last_aruco_t > ARUCO_LOST_S:
            if self.anchored:
                self.lost_since = self.last_aruco_t
            self.anchored = False
            return
        P = self.ekf.P
        if (self.good_frames < ANCHOR_MIN_FRAMES
                or math.sqrt(max(P[0, 0], P[1, 1])) > ANCHOR_MAX_STD
                or math.sqrt(P[2, 2]) > ANCHOR_MAX_STD_TH):
            return
        if not self.anchored:
            jump = math.hypot(self.ekf.x[0] - self.odo[0], self.ekf.x[1] - self.odo[1])
            self.get_logger().info(
                f'ArUco recuperado tras {now - self.lost_since:.1f} s: '
                f'odometria corregida {jump * 100:.1f} cm')
            self.anchored = True
        self.odo = self.ekf.x.copy()

    def publish_pose(self):
        if not self.ekf.initialized:
            return
        kx, ky, kth = self.ekf.state
        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'odom'
        msg.pose.pose.position.x = kx
        msg.pose.pose.position.y = ky
        msg.pose.pose.orientation.z = math.sin(kth / 2)
        msg.pose.pose.orientation.w = math.cos(kth / 2)
        # covarianza (x, y, yaw) en el bloque 6x6
        P = self.ekf.P
        cov = [0.0] * 36
        cov[0], cov[1], cov[5] = P[0, 0], P[0, 1], P[0, 2]
        cov[6], cov[7], cov[11] = P[1, 0], P[1, 1], P[1, 2]
        cov[30], cov[31], cov[35] = P[2, 0], P[2, 1], P[2, 2]
        msg.pose.covariance = cov
        self.pose_pub.publish(msg)

    def loop(self):
        if not self.ekf.initialized:
            self.init_from_odom()
            return

        self.predict_step()
        self.correct_step()
        self.anchor_step()
        self.publish_pose()

        kx, ky, _ = self.ekf.state
        self.trail_kf.append((kx, ky))
        self.trail_odo.append((self.odo[0], self.odo[1]))
        self.trail_kf = self.trail_kf[-self.MAX_TRAIL:]
        self.trail_odo = self.trail_odo[-self.MAX_TRAIL:]

        if not self.show_view:
            return
        img = draw_map(self.background, self.ekf, tuple(self.odo),
                       self.trail_kf, self.trail_odo, self.visible, self.meas_r,
                       self.anchored)
        cv2.imshow('PoseKalman SIM', img)
        if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27):
            raise KeyboardInterrupt


def main(args=None):
    rclpy.init(args=args)
    node = PoseKalmanSimNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()