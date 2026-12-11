#!/usr/bin/env python3
"""
qr_detector_sim.py — Detector de QR para la camara simulada del PuzzleBot.

Portado de qr_detector.py (robot real). Cambios para sim:
  - Entrada: sensor_msgs/Image (raw) via cv_bridge, NO CompressedImage.
  - K se lee de /camera/camera_info (la camara perfecta del sim), distorsion = 0.
  - Publica en DOS topics para que TODO el pipeline real funcione sin tocarse:
      * /qr/detections   (formato qr_detector)   -> lo usa qr_alignment_node (pickup, T3)
      * /logo_detections (formato logo_detection) -> lo usa door_align (entrega, T7),
        tratando el QR de la puerta como si fuera el logo. El QR va a la IZQUIERDA
        de la puerta (igual que el logo real), asi que el door_offset de door_align
        sirve sin cambios.

Marcas validas: Emezon / Wolmar / Popsi (mismo WHITELIST que el real).

Sub: /camera/image_raw (Image), /camera/camera_info (CameraInfo), /qr_detector/reset (Bool)
Pub: /qr/detections (String/JSON), /logo_detections (String/JSON)
"""

import json
import math

import cv2
import numpy as np
import rclpy
from rclpy import qos
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import Bool, String
from cv_bridge import CvBridge

BIG_SIZE  = 0.09
SMALL_SIZE = 0.045
SIZE_SPLIT = 0.95
MIN_MARKER_PX = 16.0
PIXEL_NOISE_PX = 1.0
WHITELIST = {'Emezon', 'Wolmar', 'Popsi'}


class QRDetectorSim(Node):
    def __init__(self):
        super().__init__('qr_detector')

        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('info_topic', '/camera/camera_info')
        self.declare_parameter('publish_logo', True)   # tambien publicar /logo_detections
        self.declare_parameter('show_view', False)

        self.image_topic = self.get_parameter('image_topic').value
        self.info_topic  = self.get_parameter('info_topic').value
        self.publish_logo = bool(self.get_parameter('publish_logo').value)
        self.show_view   = bool(self.get_parameter('show_view').value)

        # K se llena con camera_info; D = 0 (sim sin distorsion)
        self.K = None
        self.D = np.zeros((1, 5), dtype=np.float64)
        self.img_w = 0
        self.img_h = 0

        self.bridge = CvBridge()
        self.qr = cv2.QRCodeDetector()

        # tamano (autodetect, igual que el real)
        self.qr_size = BIG_SIZE
        self.size_locked = False
        self.size_dist_buf = []
        self.use_subpix = False
        self._build_obj(self.qr_size)

        self.last_qr_center = None
        self.lock_age = 999
        self.lock_max = 15
        self.lock_radius_px = 140
        self.locked_id = ''
        self.prev_gamma = None
        self.lost_reset = 45
        self._gray = None

        self.create_subscription(CameraInfo, self.info_topic, self._info_cb, 10)
        self.create_subscription(Image, self.image_topic, self.image_cb,
                                 qos.qos_profile_sensor_data)
        self.create_subscription(Bool, '/qr_detector/reset', self._reset_cb, 10)

        self.pub = self.create_publisher(String, '/qr/detections', 10)
        self.pub_logo = self.create_publisher(String, '/logo_detections', 10)

        if self.show_view:
            cv2.namedWindow('qr_detector_sim', cv2.WINDOW_NORMAL)
        self.get_logger().info('qr_detector_sim listo (esperando camera_info)')

    # ---------- camera_info ----------
    def _info_cb(self, msg: CameraInfo):
        if self.K is None:
            self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
            self.img_w, self.img_h = msg.width, msg.height
            self.get_logger().info(
                f'K recibida: fx={self.K[0,0]:.1f} cx={self.K[0,2]:.1f} '
                f'{self.img_w}x{self.img_h}')

    # ---------- utilidades (identicas al real) ----------
    def _build_obj(self, size):
        h = size / 2.0
        self.qr_size = size
        self.obj_pts = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]],
                                dtype=np.float32)

    def _reset_cb(self, msg):
        if msg.data:
            self._reset_size()
            self.last_qr_center = None
            self.lock_age = 999
            self.locked_id = ''
            self.prev_gamma = None

    def _reset_size(self):
        self._build_obj(BIG_SIZE)
        self.size_locked = False
        self.use_subpix = False
        self.size_dist_buf = []

    @staticmethod
    def _wrap(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    def _ang_diff(self, a, b):
        return abs(self._wrap(a - b))

    def _gamma_rad(self, rvec):
        R, _ = cv2.Rodrigues(rvec)
        return self._wrap(math.atan2(R[0, 2], R[2, 2]) + math.pi)

    def _decode_roi(self, gray, pts):
        try:
            p = np.asarray(pts, np.float32).reshape(-1, 2)[:4]
            S, pad = 320, 40
            dst = np.array([[pad, pad], [S - pad, pad], [S - pad, S - pad], [pad, S - pad]], np.float32)
            warp = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(p, dst), (S, S),
                                       flags=cv2.INTER_CUBIC, borderValue=255)
            txt, _, _ = self.qr.detectAndDecode(warp)
            return txt.strip()
        except Exception:
            return ''

    def _gather(self, gray):
        cands = []
        try:
            retval, infos, points, _ = self.qr.detectAndDecodeMulti(gray)
            if retval and points is not None:
                for i in range(len(points)):
                    pts_i = np.asarray(points[i], dtype=np.float64).reshape(-1, 2)
                    if pts_i.shape[0] < 4:
                        continue
                    text = infos[i] if (infos is not None and i < len(infos)) else ''
                    cands.append((text.strip(), pts_i[:4], pts_i[:4].mean(axis=0)))
        except Exception as e:
            self.get_logger().warn(f'detect: {e}', throttle_duration_sec=1.0)
        return cands

    def _decoded_whitelist(self, gray, cands):
        out, seen = [], []
        for text, pts_i, center in cands:
            if text in WHITELIST:
                out.append((text, pts_i, center)); seen.append(center)
        order = cands
        if self.last_qr_center is not None:
            order = sorted(cands, key=lambda c: float(np.linalg.norm(c[2] - self.last_qr_center)))
        for _t, pts_i, center in order:
            if any(np.linalg.norm(center - c) < 5 for c in seen):
                continue
            txt = self._decode_roi(gray, pts_i)
            if txt in WHITELIST:
                out.append((txt, pts_i, center)); seen.append(center)
        return out

    # ---------- pose (identica al real, D=0) ----------
    def compute_pose(self, img_pts, update_gamma):
        img_pts = np.asarray(img_pts, np.float32).reshape(4, 2)
        if self.use_subpix and self._gray is not None:
            try:
                ref = img_pts.reshape(-1, 1, 2).copy()
                cv2.cornerSubPix(self._gray, ref, (5, 5), (-1, -1),
                                 (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
                img_pts = ref.reshape(4, 2)
            except Exception:
                pass
        edge = (np.linalg.norm(img_pts[2] - img_pts[1]) +
                np.linalg.norm(img_pts[0] - img_pts[3])) / 2.0
        if edge < MIN_MARKER_PX:
            return None
        try:
            n, rvecs, tvecs, reproj = cv2.solvePnPGeneric(
                self.obj_pts, img_pts, self.K, self.D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        except Exception:
            return None
        if n == 0:
            return None
        if n >= 2 and self.prev_gamma is not None:
            g = [self._gamma_rad(rvecs[i]) for i in range(n)]
            best_i = min(range(n), key=lambda i: self._ang_diff(g[i], self.prev_gamma))
        else:
            best_i = int(np.argmin(np.array(reproj).ravel()))
        rvec, tvec = rvecs[best_i], tvecs[best_i]
        R, _ = cv2.Rodrigues(rvec)
        gamma = self._gamma_rad(rvec)
        if update_gamma:
            self.prev_gamma = gamma

        t = tvec.reshape(3)
        tx, tz = float(t[0]), float(t[2])
        dist = math.hypot(tx, tz)
        bearing = math.atan2(tx, tz)
        nrm = R[:, 2].astype(float)
        if (nrm[0] * (-tx) + nrm[2] * (-tz)) < 0:
            nrm = -nrm
        nx, nz = nrm[0], nrm[2]
        ln = math.hypot(nx, nz) + 1e-9
        nx, nz = nx / ln, nz / ln
        psi = math.atan2(-nx, -nz)
        e_lat = (-tx * nz + tz * nx)
        fx = self.K[0, 0]
        range_sigma = (dist ** 2) / (fx * self.qr_size) * PIXEL_NOISE_PX
        return dict(dist=dist, bearing=bearing, gamma=gamma, psi=psi, e_lat=e_lat,
                    tx=tx, tz=tz, nx=nx, nz=nz, range_sigma=range_sigma,
                    rvec=rvec, tvec=tvec, pts=img_pts)

    def _maybe_lock_size(self, dist, fresh):
        if self.size_locked or not fresh:
            return
        self.size_dist_buf.append(dist)
        if len(self.size_dist_buf) >= 5:
            d = float(np.median(self.size_dist_buf))
            chico = d > SIZE_SPLIT
            self._build_obj(SMALL_SIZE if chico else BIG_SIZE)
            self.use_subpix = chico
            self.size_locked = True
            self.size_dist_buf = []

    def _entry(self, qid, pose, fresh, locked):
        size_tag = 'small' if self.qr_size < BIG_SIZE else 'big'
        f = lambda v: round(float(v), 4)
        return {
            'id': qid, 'dist': f(pose['dist']),
            'bearing_deg': round(math.degrees(pose['bearing']), 2),
            'psi_deg': round(math.degrees(pose['psi']), 2),
            'e_lat': f(pose['e_lat']), 'gamma_deg': round(math.degrees(pose['gamma']), 2),
            'tx': f(pose['tx']), 'tz': f(pose['tz']), 'nx': f(pose['nx']), 'nz': f(pose['nz']),
            'distance_m': f(pose['dist']), 'yaw_deg': round(math.degrees(pose['bearing']), 2),
            'range_sigma_m': f(pose['range_sigma']), 'size': size_tag,
            'size_m': float(self.qr_size), 'corners': pose['pts'].tolist(),
            'img_w': int(self.img_w), 'img_h': int(self.img_h),
            'fresh': bool(fresh), 'locked': bool(locked),
        }

    # ---------- formato /logo_detections (para door_align) ----------
    def _logo_detection(self, qid, pose):
        pts = pose['pts']
        x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
        cx_box = (x1 + x2) / 2.0
        cy_box = (y1 + y2) / 2.0
        cx = self.K[0, 2]
        offset = cx_box - cx
        return {
            'class_id': 0,
            'class_name': qid,                  # Emezon / Wolmar / Popsi
            'confidence': 0.99,                 # el QR decodifica con certeza
            'bbox': {'x1': int(x1), 'y1': int(y1), 'x2': int(x2), 'y2': int(y2)},
            'center': {'x': round(cx_box, 2), 'y': round(cy_box, 2)},
            'offset_from_center_x': round(offset, 2),
            'abs_offset_from_center_x': round(abs(offset), 2),
            'distance_m': round(pose['dist'], 4),
            'yaw_deg': round(math.degrees(pose['bearing']), 2),
        }

    def _publish_logo(self, qrs_poses):
        dets = [self._logo_detection(qid, p) for qid, p in qrs_poses]
        sel = None
        if dets:
            closest = min(dets, key=lambda d: d['abs_offset_from_center_x'])
            sel = closest['class_name']
        out = {
            'detected_count': len(dets), 'detections': dets,
            'center_selected_logo': sel, 'center_selected_confidence': 0.99 if sel else 0.0,
            'stable_logo': sel, 'stable_confidence_avg': 0.99 if sel else 0.0,
            'stable_count': len(dets), 'window_size': 1,
            'decision_confirmed': sel is not None,
        }
        m = String(); m.data = json.dumps(out)
        self.pub_logo.publish(m)

    # ---------- loop ----------
    def image_cb(self, msg: Image):
        if self.K is None:
            return
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f'cv_bridge: {e}')
            return
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._gray = gray

        cands = self._gather(gray)
        decoded = self._decoded_whitelist(gray, cands)

        qrs, qrs_poses = [], []

        if decoded:
            self.lock_age = 0
            if self.last_qr_center is not None:
                decoded.sort(key=lambda c: float(np.linalg.norm(c[2] - self.last_qr_center)))
            lk_id, lk_pts, lk_center = decoded[0]
            self.last_qr_center = lk_center
            self.locked_id = lk_id
            for qid, pts_i, center in decoded:
                is_locked = (qid == lk_id and np.allclose(center, lk_center))
                pose = self.compute_pose(pts_i, update_gamma=is_locked)
                if pose is None:
                    continue
                if is_locked:
                    self._maybe_lock_size(pose['dist'], fresh=True)
                qrs.append(self._entry(qid, pose, fresh=True, locked=is_locked))
                qrs_poses.append((qid, pose))
        else:
            self.lock_age += 1
            if self.lock_age >= self.lost_reset:
                self._reset_size()
                self.locked_id = ''
                self.last_qr_center = None
                self.prev_gamma = None

        out = String()
        out.data = json.dumps({'locked_id': self.locked_id, 'qrs': qrs})
        self.pub.publish(out)

        if self.publish_logo:
            self._publish_logo(qrs_poses)

        if self.show_view:
            for q in qrs:
                p = np.array(q['corners'], np.int32)
                cv2.polylines(frame, [p], True, (0, 255, 0), 2)
                cv2.putText(frame, f"{q['id']} {q['dist']:.2f}m", tuple(p[0]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.imshow('qr_detector_sim', frame)
            cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = QRDetectorSim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.show_view:
            cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
