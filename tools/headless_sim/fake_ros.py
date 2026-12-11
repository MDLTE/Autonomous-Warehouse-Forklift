"""Dobles minimos de rclpy y de los mensajes para correr los nodos sin ROS.

Bus de topicos con cola, reloj simulado, timers y parametros por nodo.
Solo implementa lo que usan nav_node_sim, poseKalmanSim y mission_manager.
"""
import sys
import types

SIM = types.SimpleNamespace(t=0.0, queue=[], subs={}, timers=[], params={}, log=[])
SRC = None


# ── mensajes ────────────────────────────────────────────────────────
class _M:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


class Time(_M):
    def __init__(self, sec=0, nanosec=0):
        self.sec, self.nanosec = sec, nanosec


class Header(_M):
    def __init__(self):
        self.stamp, self.frame_id = Time(), ''


class Vector3(_M):
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z


Point = Vector3


class Quaternion(_M):
    def __init__(self, x=0.0, y=0.0, z=0.0, w=1.0):
        self.x, self.y, self.z, self.w = x, y, z, w


class Pose(_M):
    def __init__(self):
        self.position, self.orientation = Point(), Quaternion()


class PoseWithCovariance(_M):
    def __init__(self):
        self.pose, self.covariance = Pose(), [0.0] * 36


class Twist(_M):
    def __init__(self):
        self.linear, self.angular = Vector3(), Vector3()


class TwistWithCovariance(_M):
    def __init__(self):
        self.twist, self.covariance = Twist(), [0.0] * 36


class Odometry(_M):
    def __init__(self):
        self.header, self.child_frame_id = Header(), ''
        self.pose, self.twist = PoseWithCovariance(), TwistWithCovariance()


class String(_M):
    def __init__(self, data=''):
        self.data = data


class Bool(_M):
    def __init__(self, data=False):
        self.data = data


class Float32(_M):
    def __init__(self, data=0.0):
        self.data = data


class LaserScan(_M):
    def __init__(self):
        self.header = Header()
        self.angle_min = self.angle_max = self.angle_increment = 0.0
        self.range_min = self.range_max = 0.0
        self.ranges = []


class Image(_M):
    pass


class CameraInfo(_M):
    pass


class CompressedImage(_M):
    pass


# ── rclpy ───────────────────────────────────────────────────────────
class _Duration:
    def __init__(self, ns):
        self.nanoseconds = ns


class _Stamp:
    def __init__(self, t):
        self.nanoseconds = int(round(t * 1e9))

    def __sub__(self, o):
        return _Duration(self.nanoseconds - o.nanoseconds)

    def to_msg(self):
        return Time(self.nanoseconds // 10**9, self.nanoseconds % 10**9)


class _Clock:
    def now(self):
        return _Stamp(SIM.t)


class _Logger:
    def __init__(self, name):
        self.name, self._last = name, {}

    def _emit(self, lvl, msg, throttle_duration_sec=None, **_):
        if throttle_duration_sec:
            k = (lvl, msg)
            if SIM.t - self._last.get(k, -1e9) < throttle_duration_sec:
                return
            self._last[k] = SIM.t
        SIM.log.append((SIM.t, self.name, lvl, str(msg)))

    def info(self, m, **k): self._emit('INFO', m, **k)
    def warn(self, m, **k): self._emit('WARN', m, **k)
    warning = warn
    def error(self, m, **k): self._emit('ERROR', m, **k)
    def debug(self, m, **k): pass


class _Param:
    def __init__(self, v):
        self.value = v


class _Pub:
    def __init__(self, topic):
        self.topic = topic

    def publish(self, msg):
        SIM.queue.append((self.topic, msg))


class Node:
    def __init__(self, name, **_):
        self._name = name
        self._params = {}
        self._log = _Logger(name)

    def declare_parameter(self, name, default=None, *a, **k):
        ov = SIM.params.get(self._name, {})
        self._params[name] = ov.get(name, default)
        return _Param(self._params[name])

    def get_parameter(self, name):
        return _Param(self._params.get(name))

    def create_publisher(self, _type, topic, *_a, **_k):
        return _Pub(topic)

    def create_subscription(self, _type, topic, cb, *_a, **_k):
        SIM.subs.setdefault(topic, []).append(cb)
        return (topic, cb)

    def destroy_subscription(self, h):
        SIM.subs[h[0]].remove(h[1])

    def create_timer(self, period, cb):
        SIM.timers.append([SIM.t + period, period, cb])

    def get_logger(self):
        return self._log

    def get_clock(self):
        return _Clock()

    def get_name(self):
        return self._name

    def destroy_node(self):
        pass


def _mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def install(src_dir):
    global SRC
    SRC = src_dir
    qos = _mod('rclpy.qos', qos_profile_sensor_data=10,
               QoSProfile=lambda **k: 10,
               QoSReliabilityPolicy=types.SimpleNamespace(BEST_EFFORT=1, RELIABLE=2),
               QoSHistoryPolicy=types.SimpleNamespace(KEEP_LAST=1),
               QoSDurabilityPolicy=types.SimpleNamespace(VOLATILE=1, TRANSIENT_LOCAL=2))
    _mod('rclpy', init=lambda **k: None, ok=lambda: True, shutdown=lambda: None,
         spin=lambda n: None, qos=qos)
    _mod('rclpy.node', Node=Node)
    sys.modules['rclpy'].node = sys.modules['rclpy.node']
    _mod('geometry_msgs'); _mod('geometry_msgs.msg', Twist=Twist, Point=Point, Vector3=Vector3,
                                 Quaternion=Quaternion, Pose=Pose)
    _mod('std_msgs'); _mod('std_msgs.msg', String=String, Bool=Bool, Float32=Float32)
    _mod('nav_msgs'); _mod('nav_msgs.msg', Odometry=Odometry)
    _mod('sensor_msgs'); _mod('sensor_msgs.msg', LaserScan=LaserScan, Image=Image,
                               CameraInfo=CameraInfo, CompressedImage=CompressedImage)
    _mod('cv_bridge', CvBridge=lambda: None)
    import os
    _mod('ament_index_python'); _mod('ament_index_python.packages',
                                     get_package_share_directory=lambda p: os.path.join(SRC, p))


def deliver():
    """Entrega todo lo que esta en cola (puede generar mas mensajes)."""
    n = 0
    while SIM.queue and n < 10000:
        topic, msg = SIM.queue.pop(0)
        for cb in list(SIM.subs.get(topic, [])):
            cb(msg)
        n += 1


def tick_timers():
    for t in SIM.timers:
        while t[0] <= SIM.t + 1e-9:
            t[0] += t[1]
            t[2]()
            deliver()
