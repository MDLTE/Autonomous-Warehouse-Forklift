#!/usr/bin/env python3
"""
mission_manager.py
Manda metas a nav_node_sim una por una (/nav_goal_pose) y avanza cuando la
navegacion confirma la llegada.

Antes avanzaba cuando /nav_state decia IDLE, pero justo despues de mandar una
meta llegaba un IDLE viejo y se brincaba puntos. Ahora espera el evento de
/nav_status: AREA_REACHED (llego) o NO_PATH (no hubo ruta -> siguiente).

Parametros:
  route   : 'tour' (recorrido por la arena) o 'docks' (las 3 puertas)
  loop    : true = repite la ruta al terminar
  start_delay_s : espera antes de la primera meta (que el EKF arranque)
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point
from std_msgs.msg import String

# Puntos de la arena (mismas coordenadas que el robot real). Estan elegidos
# para pasar frente a la mayoria de los ArUco y por los corredores del A*.
ROUTES = {
    'tour': [
        ('CENTER_BOT', 1.92, 0.95),
        ('SHELF_R',    2.94, 3.14),
        ('CONVEYORS',  2.41, 3.96),
        ('SHELF_L',    0.56, 2.90),
        ('HOME',       0.35, 0.35),
    ],
    'docks': [
        ('D2', 2.03, 0.55),
        ('D3', 2.53, 0.61),
        ('D4', 2.94, 0.59),
        ('HOME', 0.35, 0.35),
    ],
}


class MissionManager(Node):

    def __init__(self):
        super().__init__('mission_manager')
        self.declare_parameter('route', 'tour')
        self.declare_parameter('loop', False)
        self.declare_parameter('start_delay_s', 5.0)
        self.declare_parameter('goal_timeout_s', 120.0)

        route = str(self.get_parameter('route').value)
        if route not in ROUTES:
            self.get_logger().warn(f'Ruta "{route}" no existe, uso "tour". Opciones: {list(ROUTES)}')
            route = 'tour'
        self.waypoints = ROUTES[route]
        self.loop = bool(self.get_parameter('loop').value)
        self.start_delay = float(self.get_parameter('start_delay_s').value)
        self.goal_timeout = float(self.get_parameter('goal_timeout_s').value)

        self.goal_pub = self.create_publisher(Point, '/nav_goal_pose', 10)
        self.create_subscription(String, '/nav_status', self.status_cb, 10)
        self.create_subscription(String, '/nav_state', self.state_cb, 10)

        self.nav_alive = False
        self.wp_idx = 0
        self.waiting = False
        self.sent_at = None
        self.t0 = self.get_clock().now()
        self.done = False

        self.create_timer(0.5, self.mission_loop)
        names = ' -> '.join(n for n, _, _ in self.waypoints)
        self.get_logger().info(f'Mision "{route}" ({len(self.waypoints)} puntos): {names}')

    # nav_node_sim publica /nav_state cada ciclo: sirve para saber que ya esta vivo
    def state_cb(self, msg: String):
        self.nav_alive = True

    def status_cb(self, msg: String):
        status = msg.data.strip()
        if not self.waiting:
            return
        name = self.waypoints[self.wp_idx][0]
        if status == 'AREA_REACHED':
            self.get_logger().info(f'Llego a {name}')
            self.advance()
        elif status == 'NO_PATH':
            self.get_logger().warn(f'Sin ruta a {name}, paso al siguiente')
            self.advance()

    def advance(self):
        self.waiting = False
        self.wp_idx += 1
        if self.wp_idx >= len(self.waypoints):
            if self.loop:
                self.wp_idx = 0
            else:
                self.done = True
                self.get_logger().info('Mision completa')

    def send_waypoint(self):
        name, wx, wy = self.waypoints[self.wp_idx]
        msg = Point(x=float(wx), y=float(wy), z=0.0)
        self.goal_pub.publish(msg)
        self.waiting = True
        self.sent_at = self.get_clock().now()
        self.get_logger().info(
            f'Meta {self.wp_idx + 1}/{len(self.waypoints)}: {name} ({wx:.2f}, {wy:.2f})')

    def mission_loop(self):
        if self.done or not self.nav_alive:
            return
        elapsed = (self.get_clock().now() - self.t0).nanoseconds * 1e-9
        if elapsed < self.start_delay:
            return
        if not self.waiting:
            self.send_waypoint()
            return
        waited = (self.get_clock().now() - self.sent_at).nanoseconds * 1e-9
        if waited > self.goal_timeout:
            self.get_logger().warn('Tiempo agotado para esta meta, paso a la siguiente')
            self.advance()


def main(args=None):
    rclpy.init(args=args)
    node = MissionManager()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
