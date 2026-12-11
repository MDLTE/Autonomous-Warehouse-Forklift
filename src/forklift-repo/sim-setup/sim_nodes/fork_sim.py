#!/usr/bin/env python3
"""
fork_sim.py — Horquilla falsa para simulacion.

En sim no hay horquilla fisica. qr_alignment_node y door_align mandan comandos
de horquilla y esperan confirmacion antes de seguir. Este nodo responde DONE
tras un retardo corto para no romper el flujo.

Escucha:
  /fork_cmd_name   (String)  — nombre del comando (door_align + qr_alignment)
  /forklift/insert (Bool)    — insertar (qr_alignment)
Responde (tras delay):
  /fork_status     (String)  -> "DONE:<cmd>"   (lo esperan ambos nodos)
  /forklift/done   (Bool)    -> True           (lo espera qr_alignment)
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String


class ForkSim(Node):
    def __init__(self):
        super().__init__('fork_sim')
        self.declare_parameter('delay_s', 1.5)
        self.delay = float(self.get_parameter('delay_s').value)

        self.pub_status = self.create_publisher(String, '/fork_status', 10)
        self.pub_done   = self.create_publisher(Bool, '/forklift/done', 10)

        self.create_subscription(String, '/fork_cmd_name', self._cmd_cb, 10)
        self.create_subscription(Bool, '/forklift/insert', self._insert_cb, 10)

        self._pending = None
        self._timer = None
        self.get_logger().info(f'fork_sim listo (delay {self.delay}s)')

    def _arm(self, name):
        self._pending = name
        if self._timer is not None:
            self._timer.cancel()
        self._timer = self.create_timer(self.delay, self._fire)
        self.get_logger().info(f'[fork] "{name}" -> DONE en {self.delay}s')

    def _cmd_cb(self, msg):
        self._arm(msg.data.strip() or 'cmd')

    def _insert_cb(self, msg):
        if msg.data:
            self._arm('insert')

    def _fire(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        name = self._pending or 'cmd'
        self.pub_status.publish(String(data=f'DONE:{name}'))
        self.pub_done.publish(Bool(data=True))
        self.get_logger().info(f'[fork] DONE:{name}')
        self._pending = None


def main(args=None):
    rclpy.init(args=args)
    node = ForkSim()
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
