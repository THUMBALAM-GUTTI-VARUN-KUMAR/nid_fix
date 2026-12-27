#!/usr/bin/env python3
"""Mission state machine:
INIT -> TAKEOFF -> EXPLORE -> RETURN_EXIT -> LAND -> DONE

It publishes the current state so the other nodes know what to do.
It sends velocity ONLY during TAKEOFF and LAND; the path planner sends
velocity during EXPLORE and RETURN_EXIT.
"""
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Bool, Int32, String


class MissionManagerNode(Node):
    def __init__(self):
        super().__init__('mission_manager_node')

        def p(name, default):
            return self.declare_parameter(name, default).value

        self.takeoff_height = p('takeoff_height', 1.2)
        self.climb_speed = p('climb_speed', 0.3)
        self.land_speed = p('land_speed', 0.25)
        self.survivor_target = p('survivor_target', 6)
        self.explore_limit = p('explore_time_limit', 600.0)
        self.takeoff_limit = p('takeoff_time_limit', 15.0)
        self.return_limit = p('return_time_limit', 180.0)
        self.land_limit = p('land_time_limit', 20.0)
        self.home_radius = p('home_radius', 0.20)
        self.timeout = float(p('odom_timeout', 3.5))
        self.odom_land_timeout = float(p('odom_land_timeout', 8.0))
        self.comm_loss_timeout = float(p('comm_loss_timeout', 15.0))
        self.enable_comm_loss_failsafe = bool(p('enable_comm_loss_failsafe', True))
        self.geofence_breach_timeout = float(p('geofence_breach_timeout', 2.0))

        self.state = 'INIT'
        self.state_since = None
        self.position = None  # (x, y, z), z is UP
        self.home = None
        self.odom_wall_time = None
        self.odom_stale_hover = False
        self.start = False
        self.abort = False
        self.recall = False
        self.low_battery = False
        self.survivors = 0
        self.planner_status = 'IDLE'
        self.no_frontier_since = None
        self.gcs_link_seen = False
        self.gcs_link_ok = True
        self.gcs_lost_since = None
        self.geofence_breach_since = None
        self.failsafe_status = 'NOMINAL'

        self.create_subscription(
            Odometry, p('odom_topic', '/odom'),
            self.on_odom, 10)
        self.create_subscription(Bool, '/airmouse/start', self.on_start, 10)
        self.create_subscription(Bool, '/airmouse/abort', self.on_abort, 10)
        self.create_subscription(Bool, '/airmouse/recall', self.on_recall, 10)
        self.create_subscription(Bool, '/airmouse/low_battery', self.on_battery, 10)
        self.create_subscription(Bool, '/airmouse/gcs_link_ok', self.on_gcs_link, 10)
        self.create_subscription(Bool, '/airmouse/geofence_breach', self.on_geofence_breach, 10)
        self.create_subscription(Int32, '/airmouse/survivor_count', self.on_survivors, 10)
        self.create_subscription(String, '/planner_status', self.on_planner_status, 10)

        self.state_pub = self.create_publisher(String, '/airmouse/mission_state', 10)
        self.failsafe_pub = self.create_publisher(String, '/airmouse/failsafe_status', 10)
        self.land_now_pub = self.create_publisher(Bool, '/airmouse/land_now', 10)
        self.cmd_pub = self.create_publisher(
            Twist, p('cmd_topic', '/airmouse/cmd_vel_nav'), 10)

        self.create_timer(0.1, self.step)  # 10 times per second
        self.get_logger().info(
            f'Mission manager started: waiting in INIT (home_radius={self.home_radius:.2f}m, '
            f'comm_loss_timeout={self.comm_loss_timeout:.1f}s)'
        )

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def on_odom(self, msg):
        pos = msg.pose.pose.position
        self.position = (pos.x, pos.y, pos.z)
        self.odom_wall_time = time.monotonic()
        if self.odom_stale_hover:
            self.odom_stale_hover = False
            if self.failsafe_status == 'ODOM_STALE_HOVER':
                self.failsafe_status = 'NOMINAL'
            self.get_logger().info('Odometry stream recovered — resuming mission')

    def on_start(self, msg):
        # Only accepted while waiting, so an early or repeated press is harmless
        if self.state == 'INIT' and msg.data:
            self.start = True

    def on_abort(self, msg):
        if msg.data:
            self.abort = True
            self.failsafe_status = 'EMERGENCY_STOP'

    def on_recall(self, msg):
        if msg.data:
            self.recall = True
            if self.failsafe_status == 'NOMINAL':
                self.failsafe_status = 'RECALL'

    def on_battery(self, msg):
        if msg.data:
            self.low_battery = True
            if self.failsafe_status == 'NOMINAL':
                self.failsafe_status = 'LOW_BATTERY'

    def on_gcs_link(self, msg):
        now_w = time.monotonic()
        if msg.data:
            was_lost = not self.gcs_link_ok
            self.gcs_link_seen = True
            self.gcs_link_ok = True
            self.gcs_lost_since = None
            if was_lost:
                self.get_logger().info('GCS communication link recovered')
        else:
            if self.gcs_link_seen:
                self.gcs_link_ok = False
                if self.gcs_lost_since is None:
                    self.gcs_lost_since = now_w

    def on_geofence_breach(self, msg):
        now_w = time.monotonic()
        if msg.data:
            if self.geofence_breach_since is None:
                self.geofence_breach_since = now_w
        else:
            self.geofence_breach_since = None

    def on_planner_status(self, msg):
        self.planner_status = msg.data.strip().upper()

    def on_survivors(self, msg):
        self.survivors = msg.data

    def change(self, new_state, reason):
        self.get_logger().info(f'{self.state} -> {new_state} ({reason})')
        self.state = new_state
        self.state_since = self.now()

    def step(self):
        if self.state_since is None:
            self.state_since = self.now()
        elapsed = self.now() - self.state_since
        now_w = time.monotonic()
        odom_age = (now_w - self.odom_wall_time) if self.odom_wall_time is not None else float('inf')
        odom_ok = odom_age <= self.timeout
        odom_dead = odom_age > self.odom_land_timeout
        flying = self.state in ('TAKEOFF', 'EXPLORE', 'RETURN_EXIT')
        height = (self.position[2] - self.home[2]) if (self.home is not None and self.position is not None) else 0.0

        comm_lost = (
            self.enable_comm_loss_failsafe
            and self.gcs_link_seen
            and not self.gcs_link_ok
            and self.gcs_lost_since is not None
            and (now_w - self.gcs_lost_since) >= self.comm_loss_timeout
        )
        geofence_persisted = (
            self.geofence_breach_since is not None
            and (now_w - self.geofence_breach_since) >= self.geofence_breach_timeout
        )

        # Emergencies are checked first
        if flying and self.abort:
            self.failsafe_status = 'EMERGENCY_STOP'
            self.land_now_pub.publish(Bool(data=True))
            self.change('LAND', 'emergency stop / abort requested')
        elif flying and odom_dead:
            self.failsafe_status = 'ODOM_LOST'
            self.land_now_pub.publish(Bool(data=True))
            self.change('LAND', f'position data lost for {odom_age:.1f}s')
        elif flying and not odom_ok:
            # Brief transient odom gap (e.g. SLAM spike) -> hold hover safely and auto-resume!
            if not self.odom_stale_hover:
                self.odom_stale_hover = True
                if self.failsafe_status == 'NOMINAL':
                    self.failsafe_status = 'ODOM_STALE_HOVER'
                self.get_logger().warn(
                    f'Transient odometry gap ({odom_age:.1f}s) — holding hover until stream recovers'
                )
            self.state_pub.publish(String(data=self.state))
            self.failsafe_pub.publish(String(data=self.failsafe_status))
            self.cmd_pub.publish(Twist())
            return

        elif self.state == 'INIT':
            if self.start and odom_ok and not self.low_battery and not self.abort:
                self.home = self.position
                self.recall = False
                self.failsafe_status = 'NOMINAL'
                self.change('TAKEOFF', 'start received')
            elif self.start:
                self.get_logger().warn(
                    'Cannot start: need odometry, good battery, no abort')
                self.start = False

        elif self.state == 'TAKEOFF':
            if self.low_battery:
                self.failsafe_status = 'LOW_BATTERY'
                self.change('LAND', 'low battery')
            elif self.recall:
                self.failsafe_status = 'RECALL'
                self.change('LAND', 'emergency recall during takeoff')
            elif comm_lost:
                self.failsafe_status = 'COMM_LOSS_RTH'
                self.change('LAND', 'comm loss during takeoff')
            elif height >= self.takeoff_height - 0.1:
                self.change('EXPLORE', 'reached height')
            elif elapsed > self.takeoff_limit:
                self.change('LAND', 'takeoff took too long')

        elif self.state == 'EXPLORE':
            if self.planner_status == 'NO_REACHABLE_FRONTIER':
                if self.no_frontier_since is None:
                    self.no_frontier_since = self.now()
            else:
                self.no_frontier_since = None
            no_frontier_held = (
                self.no_frontier_since is not None
                and (self.now() - self.no_frontier_since) >= 12.0
            )
            if self.low_battery:
                self.failsafe_status = 'LOW_BATTERY'
                self.change('RETURN_EXIT', 'low battery failsafe')
            elif self.recall:
                self.failsafe_status = 'RECALL'
                self.change('RETURN_EXIT', 'emergency recall requested')
            elif comm_lost:
                self.failsafe_status = 'COMM_LOSS_RTH'
                self.change('RETURN_EXIT', 'comm-loss recovery -> returning to exit')
            elif geofence_persisted:
                self.failsafe_status = 'GEOFENCE_BREACH'
                self.change('RETURN_EXIT', 'persistent geofence breach -> returning to exit')
            elif self.survivors >= self.survivor_target:
                self.change('RETURN_EXIT', 'all survivors found')
            elif no_frontier_held and elapsed > 20.0:
                self.change('RETURN_EXIT', 'all frontiers explored')
            elif elapsed > self.explore_limit:
                self.change('RETURN_EXIT', 'time limit')

        elif self.state == 'RETURN_EXIT':
            away = math.dist(self.position[:2], self.home[:2])
            if away <= self.home_radius or (self.planner_status == 'EXIT_REACHED' and away <= max(0.25, self.home_radius + 0.05)):
                self.change('LAND', f'back at launch pad (err={away:.2f}m)')
            elif elapsed > self.return_limit:
                self.change('LAND', 'return took too long')

        elif self.state == 'LAND':
            if odom_ok and height <= 0.15:
                self.change('DONE', 'on the ground')
            elif elapsed > self.land_limit:
                self.change('DONE', 'landing time limit')

        self.publish()

    def publish(self):
        self.state_pub.publish(String(data=self.state))
        self.failsafe_pub.publish(String(data=self.failsafe_status))
        if self.state in ('INIT', 'TAKEOFF', 'LAND', 'DONE'):
            cmd = Twist()
            if self.state == 'TAKEOFF':
                cmd.linear.z = self.climb_speed
            elif self.state == 'LAND':
                cmd.linear.z = -self.land_speed
            self.cmd_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = MissionManagerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
