#!/usr/bin/env python3
"""Tracks /planned_path via 20 Hz pure-pursuit with rotate-first cornering and smooth cruise speed."""
import math
import time
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Path
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener


def _clamp(val: float, limit: float) -> float:
    return max(-limit, min(limit, val))


class WaypointFollowerNode(Node):
    def __init__(self):
        super().__init__('waypoint_follower_node')

        self.declare_parameter('cruise_speed', 0.50)
        self.declare_parameter('kp_linear', 1.1)
        self.declare_parameter('kp_yaw', 1.6)
        self.declare_parameter('max_yaw_rate', 0.85)
        self.declare_parameter('turn_align_rad', 0.42)
        self.declare_parameter('lookahead_dist', 0.55)
        self.declare_parameter('waypoint_timeout', 6.0)
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('map_frame', 'map')

        self.cruise_speed = float(self.get_parameter('cruise_speed').value)
        self.kp_linear = float(self.get_parameter('kp_linear').value)
        self.kp_yaw = float(self.get_parameter('kp_yaw').value)
        self.max_yaw_rate = float(self.get_parameter('max_yaw_rate').value)
        self.turn_align_rad = float(self.get_parameter('turn_align_rad').value)
        self.lookahead_dist = float(self.get_parameter('lookahead_dist').value)
        self.wp_timeout = float(self.get_parameter('waypoint_timeout').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        self.map_frame = str(self.get_parameter('map_frame').value)

        self.mission_state = 'INIT'
        self.planner_status = 'IDLE'
        self.failsafe_status = 'NOMINAL'
        self.path_pts = []
        self.path_time = None
        self.waypoint = None
        self.wp_time = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(String, '/airmouse/mission_state', self.on_mission, 10)
        self.create_subscription(String, '/planner_status', self.on_planner_status, 10)
        self.create_subscription(String, '/airmouse/failsafe_status', self.on_failsafe, 10)
        self.create_subscription(Path, '/planned_path', self.on_path, 10)
        self.create_subscription(PoseStamped, '/next_waypoint', self.on_waypoint, 10)

        self.cmd_pub = self.create_publisher(Twist, '/airmouse/cmd_vel_nav', 10)
        self.create_timer(0.05, self.control_loop)
        self.get_logger().info(
            f'Waypoint follower started (20 Hz pure-pursuit, cruise={self.cruise_speed:.2f} m/s, '
            f'yaw={self.max_yaw_rate:.2f} rad/s)'
        )

    def _now(self) -> float:
        return time.monotonic()

    def on_mission(self, msg: String):
        new_state = msg.data.strip().upper()
        if new_state != self.mission_state:
            self.mission_state = new_state
            self.path_pts = []
            self.path_time = None
            self.waypoint = None
            self.wp_time = None

    def on_planner_status(self, msg: String):
        self.planner_status = msg.data.strip().upper()

    def on_failsafe(self, msg: String):
        self.failsafe_status = msg.data.strip().upper()

    def on_path(self, msg: Path):
        if len(msg.poses) >= 2:
            self.path_pts = [
                (float(p.pose.position.x), float(p.pose.position.y))
                for p in msg.poses
            ]
            self.path_time = self._now()
        else:
            self.path_pts = []
            self.path_time = None

    def on_waypoint(self, msg: PoseStamped):
        self.waypoint = msg
        self.wp_time = self._now()

    def _select_pure_pursuit_target(self, bx: float, by: float):
        pts = self.path_pts
        n = len(pts)
        # Find closest point along the planned polyline
        closest_i = 0
        closest_d2 = float('inf')
        for i, (px, py) in enumerate(pts):
            d2 = (px - bx) ** 2 + (py - by) ** 2
            if d2 < closest_d2:
                closest_d2 = d2
                closest_i = i

        # Compute remaining path arc length from closest_i to goal
        rem_dist = 0.0
        for i in range(closest_i, n - 1):
            rem_dist += math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])

        # Walk forward by lookahead_dist, stopping cleanly before any >30 deg corner bend
        target_i = min(closest_i + 1, n - 1)
        s = 0.0
        ref_idx = min(closest_i + 3, n - 1)
        h0 = math.atan2(pts[ref_idx][1] - pts[closest_i][1], pts[ref_idx][0] - pts[closest_i][0])
        stopped_at_bend = False
        for i in range(closest_i + 1, n):
            seg = math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
            s += seg
            target_i = i
            if s >= 0.22 and i >= closest_i + 3:
                hi = math.atan2(pts[i][1] - pts[i - 2][1], pts[i][0] - pts[i - 2][0])
                diff = abs(math.atan2(math.sin(hi - h0), math.cos(hi - h0)))
                if diff > math.radians(30.0):
                    target_i = max(closest_i + 1, i - 1)
                    stopped_at_bend = True
                    break
            if s >= self.lookahead_dist:
                break

        return pts[target_i][0], pts[target_i][1], rem_dist, stopped_at_bend

    def control_loop(self):
        if self.mission_state not in ('EXPLORE', 'RETURN_EXIT'):
            return

        cmd = Twist()
        now = self._now()

        if self.failsafe_status == 'ODOM_STALE_HOVER':
            self.cmd_pub.publish(cmd)
            return
        if self.planner_status == 'WAITING_FOR_MAP':
            cmd.angular.z = 0.25
            self.cmd_pub.publish(cmd)
            return
        if self.planner_status == 'VISUAL_SWEEP':
            cmd.angular.z = self.max_yaw_rate * 0.80
            self.cmd_pub.publish(cmd)
            return
        if self.planner_status in (
            'NO_REACHABLE_FRONTIER',
            'START_BLOCKED',
            'RETURN_PATH_BLOCKED',
            'EXIT_REACHED',
            'IDLE',
        ):
            self.cmd_pub.publish(cmd)
            return

        path_fresh = (
            len(self.path_pts) >= 2
            and self.path_time is not None
            and (now - self.path_time) <= self.wp_timeout
        )
        wp_fresh = (
            self.waypoint is not None
            and self.wp_time is not None
            and (now - self.wp_time) <= self.wp_timeout
        )
        if not path_fresh and not wp_fresh:
            self.cmd_pub.publish(cmd)
            return

        try:
            tf = self.tf_buffer.lookup_transform(
                self.map_frame, self.base_frame, Time()
            )
        except Exception:
            self.cmd_pub.publish(cmd)
            return

        bx = float(tf.transform.translation.x)
        by = float(tf.transform.translation.y)
        q = tf.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

        use_path = path_fresh and self.planner_status in ('EXPLORING', 'RETURNING_TO_EXIT')
        if use_path:
            tx, ty, rem_dist, stopped_at_bend = self._select_pure_pursuit_target(bx, by)
        else:
            tx = float(self.waypoint.pose.position.x)
            ty = float(self.waypoint.pose.position.y)
            rem_dist = math.hypot(tx - bx, ty - by)
            stopped_at_bend = False

        dx = tx - bx
        dy = ty - by
        dist_target = math.hypot(dx, dy)

        fwd = math.cos(yaw) * dx + math.sin(yaw) * dy
        left = -math.sin(yaw) * dx + math.cos(yaw) * dy

        # Final precision centering onto the 2ft x 2ft launch pad (omni XY avoids heading spin near 0,0)
        if self.mission_state == 'RETURN_EXIT' and not use_path and rem_dist <= 0.65:
            cmd.linear.x = _clamp(0.95 * fwd, 0.28)
            cmd.linear.y = _clamp(0.95 * left, 0.28)
            cmd.angular.z = 0.0
            self.cmd_pub.publish(cmd)
            return

        heading_err = math.atan2(left, fwd)
        cmd.angular.z = _clamp(self.kp_yaw * heading_err, self.max_yaw_rate)

        # Rotate in place first on sharp (>24 deg) corners so the drone never clips inner walls
        if abs(heading_err) > self.turn_align_rad:
            cmd.linear.x = 0.0
            cmd.linear.y = 0.0
        else:
            turn_scale = max(0.25, math.cos(heading_err))
            if stopped_at_bend or rem_dist < 0.70:
                desired_speed = min(self.cruise_speed, max(0.20, self.kp_linear * rem_dist)) * turn_scale
            else:
                desired_speed = self.cruise_speed * turn_scale
            inv_d = 1.0 / max(dist_target, 1e-3)
            cmd.linear.x = _clamp(desired_speed * fwd * inv_d, self.cruise_speed)
            cmd.linear.y = _clamp(desired_speed * left * inv_d, self.cruise_speed * 0.35)

        self.cmd_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = WaypointFollowerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
