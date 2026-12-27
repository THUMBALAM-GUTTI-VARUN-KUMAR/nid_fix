#!/usr/bin/env python3
"""Safety filter with smooth damped corridor centering, 360-deg guard shield, and forward lane check."""
import math
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String


def scan_to_points(ranges, angle_min, angle_increment, min_valid, max_valid):
    points = []
    for i, r in enumerate(ranges):
        if not math.isfinite(r) or r < min_valid or r > max_valid:
            continue
        a = angle_min + i * angle_increment
        points.append((r * math.cos(a), r * math.sin(a)))
    return points


def distance_ahead(points, vx, vy, half_width):
    heading = math.atan2(vy, vx)
    c, s = math.cos(heading), math.sin(heading)
    nearest = math.inf
    for x, y in points:
        forward = x * c + y * s
        sideways = -x * s + y * c
        if forward > 0.0 and abs(sideways) <= half_width:
            nearest = min(nearest, forward)
    return nearest


def speed_scale(distance, stop_distance, slow_distance):
    if distance <= stop_distance:
        return 0.0
    if distance >= slow_distance:
        return 1.0
    return (distance - stop_distance) / (slow_distance - stop_distance)


def freer_side(points):
    def room(sign):
        d = [math.hypot(x, y) for x, y in points
             if math.radians(45) < sign * math.atan2(y, x) < math.radians(135)]
        return min(d) if d else math.inf
    return 1.0 if room(1) >= room(-1) else -1.0


class ObstacleAvoidanceNode(Node):
    def __init__(self):
        super().__init__('obstacle_avoidance_node')

        def p(name, default):
            return self.declare_parameter(name, default).value

        self.stop_distance = p('stop_distance', 0.60)
        self.slow_distance = p('slow_distance', 1.15)
        self.half_width = p('lane_half_width', 0.34)
        self.min_valid = p('self_filter_range', 0.18)
        self.max_speed = p('cruise_speed', 0.25)
        self.turn_rate = p('turn_rate', 0.40)
        self.timeout = p('data_timeout', 0.5)
        self.lidar_yaw = p('lidar_yaw_offset', 0.0)
        self.use_geofence = bool(p('use_arena_geofence', True))
        self.arena_min_x = float(p('arena_min_x', -0.45))
        self.arena_max_x = float(p('arena_max_x', 14.45))
        self.arena_min_y = float(p('arena_min_y', 0.65))
        self.arena_max_y = float(p('arena_max_y', 15.55))
        self.geofence_margin = float(p('geofence_margin', 0.15))
        self.max_altitude_m = float(p('max_altitude_m', 2.15))

        self.points = []
        self.cmd = Twist()
        self.scan_time = None
        self.cmd_time = None
        self.turn_dir = 0.0
        self.pose = None  # (x, y, z, yaw)
        self.mission_state = 'INIT'
        self.entered_arena = False

        self.create_subscription(
            LaserScan, p('scan_topic', '/scan'), self.on_scan, qos_profile_sensor_data)
        self.create_subscription(
            Odometry, p('odom_topic', '/odom'), self.on_odom, qos_profile_sensor_data)
        self.create_subscription(
            String, '/airmouse/mission_state', self.on_mission_state, 10)
        self.create_subscription(
            Twist, p('input_cmd_topic', '/airmouse/cmd_vel_nav'), self.on_cmd, 10)
        self.cmd_pub = self.create_publisher(
            Twist, p('output_cmd_topic', '/airmouse/cmd_vel_safe'), 10)
        self.status_pub = self.create_publisher(String, '/airmouse/avoidance_status', 10)
        self.geofence_pub = self.create_publisher(Bool, '/airmouse/geofence_breach', 10)

        self.create_timer(0.05, self.control_loop)
        self.get_logger().info(
            'Obstacle avoidance started (damped corridor centering + 360 guard + hard geofence active)'
        )

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def on_scan(self, msg):
        self.points = scan_to_points(
            msg.ranges, msg.angle_min + self.lidar_yaw, msg.angle_increment,
            max(msg.range_min, self.min_valid), msg.range_max)
        self.scan_time = self.now()

    def on_cmd(self, msg):
        self.cmd = msg
        self.cmd_time = self.now()

    def on_odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose = (float(p.x), float(p.y), float(p.z), yaw)
        if p.y >= self.arena_min_y + 0.25:
            self.entered_arena = True

    def on_mission_state(self, msg):
        self.mission_state = msg.data.strip().upper()
        if self.mission_state == 'INIT':
            self.entered_arena = False

    def _apply_hard_geofence(self, out):
        """Enforce hard 15m x 15m arena geofence and 8ft (2.44m) ceiling guard."""
        if not self.use_geofence or self.pose is None:
            return False, False
        px, py, pz, yaw = self.pose
        clamped = False
        breached = False

        # Ceiling guard (keeps drone safely below 8 ft = 2.44 m net)
        if pz >= self.max_altitude_m and out.linear.z > 0.0:
            out.linear.z = 0.0
            clamped = True
        if pz >= self.max_altitude_m + 0.15:
            out.linear.z = min(out.linear.z, -0.20)
            breached = True

        # Horizontal arena geofence active during EXPLORE once drone enters the maze
        if self.mission_state != 'EXPLORE' or not self.entered_arena:
            return clamped, breached

        c, s = math.cos(yaw), math.sin(yaw)
        wvx = out.linear.x * c - out.linear.y * s
        wvy = out.linear.x * s + out.linear.y * c

        m = self.geofence_margin
        if px <= self.arena_min_x + m:
            if wvx < 0.0:
                wvx = 0.0
                clamped = True
            if px < self.arena_min_x:
                wvx = max(wvx, 0.25)
                clamped = True
                breached = True
        elif px >= self.arena_max_x - m:
            if wvx > 0.0:
                wvx = 0.0
                clamped = True
            if px > self.arena_max_x:
                wvx = min(wvx, -0.25)
                clamped = True
                breached = True

        if py <= self.arena_min_y + m:
            if wvy < 0.0:
                wvy = 0.0
                clamped = True
            if py < self.arena_min_y:
                wvy = max(wvy, 0.25)
                clamped = True
                breached = True
        elif py >= self.arena_max_y - m:
            if wvy > 0.0:
                wvy = 0.0
                clamped = True
            if py > self.arena_max_y:
                wvy = min(wvy, -0.25)
                clamped = True
                breached = True

        if clamped:
            out.linear.x = max(-self.max_speed, min(self.max_speed, wvx * c + wvy * s))
            out.linear.y = max(-self.max_speed, min(self.max_speed, -wvx * s + wvy * c))
        return clamped, breached

    def fresh(self, t):
        return t is not None and self.now() - t <= self.timeout

    def control_loop(self):
        out = Twist()
        breached = False
        if not self.fresh(self.cmd_time):
            status = 'NO_COMMAND'
        else:
            out.linear.z = self.cmd.linear.z
            if not self.fresh(self.scan_time) or not self.points:
                status = 'NO_LIDAR'
            else:
                status = self.filter_motion(out)
            clamped, breached = self._apply_hard_geofence(out)
            if clamped and status not in ('BLOCKED', 'NO_LIDAR'):
                status = 'GEOFENCE_CLAMP'

        self.cmd_pub.publish(out)
        self.status_pub.publish(String(data=status))
        self.geofence_pub.publish(Bool(data=breached))

    def filter_motion(self, out):
        vx, vy = self.cmd.linear.x, self.cmd.linear.y
        speed = math.hypot(vx, vy)
        out.angular.z = self.cmd.angular.z

        # 1. 360-deg prop-guard repulsion if any wall or pillar comes closer than 0.28 m (safe for 1.0 m corridors)
        closest_pt = min(self.points, key=lambda pt: pt[0] ** 2 + pt[1] ** 2)
        closest_d = math.hypot(closest_pt[0], closest_pt[1])
        guard_vx, guard_vy = 0.0, 0.0
        obs_nx, obs_ny = 0.0, 0.0
        if 1e-3 < closest_d < 0.28:
            obs_nx = closest_pt[0] / closest_d
            obs_ny = closest_pt[1] / closest_d
            push = min(0.26, (0.28 - closest_d) * 1.8)
            guard_vx = -obs_nx * push
            guard_vy = -obs_ny * push

        if speed < 0.01:
            self.turn_dir = 0.0
            out.linear.x = guard_vx
            out.linear.y = guard_vy
            return 'GUARD_REPEL' if closest_d < 0.28 else 'CLEAR'

        # 2. Smooth damped corridor centering (balance left vs right wall inside 1.0 m passages)
        left_d = [abs(y) for x, y in self.points if 0.16 < y < 0.65 and -0.15 < x < 0.45]
        right_d = [abs(y) for x, y in self.points if -0.65 < y < -0.16 and -0.15 < x < 0.45]
        left_min = min(left_d) if left_d else math.inf
        right_min = min(right_d) if right_d else math.inf

        nudge_y = 0.0
        if left_min < 0.62 and right_min < 0.62:
            err = left_min - right_min  # >0 means closer to right wall -> nudge left (+y)
            if abs(err) > 0.03:
                nudge_y = max(-0.10, min(0.10, 0.45 * err))
        elif left_min < 0.30:
            nudge_y = -min(0.14, (0.30 - left_min) * 0.9)
        elif right_min < 0.30:
            nudge_y = min(0.14, (0.30 - right_min) * 0.9)

        # 3. Forward lane speed scaling
        dist = distance_ahead(self.points, vx, vy, self.half_width)
        scale = speed_scale(dist, self.stop_distance, self.slow_distance)
        limit = min(1.0, self.max_speed / speed)
        cmd_vx = vx * limit * scale
        cmd_vy = vy * limit * scale + nudge_y

        # Remove velocity component pushing further toward a close (<0.27 m) obstacle
        if 1e-3 < closest_d < 0.27:
            into_obs = cmd_vx * obs_nx + cmd_vy * obs_ny
            if into_obs > 0.0:
                cmd_vx -= into_obs * obs_nx
                cmd_vy -= into_obs * obs_ny

        out.linear.x = max(-self.max_speed, min(self.max_speed, cmd_vx + guard_vx))
        out.linear.y = max(-self.max_speed, min(self.max_speed, cmd_vy + guard_vy))

        if scale == 0.0:
            if vx > 0.0 and abs(self.cmd.angular.z) < 0.05:
                if self.turn_dir == 0.0:
                    self.turn_dir = freer_side(self.points)
                out.angular.z = self.turn_dir * self.turn_rate
            return 'BLOCKED'

        self.turn_dir = 0.0
        if closest_d < 0.27:
            return 'GUARD_REPEL'
        return 'SLOW' if scale < 1.0 else 'CLEAR'


def main(args=None):
    rclpy.init(args=args)
    node = ObstacleAvoidanceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
