import threading
import sys, time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import signal
from rclpy.action import ActionClient
from nav2_msgs.action import NavigateToPose
from math import sin, cos

class Robot(Node):
    def __init__(self):
        super().__init__('robot')
        
        self.action_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.new_coord = True 
        self.publisher = self.create_publisher(Twist, '/cmd_vel', 10)
        self.action = "STOP"
        self.turn_speed = 0.0
        self.sensitivity = 20
        self.blue_detected = False
        self.green_detected = False
        self.red_detected = False
        self.current_frame = None 
        self.navigation_active = True
        self.goal_handle = None 
        self.reached_final_destination = False

        self.target_fps = 4.0  
        self.process_interval = 1.0 / self.target_fps
        self.last_process_time = time.time()

        self.bridge = CvBridge()
        self.subscription = self.create_subscription(Image, '/camera/image_raw', self.callback, 10)

    def callback(self, data):
        current_time = time.time()
        if (current_time - self.last_process_time) < self.process_interval:
            return

        
        image = self.bridge.imgmsg_to_cv2(data, 'bgr8')
        
            
        hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        green_lower = np.array([60 - self.sensitivity, 100, 100])
        green_upper = np.array([60 + self.sensitivity, 255, 255])
        blue_lower = np.array([120 - self.sensitivity, 100, 100])
        blue_upper = np.array([120 + self.sensitivity, 255, 255])
        
        red_mask = cv2.bitwise_or(
            cv2.inRange(hsv_image, np.array([0, 100, 100]), np.array([10, 255, 255])),
            cv2.inRange(hsv_image, np.array([170, 100, 100]), np.array([180, 255, 255]))
        )

        green_mask = cv2.inRange(hsv_image, green_lower, green_upper)
        blue_mask = cv2.inRange(hsv_image, blue_lower, blue_upper)

        g_conts, _ = cv2.findContours(green_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        b_conts, _ = cv2.findContours(blue_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        r_conts, _ = cv2.findContours(red_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                
        if len(r_conts) > 0:
            c_red = max(r_conts, key=cv2.contourArea)
            area = cv2.contourArea(c_red)
            if area > 500:
                self.red_detected = True
                (x, y), radius = cv2.minEnclosingCircle(c_red)
                cv2.circle(image, (int(x), int(y)), int(radius), (0, 0, 255), 2)
                
        if len(g_conts) > 0:
            c_green = max(g_conts, key=cv2.contourArea)
            area = cv2.contourArea(c_green)
            if area > 500:
                self.green_detected = True
                (x, y), radius = cv2.minEnclosingCircle(c_green)
                cv2.circle(image, (int(x), int(y)), int(radius), (0, 255, 0), 2)
         
        if len(b_conts) > 0:
            c_blue = max(b_conts, key=cv2.contourArea)
            area = cv2.contourArea(c_blue)
            if area > 500:
                self.blue_detected = True
                (x, y), radius = cv2.minEnclosingCircle(c_blue)
                cv2.circle(image, (int(x), int(y)), int(radius), (255, 0, 0), 2)
                
                
                if self.green_detected and self.red_detected and self.navigation_active:
                    self.get_logger().info("Target spotted. Starting Target Tracking Mode.")
                    self.navigation_active = False
                    self.cancel_goal()  

                
                if not self.navigation_active:
                    error_x = (image.shape[1] / 2.0) - x
                    self.turn_speed = error_x * 0.001
                    if area > 450000: self.action = "BACKWARD"
                    elif area < 380000: self.action = "FORWARD"
                    else: 
                        self.action = "SPIN_ONLY"
                        self.reached_final_destination = True

            else:
                self.action = "STOP"
        else:
            self.action = "STOP"
            
        self.last_process_time = current_time
        self.current_frame = image

    def send_goal(self, x, y, yaw):
        if self.navigation_active == False:
            return
            
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = 'map'
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = x
        goal_msg.pose.pose.position.y = y
        goal_msg.pose.pose.orientation.z = sin(yaw / 2)
        goal_msg.pose.pose.orientation.w = cos(yaw / 2)

        self.action_client.wait_for_server()
        self.send_goal_future = self.action_client.send_goal_async(goal_msg, feedback_callback=self.feedback_callback)
        self.send_goal_future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future):
        if self.navigation_active == False:
            return
            
        self.goal_handle = future.result()
        
        if not self.goal_handle.accepted:
            self.get_logger().info('Goal rejected')
            return
            
        self.get_logger().info('Goal accepted')
        self.get_result_future = self.goal_handle.get_result_async()
        self.get_result_future.add_done_callback(self.get_result_callback)

    def get_result_callback(self, future):
        if self.navigation_active == False:
            return
        result = future.result().result
        self.get_logger().info(f'Navigation result: {result}')
        self.new_coord = True

    def feedback_callback(self, feedback_msg):
        pass

    def cancel_goal(self):
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
            self.goal_handle = None

    def walk_forward(self):
        msg = Twist()
        msg.linear.x = 0.15  
        msg.angular.z = self.turn_speed 
        self.publisher.publish(msg)

    def walk_backward(self):
        msg = Twist()
        msg.linear.x = -0.15 
        msg.angular.z = -self.turn_speed
        self.publisher.publish(msg)
        
    def spin_in_place(self):
        msg = Twist()
        msg.linear.x = 0.0   
        msg.angular.z = self.turn_speed 
        self.publisher.publish(msg)

    def stop(self):
        msg = Twist()
        msg.linear.x = 0.0
        msg.angular.z = 0.0
        self.publisher.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    locations = [(-1.0, -4.0, 0.0), (0.0, -5.0, 0.0),(-6.0, -3.0 , 0.0), (-6.0, -6.0, 0.0)]
    
    robot = Robot()

    def signal_handler(sig, frame):
        robot.stop()
        rclpy.shutdown()
        cv2.destroyAllWindows()
        sys.exit(0)
        
    signal.signal(signal.SIGINT, signal_handler)

    cv2.namedWindow('camera_Feed', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('camera_Feed', 160, 120)

    thread = threading.Thread(target=rclpy.spin, args=(robot,), daemon=True)
    thread.start()
    
    i = 0
    while rclpy.ok():
        
        if robot.current_frame is not None:
            cv2.imshow('camera_Feed', robot.current_frame)
            cv2.waitKey(1)
            
        if not robot.navigation_active:
            if robot.action == "FORWARD":
                robot.walk_forward()
            elif robot.action == "BACKWARD":
                robot.walk_backward()
            elif robot.action == "SPIN_ONLY":
                robot.spin_in_place()
            else:
                robot.stop()
        
        if robot.new_coord and robot.navigation_active:
            if i >= len(locations):
                robot.get_logger().info("All locations reached and not found target")
                robot.new_coord = False 
                continue
                
            robot.new_coord = False
            robot.send_goal(*locations[i])  
            i += 1

        if robot.reached_final_destination:
            robot.get_logger().info("Reached Target, Stopping Robot")
            break
        time.sleep(0.05)
    
    robot.stop()
    robot.destroy_node()
    cv2.destroyAllWindows()
    rclpy.shutdown()

if __name__ == '__main__':
    main()