from xarm7_lib import Robot
from libcapstone import LightsaberDetector
from libcapstone import LightsaberDetector
import numpy as np
import scipy
import time
from scipy.spatial.transform import Rotation as Rot
from plane import capturePlane
###############################################################################
###############################################################################
############ CONSTANTS ##################
NumJoints = 7
JointLimits = np.deg2rad([
    [-360, 360], [-117, 116], [-360, 360], [-6, 225],
    [-360, 360], [-97, 180], [-360, 360],
])

# Modified Denavit-Hartenberg parameters (distances are in mm, angles are in radians)
DHOffsetsA = [0, 0, 0, 52.5, 77.5, 0, 76]
DHRelAngles = [0, -0.5*np.pi, 0.5*np.pi, 0.5*np.pi, 0.5*np.pi, 0.5*np.pi, -0.5*np.pi]
DHOffsetsD = [267, 0, 293, 0, 342.5, 0, 269]
JointAngleOffset = 0

###############################################################################
###############################################################################
############ HELPER FUNCTIONS ##################

def getHomogeneousRotMatrixX(angle):
    rotMatrix = np.zeros((4, 4))
    rotMatrix[0][0] = 1
    rotMatrix[1][1] = np.cos(angle)
    rotMatrix[1][2] = -np.sin(angle)
    rotMatrix[2][1] = np.sin(angle)
    rotMatrix[2][2] = np.cos(angle)
    rotMatrix[3][3] = 1  # Homogeneous element in lower-right corner
    return rotMatrix

###############################################################################

def getHomogeneousRotMatrixZ(angle):
    rotMatrix = np.zeros((4, 4))
    rotMatrix[0][0] = np.cos(angle)
    rotMatrix[0][1] = -np.sin(angle)
    rotMatrix[1][0] = np.sin(angle)
    rotMatrix[1][1] = np.cos(angle)
    rotMatrix[2][2] = 1    # Component for z-vector
    rotMatrix[3][3] = 1   # Homogeneous component
    return rotMatrix

###############################################################################

def getHomogeneousTranslationMatrix(x, y, z):
    translationMatrix = np.eye(4)
    translationMatrix[0][3] = x
    translationMatrix[1][3] = y
    translationMatrix[2][3] = z
    return translationMatrix

###############################################################################
###############################################################################
############ FORWARD KINEMATICS ##################

'''
    Get a transform matrix for the end effector position, based on the arm
    configuration and dimensions.

    Joint angles are a simple array/list of length 7
    Note: using
'''
def forwardKinematics(jointAngles):
    accumTransformMatrix = np.eye(4)
    frames = np.zeros((4, 4, 7))
    for i in range(NumJoints):
        # Note: using simplification since the thetas are all 0
        rotX = getHomogeneousRotMatrixX(DHRelAngles[i])
        trX = getHomogeneousTranslationMatrix(DHOffsetsA[i], 0, 0)
        trZ = getHomogeneousTranslationMatrix(0, 0, DHOffsetsD[i])
        rotZ = getHomogeneousRotMatrixZ(jointAngles[i])

        curTransform = rotX @ trX @ trZ @ rotZ
        accumTransformMatrix = accumTransformMatrix @ curTransform
        frames[:, :, i] = accumTransformMatrix
    return frames

###############################################################################

'''
    Test that the forward kinematics implementation is correct
'''
def testForwardKinematics():
    print(forwardKinematics([0]*NumJoints), end = "\n\n")
    print(forwardKinematics([0, 0.5, 0, 1.2, 0, 0.7, 0]), end = "\n\n")
    print(forwardKinematics([0.5, -0.5, 0.3, 1.0, -0.4, 0.8, 0.2]), end = "\n\n")
    print(forwardKinematics([-0.8, 0.6, 1.0, 1.5, 0.5, 1.0, -1.2]), end = "\n\n")


###############################################################################

'''
    Get a 3D Jacobian for the end effector position, based on the arm
    configuration and dimensions.

    Joint angles are a simple array/list of length 7
'''
def Jacobian(frames):
    #Frames should be of size 4x4x7 such that for each joint we have a 4x4 transform matrix representing the transform up to that point
    J = np.zeros((6, 7))
    p_n = (frames[:, :, -1])[:3, -1]
    for j in range(7):
        #we can do each column at a time
        frame_j = frames[:, :, j]
        R_0_j = frame_j[:3, :3] #rotation up to joint j
        p_j = frame_j[:3, -1] #translation up to joint j
        #w at this point is R_0_j @ z axis as each frame rotates about its z axis
        #v = w x r
        omega = R_0_j @ np.array([0, 0, 1])
        r = (p_n - p_j)
        J[:3, j] = np.cross(omega, r) #speed at which were spinning about specified axis times radius from joint to end effector
        J[3:, j] = omega
    return J

def hom_matrix_error(desired, actual):
    e_x = (actual[:3, -1] - desired[:3, -1])*1e-3
    e_R = Rot.from_matrix(actual[:3, :3] @ desired[:3, :3].T).as_rotvec()
    return np.concatenate([e_x, e_R])


def IK(X, N = 10**4, q_0 = None, eps = 1e-3, alp = 0.2, orientation_only = False):   # CHANGED
    rows = slice(3, 6) if orientation_only else slice(0, 6)                           # NEW

    if q_0 is None:
        rng = np.random.default_rng(42)
        err = np.linalg.norm(hom_matrix_error(X, forwardKinematics(np.zeros(NumJoints))[:, :, -1])[rows])   # CHANGED                                                                # CHANGED (== None breaks on arrays)
        q_0 = np.zeros(NumJoints)
        for i in range(500):
            sample = rng.random(NumJoints) * 2 * np.pi
            frames = forwardKinematics(sample)
            flat_error = hom_matrix_error(X, frames[:, :, -1])[rows]                  # CHANGED
            if np.linalg.norm(flat_error) < err:
                q_0 = sample
                err = np.linalg.norm(flat_error)
    else:                                                                             # NEW
        q_0 = np.array(q_0, dtype=float)   # copy so we don't mutate the caller's thetas

    for i in range(N):
        frames = forwardKinematics(q_0)
        J = (np.diag([1e-3]*3 + [1.0]*3) @ Jacobian(frames))[rows]                                                  # CHANGED
        flat_error = hom_matrix_error(X, frames[:, :, -1])[rows]                      # CHANGED
        if np.linalg.norm(flat_error) < eps:
            break

        grad = J.T @ flat_error
        q_0 -= alp * grad

    return q_0

'''
    Gets the transformation matrix from robot gripper to saber tip
    takes as input the end effector pose in the base frame of the robot
'''
def gripper_to_tip(T_base_ee, robot, det):
    ee_pos = T_base_ee[:3, -1]
    ee_R = T_base_ee[:3, :3]

    ends = None
    while ends is None:
        ends = det.query("green") #(2,3) array where first row is one end of the saber, and 2nd row is the other

    if ends is not None:
        ends = ends* 1000 #convert to mm
        #Now, we need to determine the pose of the saber in the robot base frame. First, find which row is the end of the saber
        saber_start_idx = 0 if np.linalg.norm(ends[0, :] - ee_pos) < np.linalg.norm(ends[1, :] - ee_pos) else 1
        saber_end_idx = 1 - saber_start_idx
        saber_start = ends[saber_start_idx, :]
        saber_end = ends[saber_end_idx, :]
        #Now, we need to get T_tip^base. We have tip_pos but to get tip_R, we get it's z axis by taking the difference between saber start and end
        #Then, we get it's y axis by noting that the y axis should be perpendicular to the ee y axis. Small discrepencies cause this to potentially not be the case
        #So we just take the ee y axis component perpendicular to the z axis of the tip. Finally, x axis comes from cross product
        tip_z = saber_end - saber_start
        tip_z = tip_z / np.linalg.norm(tip_z)
        ee_y = ee_R[:, 1] #second column
        tip_y = ee_y - (np.dot(ee_y, tip_z) * tip_z)
        tip_y = tip_y / np.linalg.norm(tip_y)
        tip_x = np.cross(tip_y, tip_z)
        tip_x = tip_x / np.linalg.norm(tip_x)

        #Now, just concatenate everything into one transformation matrix
        T_base_tip = np.zeros((4, 4))
        T_base_tip[:3, 0] = tip_x
        T_base_tip[:3, 1] = tip_y
        T_base_tip[:3, 2] = tip_z
        T_base_tip[:3, 3] = saber_end
        T_base_tip[-1, -1] = 1

        T_ee_tip = np.linalg.inv(T_base_ee) @ T_base_tip
        return T_ee_tip
    print("NONE")
    return None #If ends is none, i.e no green is detected then return None

'''
    Uses ee to tip transform function to hold the saber vertical and horizontal
'''
def calibrate_gripper_to_tip():
    with Robot() as robot, LightsaberDetector() as det:
        robot.register_visualizer(det)
        robot.grip(1.0)
        robot.free_drive()
        try:
            input("Position the gripper above the saber, then press Enter...")
        finally:
            robot.end_free_drive()

        thetas = robot.joint_values
        z_dot = np.array([0, 0, -10, 0, 0, 0]) #should be the distance from the gripper to the saber

        dt = 1.0
        num_steps = 1
        for _ in range(num_steps):
            thetas = robot.joint_values
            #Assuming FK function gives frames:
            frames = forwardKinematics(thetas)
            J = Jacobian(frames)
            J_inv = np.linalg.pinv(J)
            q_dot = J_inv @ z_dot
            #Because x_dot is 1cm / s, q_new = q_old + q_dot * 1 as we want each step to be 1 second. Might need to increase steps and shrink this size tho and just go while were not at the desired position
            new_thetas = thetas + q_dot*dt
            robot.set_joint_targets(new_thetas)
        robot.grip(0.0)
        for _ in range(num_steps):
            thetas = robot.joint_values
            #Assuming FK function gives frames:
            frames = forwardKinematics(thetas)
            J = Jacobian(frames)
            J_inv = np.linalg.pinv(J)
            q_dot = J_inv @ (-z_dot*10)
            #Because x_dot is 1cm / s, q_new = q_old + q_dot * 1 as we want each step to be 1 second. Might need to increase steps and shrink this size tho and just go while were not at the desired position
            new_thetas = thetas + q_dot*dt
            robot.set_joint_targets(new_thetas)
        robot.grip(0.0)
        #Now, move to pose with clearer camera view
        robot.set_joint_targets(np.array([-0.129148 , 0.948623  ,0.080356 , 0.706387 ,-0.13234 , -1.589607, -3.28752 ]))

        #Then, compute gripper to tip transform
        thetas = robot.joint_values
        frames = forwardKinematics(thetas)
        J = Jacobian(frames)
        T_base_ee = frames[:, :, -1]
        T_ee_tip = gripper_to_tip(T_base_ee, robot, det)
        #Finally, hold horizontal and vertical
        horizontal_and_vertical(robot, det, T_ee_tip)

def linear_motion_an_stab():
    with Robot() as robot, LightsaberDetector() as det:
        robot.register_visualizer(det)
        robot.grip(1.0)
        robot.free_drive()
        try:
            input("Position the gripper above the saber, then press Enter...")
        finally:
            robot.end_free_drive()

        thetas = robot.joint_values
        z_dot = np.array([0, 0, -10, 0, 0, 0]) #should be the distance from the gripper to the saber

        dt = 1.0
        num_steps = 1
        for _ in range(num_steps):
            thetas = robot.joint_values
            #Assuming FK function gives frames:
            frames = forwardKinematics(thetas)
            J = Jacobian(frames)
            J_inv = np.linalg.pinv(J)
            q_dot = J_inv @ z_dot
            #Because x_dot is 1cm / s, q_new = q_old + q_dot * 1 as we want each step to be 1 second. Might need to increase steps and shrink this size tho and just go while were not at the desired position
            new_thetas = thetas + q_dot*dt
            robot.set_joint_targets(new_thetas)
        robot.grip(0.0)
        for _ in range(num_steps):
            thetas = robot.joint_values
            #Assuming FK function gives frames:
            frames = forwardKinematics(thetas)
            J = Jacobian(frames)
            J_inv = np.linalg.pinv(J)
            q_dot = J_inv @ (-z_dot*10)
            #Because x_dot is 1cm / s, q_new = q_old + q_dot * 1 as we want each step to be 1 second. Might need to increase steps and shrink this size tho and just go while were not at the desired position
            new_thetas = thetas + q_dot*dt
            robot.set_joint_targets(new_thetas)
        robot.grip(0.0)
        #Now, move to pose with clearer camera view
        robot.set_joint_targets(np.array([-0.129244 , 0.866941 , 0.080373,  0.836925 ,-0.132348 ,-1.450059 ,-3.287066]))

        #Then, compute gripper to tip transform
        thetas = robot.joint_values
        frames = forwardKinematics(thetas)
        J = Jacobian(frames)
        T_base_ee = frames[:, :, -1]
        T_ee_tip = gripper_to_tip(T_base_ee, robot, det)
        #Finally, hold horizontal and vertical
        print("linearmotion in plane")
        test_linear_motion(robot, T_ee_tip, det)
        #stab(robot, T_ee_tip)
def vertical_target_rotation(R_cur):
    z = np.array([0, 0, 1])
    y = R_cur[:, 1] - (R_cur[:, 1] @ z) * z
    y /= np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z])
def horizontal_target_rotation(R_cur):
    z = np.array([0, 1, 0])
    y = R_cur[:, 1] - (R_cur[:, 1] @ z) * z
    y /= np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z])
def horizontal_and_vertical(robot, det, T_ee_tip):

    #FIRST, run code to grasp the lightsaber. Then get current gripper pose and generate poses around for calibration
    thetas = robot.joint_values
    frames = forwardKinematics(thetas)
    J = Jacobian(frames)
    T_base_ee = frames[:, :, -1]
    T_ee_tip = gripper_to_tip(T_base_ee, robot, det) #slightly messed up rn cause we need to compute this over multiple poses for better accuracy
    T_current_base_tip = T_base_ee @ T_ee_tip
    T_base_tip_desired_vert = T_current_base_tip.copy()
    T_base_tip_desired_vert[:3, :3] = vertical_target_rotation(T_current_base_tip[:3, :3])
    T_base_ee_desired_vert = T_base_tip_desired_vert @ np.linalg.inv(T_ee_tip)
    thetas_desired_vert = IK(T_base_ee_desired_vert, q_0=thetas, orientation_only=True)
    robot.set_joint_targets(thetas_desired_vert)
    # T_base_tip_desired_horiz = ...
    # T_base_ee_desired_horiz = T_base_tip_desired_horiz @ np.linalg.inv(T_ee_tip) #T_ee^base = T_tip^base @ T_ee^tip = T_tip^base @ (T_tip^ee) which comes from the desired pose of the tip and the gripper_tp_tip funcs respectively
    #T_base_ee_desired_vert = T_base_tip_desired_vert @ np.linalg.inv(T_ee_tip)

    #Now compute necessary joint angles for horiz and vert
    # thetas_desired_horiz = IK(T_base_ee_desired_horiz) #to be defined by team member
    # robot.set_joint_targets(thetas_desired_horiz)
    ###SLEEP IN BETWEEN? JUST FOR VISUALIZATION SAKE
    # thetas_desired_vert = IK(T_base_ee_desired_vert, q_0=thetas)
    new_thetas = robot.joint_values
    T_base_ee = forwardKinematics(new_thetas)[:,:,-1]
    T_current_base_tip = T_base_ee @ T_ee_tip
    T_base_tip_desired_horiz = T_current_base_tip.copy()
    T_base_tip_desired_horiz[:3, :3] = horizontal_target_rotation(T_current_base_tip[:3, :3])
    T_base_ee_desired_horiz = T_base_tip_desired_horiz @ np.linalg.inv(T_ee_tip)
    thetas_desired_horiz = IK(T_base_ee_desired_horiz, q_0=new_thetas, orientation_only=True)
    robot.set_joint_targets(thetas_desired_horiz)

'''Returns a trajectory in linear end effector space from pos1 to pos2 using trapezodial velocity profile'''
def linear_motion(robot, T1, pos2, duration, T_gripper_tip):
    #The linear motion will hold orientation constant to get to pos2
    pos1 = T1[:3, -1]
    prev_thetas = robot.joint_values

    prev_tip_pos = pos1
    prev_t = 0
    pos = []
    vel = []
    #Using quintic smoothstep as approximation of this velocity: s(t) = 6t^5 -15t^4 + 10t^3 right shape between t = 0 and t = 1
    def s(t):
        return 6*(t**5) - 15*(t**4) + 10*(t**3)

    times = np.linspace(0, duration, int(np.ceil(duration / 0.01)) + 1) #time / 0.1 + 1 total steps from 0 to time linearly means timesteps of 0.1s. The +1 is to ensure we actually sample time
    thetas_list = []
    for t in times:
        new_tip_pos = pos1 + s(t/duration) * (pos2 - pos1)

        next_tip_config = T1.copy()
        next_tip_config[:3, -1] = new_tip_pos
        next_ee_config = next_tip_config @ np.linalg.inv(T_gripper_tip)

        thetas = IK(next_ee_config, q_0=prev_thetas, N=150)   # warm start from previous solution
        thetas_list.append(thetas)
        prev_thetas = thetas.copy()

        pos.append(new_tip_pos)
        vel.append((new_tip_pos - prev_tip_pos) / (t - prev_t) if t > prev_t else np.zeros(3))
        prev_tip_pos = new_tip_pos
        prev_t = t
    t0 = time.perf_counter()
    for t, q in zip(times, thetas_list):
        robot.servo_joints(q)
        delay = t0 + t + 0.01 - time.perf_counter()   # target time of the next tick
        if delay > 0:
            time.sleep(delay)
    return times, pos, vel

def plan_linear_motion(robot, T1, pos2, duration, T_gripper_tip):
    #The linear motion will hold orientation constant to get to pos2
    pos1 = T1[:3, -1]
    prev_thetas = robot.joint_values

    prev_tip_pos = pos1
    prev_t = 0
    pos = []
    vel = []
    #Using quintic smoothstep as approximation of this velocity: s(t) = 6t^5 -15t^4 + 10t^3 right shape between t = 0 and t = 1
    def s(t):
        return 6*(t**5) - 15*(t**4) + 10*(t**3)

    times = np.linspace(0, duration, int(np.ceil(duration / 0.01)) + 1) #time / 0.1 + 1 total steps from 0 to time linearly means timesteps of 0.1s. The +1 is to ensure we actually sample time
    thetas_list = []
    for t in times:
        new_tip_pos = pos1 + s(t/duration) * (pos2 - pos1)

        next_tip_config = T1.copy()
        next_tip_config[:3, -1] = new_tip_pos
        next_ee_config = next_tip_config @ np.linalg.inv(T_gripper_tip)

        thetas = IK(next_ee_config, q_0=prev_thetas, N=150)   # warm start from previous solution
        thetas_list.append(thetas)
        prev_thetas = thetas.copy()

        pos.append(new_tip_pos)
        vel.append((new_tip_pos - prev_tip_pos) / (t - prev_t) if t > prev_t else np.zeros(3))
        prev_tip_pos = new_tip_pos
        prev_t = t

    return times, pos, vel, thetas_list
def stream(robot, times, thetas_list, det=None, plane = None, centroid=None):

    t0 = time.perf_counter()
    for t, q in zip(times, thetas_list):
        robot.servo_joints(q)
        if det is not None:
            det.draw_plane(plane, center=centroid)
        delay = t0 + t + 0.01 - time.perf_counter()   # target time of the next tick
        if delay > 0:
            time.sleep(delay)

''' find two points on plane that are at least
0.3 m apart, and draw a line segment between them with the lightsaber tip, forward and then
back'''
def test_linear_motion(robot, T_gripper_tip, det):
    #Assumes plane has already been made
    with open("Data/Plane.txt", "r", encoding="utf-8") as file:
        plane_vals = file.read().splitlines()
    vals = [float(x) for x in open("Data/Plane.txt").read().split()]
    a, b, c, d = vals[:4]
    centroid = np.array(vals[4:7])
    n = np.array([a, b, c])
    det.draw_plane((a, b, c, -d), center=centroid)
    #input("Plane drawn, check the visualizer, then press Enter...")
    #Might be easiest just to first move to closest point on plane
    #From calc we know this is the projection of current point to the plane
    cur_thetas = robot.joint_values
    frames = forwardKinematics(cur_thetas)
    T_base_ee = frames[:,:,-1]
    T_base_tip = T_base_ee @ T_gripper_tip
    cur_tip_pos = T_base_tip[:3, -1] #last col first 3 entries are the tranlsation components
    d_mm = d*1000
    closest_plane_tip_pos = cur_tip_pos - (((np.dot(cur_tip_pos, n) - d_mm) / np.dot(n,n)) * n)

    #Move to closest point on plane
    T_desired_tip = T_base_tip.copy()
    T_desired_tip[:3, -1] = closest_plane_tip_pos
    T_desired_grip = T_desired_tip @ np.linalg.inv(T_gripper_tip)

    thetas_desired = IK(T_desired_grip, q_0=robot.joint_values)
    robot.set_joint_targets(thetas_desired)

    #Next, just move 3m along the plane
    #To do this, first lets get a vector on the plane we can follow

    v = np.array([1, 0, 0]) if (np.abs(a) < 0.9) else np.array([0, 1, 0])
    u = np.cross(n, v)
    u = u / np.linalg.vector_norm(u)
    #u is now perp to n and lies along the plane

    #refresh the current tip position in case we were slightly off
    cur_thetas = robot.joint_values
    frames = forwardKinematics(cur_thetas)
    T_base_ee = frames[:,:,-1]
    T_base_tip = T_base_ee @ T_gripper_tip
    cur_tip_pos = T_base_tip[:3, -1] #last col first 3 entries are the tranlsation components

    goal_tip_pos = cur_tip_pos + 50*u #move 0.3MISH


    times1, pos1, vel1, thetas_list = plan_linear_motion(robot, T_base_tip, goal_tip_pos, 2, T_gripper_tip)
    plane = (a,b,c,-d)
    stream(robot, times1, thetas_list, det, plane, centroid)
    stream(robot, times1, thetas_list[::-1], det, plane, centroid)


    return

def stab(robot, T_gripper_tip):
    cur_thetas = robot.joint_values
    frames = forwardKinematics(cur_thetas)
    T_base_ee = frames[:,:,-1]
    T_base_tip = T_base_ee @ T_gripper_tip

    #Want to move along tip's z-axis

    tip_z_axis = T_base_tip[:3, 2]
    cur_tip_pos = T_base_tip[:3, -1]
    a = 100 #customizable based on how much extension we want
    goal_tip_pos = cur_tip_pos + a*tip_z_axis
    times1, pos1, vel1, thetas_list = plan_linear_motion(robot, T_base_tip, goal_tip_pos, 2, T_gripper_tip)
    stream(robot, times1, thetas_list)
    stream(robot, times1, thetas_list[::-1])
    #breaking up plan and stream lets us avoid recomputing as we know the thetas already




def testIDK():
    #x_dot = J @ q_dot so if we have some desired x_dot, the q_dot required is q_dot = J^+ @ x_dot

    #J is 6x7, first 3 rows are for linear velocity, second 3 are for angular velocoity
    #Deriving elements of J require being able to get R_i^0, the rotation from base frame to any intermediate joint
    #We also need the position of the end effector and position of joint i wrt base frame
    with Robot() as robot:
        dt = 1.0
        num_steps = 40 #for this project we need to move 10cm so do 1cm at a time for 10 steps
        movement_arr = []
        x_dot = np.array([10, 0, 0, 0, 0, 0]) #1cm in the x direction is 10mm which we need as DH is given in MM, 0 for other directions and angular velocities
        y_dot = np.array([0, 10, 0, 0, 0, 0])
        z_dot = np.array([0, 0, 10, 0, 0, 0])
        z_angular_dot = np.array([0, 0, 0, 0, 0, (np.pi)/30]) #pi/30 radians 10 times is total of pi/3
        movement_arr.append(x_dot)
        movement_arr.append(y_dot)
        movement_arr.append(z_dot)
        movement_arr.append(z_angular_dot)

        for i in range(4):
            #run IK for 10 steps, each moving approximately 1cm (10mm) in the desired direction
            workspace_velocities = movement_arr[i]
            for _ in range(num_steps):
                thetas = robot.joint_values
                #Assuming FK function gives frames:
                frames = forwardKinematics(thetas)
                J = Jacobian(frames)
                J_inv = np.linalg.pinv(J)
                q_dot = J_inv @ workspace_velocities
                #Because x_dot is 1cm / s, q_new = q_old + q_dot * 1 as we want each step to be 1 second. Might need to increase steps and shrink this size tho and just go while were not at the desired position
                new_thetas = thetas + q_dot*dt/4
                robot.set_joint_targets(new_thetas)

def task1(robot, det):
    thetas = robot.joint_values
    z_dot = np.array([0, 0, -10, 0, 0, 0]) #should be the distance from the gripper to the saber

    dt = 1.0
    num_steps = 1
    for _ in range(num_steps):
        thetas = robot.joint_values
        #Assuming FK function gives frames:
        frames = forwardKinematics(thetas)
        J = Jacobian(frames)
        J_inv = np.linalg.pinv(J)
        q_dot = J_inv @ z_dot
        #Because x_dot is 1cm / s, q_new = q_old + q_dot * 1 as we want each step to be 1 second. Might need to increase steps and shrink this size tho and just go while were not at the desired position
        new_thetas = thetas + q_dot*dt
        robot.set_joint_targets(new_thetas)
    robot.grip(0.0)
    for _ in range(num_steps):
        thetas = robot.joint_values
        #Assuming FK function gives frames:
        frames = forwardKinematics(thetas)
        J = Jacobian(frames)
        J_inv = np.linalg.pinv(J)
        q_dot = J_inv @ (-z_dot*10)
        #Because x_dot is 1cm / s, q_new = q_old + q_dot * 1 as we want each step to be 1 second. Might need to increase steps and shrink this size tho and just go while were not at the desired position
        new_thetas = thetas + q_dot*dt
        robot.set_joint_targets(new_thetas)
    robot.grip(0.0)

def task2(robot, det):
    #Now, move to pose with clearer camera view
    robot.set_joint_targets(np.array([-0.129244 , 0.866941 , 0.080373,  0.836925 ,-0.132348 ,-1.450059 ,-3.287066]))

    #Then, compute gripper to tip transform
    thetas = robot.joint_values
    frames = forwardKinematics(thetas)
    J = Jacobian(frames)
    T_base_ee = frames[:, :, -1]
    T_ee_tip = gripper_to_tip(T_base_ee, robot, det)
    return T_ee_tip
    #print("linearmotion in plane")
    #test_linear_motion(robot, T_ee_tip, det)

def demo_sequence():
    with Robot() as robot, LightsaberDetector() as det:
        robot.register_visualizer(det)
        robot.grip(1.0)
        robot.free_drive()

        input("1: GRASP THE LIGHTSABER 6 points. Press Enter")
        try:
            input("Position the gripper above the saber, then press Enter...")
        finally:
            robot.end_free_drive()
        task1()


        input("2: Calibrate the grippper to tip transform 6 points. Press Enter")
        T_ee_tip = task2()

        input("3: TA sweeps plane and fitted plane appears in visualizer. Press Enter")
        capturePlane(robot, det)

        input("4: Draw a line in the plane. Press enter")
        test_linear_motion(robot, T_ee_tip, det)

        input("5: Draw an arc with slerp. Press enter")
        #SLERP FUNCTION

        input("6: Stab. Press Enter")
        stab(robot, T_ee_tip)

        input("7: Parry the TA's saber. Press Enter")
        #PARRY FUNCTION

        input("8: Sword Flourish. Press Enter")
        #FLOURISH FUNCTION
###############################################################################

def finiteDifferenceJacobian(jointAngles, delta = 5e-7):
    pass

###############################################################################
###############################################################################
############ PICKUP LIGHTSABER ##################

def pickUpAndLift():
    distance = -1

    try:
        pass
    except:
        pass

###############################################################################
###############################################################################

def mainRoutine():
    print("Enter an Option (1, 2, or 3): ")
    print("1. Free Drive Arm and Save Position")
    print("2. Pick Up Lightsaber")
    print("3. Test routines")

    option = -1
    try:
        option = int(input())
        if (option < 1 or option > 3):
            # https://docs.python.org/3/builtins/exceptions.html
            raise RuntimeError   # To go to the except block due to invalid input
    except:
        # Technically could be in a loop so that we keep taking input until it is valid,
        # but this does not seem worth it
        print("Please enter a valid input (1, 2, or 3). Exiting.")
        return

    print("\n\n")

    if (option == 1):   # Free drive and save position
        jointValues = [0]*NumJoints
        try:
            Detector = LightsaberDetector()
            with Robot() as robot:
                robot.register_visualizer(Detector)
                robot.free_drive()
                input('Enter to stop\n')
                robot.end_free_drive()
                jointValues = robot.joint_values
                print(jointValues)
        except:
            pass

        # Save information to the file "Data/SavedJointAngles.txt" with overwrite mode
        # @@@@@@@@@@
    elif (option == 2):   # Move the robot to the saved position and pick up the lightsaber
        # Can read measurement from "Data/LightSaberDistanceMM.txt"
        pass
    else:   # option is 3 - testing
        # testForwardKinematics()
        # testIDK()
        demo_sequence()


###############################################################################
###############################################################################

mainRoutine()
# testIK()