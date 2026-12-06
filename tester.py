from xarm7_lib import Robot
from libcapstone import LightsaberDetector
from libcapstone import LightsaberDetector
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from plane import capturePlane
from main import forwardKinematics, NumJoints, Jacobian
'''
    Test that the forward kinematics implementation is correct
'''
def testForwardKinematics():
    print(forwardKinematics([0]*NumJoints), end = "\n\n")
    print(forwardKinematics([0, 0.5, 0, 1.2, 0, 0.7, 0]), end = "\n\n")
    print(forwardKinematics([0.5, -0.5, 0.3, 1.0, -0.4, 0.8, 0.2]), end = "\n\n")
    print(forwardKinematics([-0.8, 0.6, 1.0, 1.5, 0.5, 1.0, -1.2]), end = "\n\n")


###############################################################################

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
