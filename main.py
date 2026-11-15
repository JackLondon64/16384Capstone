from xarm7_lib import Robot
#from libcapstone import LightsaberDetector
import numpy as np

###############################################################################
###############################################################################
############ CONSTANTS ##################

NumJoints = 7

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

def testIDK():
    #x_dot = J @ q_dot so if we have some desired x_dot, the q_dot required is q_dot = J^+ @ x_dot

    #J is 6x7, first 3 rows are for linear velocity, second 3 are for angular velocoity
    #Deriving elements of J require being able to get R_i^0, the rotation from base frame to any intermediate joint
    #We also need the position of the end effector and position of joint i wrt base frame
    with Robot() as robot:
        dt = 1.0
        num_steps = 10 #for this project we need to move 10cm so do 1cm at a time for 10 steps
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
                new_thetas = thetas + q_dot*dt
                robot.set_joint_targets(new_thetas)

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
        except:
            pass

        # Save information to the file "Data/SavedJointAngles.txt" with overwrite mode
        # @@@@@@@@@@
    elif (option == 2):   # Move the robot to the saved position and pick up the lightsaber
        # Can read measurement from "Data/LightSaberDistanceMM.txt"
        pass
    else:   # option is 3 - testing
        testForwardKinematics()
        testIDK()


###############################################################################
###############################################################################

mainRoutine()