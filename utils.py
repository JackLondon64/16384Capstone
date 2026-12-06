from xarm7_lib import Robot
from libcapstone import LightsaberDetector
from libcapstone import LightsaberDetector
import numpy as np
import scipy
import time
from scipy.spatial.transform import Rotation as Rot
from plane import capturePlane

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
