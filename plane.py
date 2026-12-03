from xarm7_lib import Robot
from libcapstone import LightsaberDetector
import numpy as np
import time
import scipy

# Fit a plane to the points at which the lightsaber end is detected
def capturePlane(color = "red", verbose = True):
    with Robot() as robot, LightsaberDetector() as detector:
        robot.register_visualizer(detector)
        timeStep = 2e-2   # Seconds; Assume that the actual detection function is fast
        totalTime = 3
        curTime = 0
        points = []
        summedPoints = np.zeros((3))

        while (curTime < totalTime):
            time.sleep(timeStep)
            curTime += timeStep

            # Returns a shape in the form (2, 3), and the first row is for the tip
            curDetection = detector.query(color)   
            if (curDetection == None): 
                if (verbose): print("Warning: Lightsaber query failed")
                continue    # Measurement went wrong

            extractedTip = np.array([curDetection[0][0], curDetection[0][1], curDetection[0][2]])
            points.append(extractedTip)
            summedPoints += extractedTip

        numPoints = len(points)
        # Center points so that the singular vectors correspond to the actual intra-data deviations
        centroid = summedPoints / numPoints
        for i in range(numPoints):
            points[i] -= centroid

        # The last right singular vector will correspond to the normal.
        # This is the last row of V^T (the last column of V)
        U, Sigma, VT = np.linalg.svd(np.array(points))

        normal = VT[-1]
        rhsConstant = np.dot(normal, centroid)

        if (verbose):
            print(f"The plane is defined as {normal} * x = {rhsConstant}")

        '''
            Format for a*x + b*y + c*z = d:

            First Normal Component (a)
            Second Normal Component (b)
            Third Normal Component (c)
            Right-hand side constant (d)
        '''
        planeDefFile = open("Data/Plane.txt", "w+")

        # Write to file
        planeDefFile.write(f"{normal[0]}\n")
        planeDefFile.write(f"{normal[1]}\n")
        planeDefFile.write(f"{normal[2]}\n")
        planeDefFile.write(f"{rhsConstant}\n")

        # Finally, display the plane
        detector.draw_plane((normal[0], normal[1], normal[2], rhsConstant), center=centroid)

capturePlane()