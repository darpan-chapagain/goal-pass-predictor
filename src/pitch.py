"""pitch geometry. statsbomb pitch is 120 x 80, attacking towards x = 120"""
import numpy as np

GOAL_X = 120
GOAL_Y = 40
# goal is 8 yards wide
LEFT_POST_Y = 36
RIGHT_POST_Y = 44


def distanceToGoal(x, y):
    """distance to the middle of the goal, in yards"""
    return np.sqrt((GOAL_X - x) ** 2 + (GOAL_Y - y) ** 2)


def goalAngle(x, y):
    """angle between the two posts from (x, y), in radians"""
    toLeftPost = np.arctan2(LEFT_POST_Y - y, GOAL_X - x)
    toRightPost = np.arctan2(RIGHT_POST_Y - y, GOAL_X - x)
    return np.abs(toRightPost - toLeftPost)


def sideOfLine(ax, ay, bx, by, px, py):
    """which side of the line a to b the point p is on (+, - or 0)"""
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def inShotCone(shotX, shotY, playerX, playerY):
    """true if the player is inside the triangle shooter, left post, right post"""
    first = sideOfLine(shotX, shotY, GOAL_X, LEFT_POST_Y, playerX, playerY)
    second = sideOfLine(GOAL_X, LEFT_POST_Y, GOAL_X, RIGHT_POST_Y, playerX, playerY)
    third = sideOfLine(GOAL_X, RIGHT_POST_Y, shotX, shotY, playerX, playerY)
    # inside = same side of all 3 edges
    allPositive = first >= 0 and second >= 0 and third >= 0
    allNegative = first <= 0 and second <= 0 and third <= 0
    return allPositive or allNegative