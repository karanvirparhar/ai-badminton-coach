import numpy as np


def calculate_angle(point_a, point_b, point_c):
  point_a = np.array(point_a)
  point_b = np.array(point_b)
  point_c = np.array(point_c)
  radians = np.arctan2(
      point_c[1] - point_b[1], point_c[0] - point_b[0]
  ) - np.arctan2(
      point_a[1] - point_b[1], point_a[0] - point_b[0]
  )
  angle = abs(radians * 180.0 / np.pi)
  return 360 - angle if angle > 180 else angle


def calculate_torsion(left_hip, right_hip, left_shoulder, right_shoulder):
  hip_angle = np.degrees(np.arctan2(
      right_hip[1] - left_hip[1], right_hip[0] - left_hip[0]
  ))
  shoulder_angle = np.degrees(np.arctan2(
      right_shoulder[1] - left_shoulder[1],
      right_shoulder[0] - left_shoulder[0],
  ))
  torsion = abs(shoulder_angle - hip_angle)
  return 360 - torsion if torsion > 180 else torsion