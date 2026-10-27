"""Calculate joint angles from 2D body-landmark coordinates."""

import numpy as np


def calculate_angle(point_a, point_b, point_c):
  # Measure the angle at point_b using the two lines that meet there.
  point_a = np.array(point_a)
  point_b = np.array(point_b)
  point_c = np.array(point_c)
  radians = np.arctan2(
      point_c[1] - point_b[1], point_c[0] - point_b[0]
  ) - np.arctan2(
      point_a[1] - point_b[1], point_a[0] - point_b[0]
  )
  angle = abs(radians * 180.0 / np.pi)
  # Convert angles over 180 degrees to the smaller joint angle.
  return 360 - angle if angle > 180 else angle


def calculate_torsion(left_hip, right_hip, left_shoulder, right_shoulder):
  # Compare the direction of the shoulder line with the hip line.
  hip_angle = np.degrees(np.arctan2(
      right_hip[1] - left_hip[1], right_hip[0] - left_hip[0]
  ))
  shoulder_angle = np.degrees(np.arctan2(
      right_shoulder[1] - left_shoulder[1],
      right_shoulder[0] - left_shoulder[0],
  ))
  torsion = abs(shoulder_angle - hip_angle)
  return 360 - torsion if torsion > 180 else torsion