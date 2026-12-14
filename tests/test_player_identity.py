import unittest
from unittest.mock import patch

import player_identity


def _candidate(center_x, frame_number, score=0.8):
  return {
      "bbox": [center_x - 30, 400, 60, 120],
      "frame_number": frame_number,
      "score": score,
  }


class TestMainCourtPicker(unittest.TestCase):
  def test_best_two_figure_frame_prefers_center_court_pair(self):
    side_court_pair = [
        _candidate(100, 1, score=0.99),
        _candidate(280, 1, score=0.98),
    ]
    center_court_pair = [
        _candidate(430, 2, score=0.65),
        _candidate(630, 2, score=0.64),
    ]

    selected = player_identity._best_two_figure_frame(
        side_court_pair + center_court_pair, width=1000, height=800
    )

    self.assertEqual(selected, center_court_pair)

  def test_best_two_figure_frame_rejects_pairs_outside_center_court(self):
    side_court_pair = [
        _candidate(80, 1),
        _candidate(260, 1),
    ]

    self.assertIsNone(player_identity._best_two_figure_frame(
        side_court_pair, width=1000, height=800
    ))

  def test_best_two_figure_frame_rejects_pair_spanning_side_courts(self):
    pair_spanning_frame = [
        _candidate(100, 1),
        _candidate(900, 1),
    ]

    self.assertIsNone(player_identity._best_two_figure_frame(
        pair_spanning_frame, width=1000, height=800
    ))

  def test_best_two_figure_frame_keeps_center_court_edge_players(self):
    pair_near_right_court_edge = [
        _candidate(730, 1),
        _candidate(780, 1),
    ]

    self.assertEqual(
        player_identity._best_two_figure_frame(
            pair_near_right_court_edge, width=1000, height=800
        ),
        pair_near_right_court_edge,
    )

  def test_cluster_fallback_keeps_the_center_court_pair(self):
    class DistinctPeople:
      @staticmethod
      def similarity(_first, _second):
        return 0.0

    candidates = [
        {**_candidate(100, index), "embedding": index}
        for index in range(3)
    ]
    candidates += [
        {**_candidate(430, index), "embedding": index + 3}
        for index in range(3)
    ]
    candidates += [
        {**_candidate(630, index), "embedding": index + 6}
        for index in range(3)
    ]

    with patch.object(
        player_identity, "get_reidentifier", return_value=DistinctPeople()
    ):
      clusters = player_identity._cluster_candidates_into_persons(
          candidates, frame_w=1000, frame_h=800
      )

    centers = [
        sum(candidate["bbox"][0] + candidate["bbox"][2] / 2
            for candidate in cluster["candidates"])
        / len(cluster["candidates"])
        for cluster in clusters
    ]
    self.assertEqual(centers, [430, 630])
