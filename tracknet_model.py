"""TrackNetV3 network definitions.

Vendored from https://github.com/qaz812345/TrackNetV3 (MIT License), the
reference implementation of "TrackNetV3: Enhancing ShuttleCock Tracking with
Augmentations and Trajectory Rectification" (Chen et al., 2023).

Only the TrackNet trajectory-prediction network is kept here. The InpaintNet
rectification stage is intentionally deferred; see DESIGN.md for the planned
follow-up.
"""

import torch
import torch.nn as nn


class Conv2DBlock(nn.Module):
  """Conv2D + BN + ReLU."""

  def __init__(self, in_dim, out_dim, **kwargs):
    super(Conv2DBlock, self).__init__(**kwargs)
    self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding="same", bias=False)
    self.bn = nn.BatchNorm2d(out_dim)
    self.relu = nn.ReLU()

  def forward(self, x):
    x = self.conv(x)
    x = self.bn(x)
    x = self.relu(x)
    return x


class Double2DConv(nn.Module):
  """Conv2DBlock x 2."""

  def __init__(self, in_dim, out_dim):
    super(Double2DConv, self).__init__()
    self.conv_1 = Conv2DBlock(in_dim, out_dim)
    self.conv_2 = Conv2DBlock(out_dim, out_dim)

  def forward(self, x):
    x = self.conv_1(x)
    x = self.conv_2(x)
    return x


class Triple2DConv(nn.Module):
  """Conv2DBlock x 3."""

  def __init__(self, in_dim, out_dim):
    super(Triple2DConv, self).__init__()
    self.conv_1 = Conv2DBlock(in_dim, out_dim)
    self.conv_2 = Conv2DBlock(out_dim, out_dim)
    self.conv_3 = Conv2DBlock(out_dim, out_dim)

  def forward(self, x):
    x = self.conv_1(x)
    x = self.conv_2(x)
    x = self.conv_3(x)
    return x


class TrackNet(nn.Module):
  """Heatmap-predicting encoder-decoder over a sequence of frames."""

  def __init__(self, in_dim, out_dim):
    super(TrackNet, self).__init__()
    self.down_block_1 = Double2DConv(in_dim, 64)
    self.down_block_2 = Double2DConv(64, 128)
    self.down_block_3 = Triple2DConv(128, 256)
    self.bottleneck = Triple2DConv(256, 512)
    self.up_block_1 = Triple2DConv(768, 256)
    self.up_block_2 = Double2DConv(384, 128)
    self.up_block_3 = Double2DConv(192, 64)
    self.predictor = nn.Conv2d(64, out_dim, (1, 1))
    self.sigmoid = nn.Sigmoid()

  def forward(self, x):
    x1 = self.down_block_1(x)
    x = nn.MaxPool2d((2, 2), stride=(2, 2))(x1)
    x2 = self.down_block_2(x)
    x = nn.MaxPool2d((2, 2), stride=(2, 2))(x2)
    x3 = self.down_block_3(x)
    x = nn.MaxPool2d((2, 2), stride=(2, 2))(x3)
    x = self.bottleneck(x)
    x = torch.cat([nn.Upsample(scale_factor=2)(x), x3], dim=1)
    x = self.up_block_1(x)
    x = torch.cat([nn.Upsample(scale_factor=2)(x), x2], dim=1)
    x = self.up_block_2(x)
    x = torch.cat([nn.Upsample(scale_factor=2)(x), x1], dim=1)
    x = self.up_block_3(x)
    x = self.predictor(x)
    x = self.sigmoid(x)
    return x


def build_tracknet(seq_len, bg_mode=""):
  """Create a TrackNet matching an upstream checkpoint's configuration.

  Mirrors utils.general.get_model('TrackNet', ...) from the upstream repo:
  the input channel count depends on how the background estimate is fed.

  Args:
    seq_len (int): Number of consecutive frames per input window.
    bg_mode (str): Background handling used at training time.
        - '': raw RGB frames only (L*3 input channels)
        - 'concat': a median background image is prepended ((L+1)*3 channels)

  Returns:
    (TrackNet): Network expecting (N, in_dim, 288, 512) float input in [0, 1]
    and producing (N, seq_len, 288, 512) shuttle heatmaps.
  """
  if bg_mode == "subtract":
    return TrackNet(in_dim=seq_len, out_dim=seq_len)
  if bg_mode == "subtract_concat":
    return TrackNet(in_dim=seq_len * 4, out_dim=seq_len)
  if bg_mode == "concat":
    return TrackNet(in_dim=(seq_len + 1) * 3, out_dim=seq_len)
  if bg_mode == "":
    return TrackNet(in_dim=seq_len * 3, out_dim=seq_len)
  raise ValueError(f"Unsupported TrackNet background mode: {bg_mode!r}")