import torch
from torch import nn
import torch.nn.functional as F

# Extraction
class Transient2volumn_gray(nn.Module):
    def __init__(self, nf0, in_channels, \
                 norm=nn.InstanceNorm3d):
        super(Transient2volumn_gray, self).__init__()
        ###############################################
        # assert in_channels == 1
        weights = np.zeros((in_channels, in_channels, 3, 3, 3), dtype=np.float32)
        weights[:, :, 1:, 1:, 1:] = 1.0
        tfweights = torch.from_numpy(weights / np.sum(weights))
        tfweights.requires_grad = True
        self.weights = nn.Parameter(tfweights)

        ##############################################
        self.conv1 = nn.Sequential(
            # begin, no norm
            nn.ReplicationPad3d(1),
            nn.Conv3d(in_channels,
                      nf0 * 1,
                      kernel_size=[3, 3, 3],
                      padding=0,
                      stride=[2, 2, 2],
                      bias=True),
            ResConv3D(nf0 * 1, inplace=False),
            ResConv3D(nf0 * 1, inplace=False)
        )

    def forward(self, x0):
        # x0 is from 0 to 1
        x0_conv = F.conv3d(x0, self.weights, \
                           bias=None, stride=2, padding=1, dilation=1, groups=1)
        x1 = self.conv1(x0)
        re = torch.cat([x0_conv, x1], dim=1)
        return re

# Refinement
class DLK(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.att_conv1 = nn.Conv3d(dim, dim, kernel_size=5, stride=1, padding=2, groups=dim)
        self.att_conv2 = nn.Conv3d(dim, dim, kernel_size=7, stride=1, padding=9, groups=dim, dilation=3)

        self.spatial_se = nn.Sequential(
            nn.Conv3d(in_channels=2, out_channels=2, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
        self.refine_chann = dim
        self.refine = nn.Sequential(
            nn.Conv3d(self.refine_chann, self.refine_chann * 2, 7, stride=(1, 1, 1), padding=3, dilation=1, bias=True),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
            nn.Conv3d(self.refine_chann * 2, self.refine_chann * 2, 5, stride=(1, 1, 1), padding=2, dilation=1,
                      bias=True),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
            nn.Conv3d(self.refine_chann * 2, self.refine_chann, 3, stride=(1, 1, 1), padding=1, dilation=1, bias=True),
            nn.LeakyReLU(negative_slope=0.2, inplace=False))
        # Adaptive Fusion
        self.cam = CAM(inc=4, fusion='adaptive')

    def forward(self, x):
        # x = self.refine(x)
        att1 = self.att_conv1(x)
        att2 = self.att_conv2(att1)
        att = torch.cat([att1, att2], dim=1)
        avg_att = torch.mean(att, dim=1, keepdim=True)
        max_att, _ = torch.max(att, dim=1, keepdim=True)
        att = torch.cat([avg_att, max_att], dim=1)
        att = self.spatial_se(att)
        output1 = att1 * att[:, 0, :, :, :].unsqueeze(1) + att2 * att[:, 1, :, :, :].unsqueeze(1)
        # output1 = output + x
        output2 = self.refine(x)
        output = self.cam(output1, output2)
        return output

# Projection
class Rendering(nn.Module):

    def __init__(self, nf0, out_channels, \
                 norm=nn.InstanceNorm2d, isdep=False):
        super(Rendering, self).__init__()

        ######################################
        # assert out_channels == 1
        self.out_channels = out_channels
        weights = np.zeros((out_channels, out_channels * 2, 1, 1), dtype=np.float32)
        if isdep:
            weights[:, out_channels:, :, :] = 1.0
        else:
            weights[:, :out_channels, :, :] = 1.0
        tfweights = torch.from_numpy(weights)
        tfweights.requires_grad = True
        self.weights = nn.Parameter(tfweights)

        self.resize = Interpsacle2d(factor=2, gain=1, align_corners=False)

        #######################################
        self.conv1 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(nf0 * 1,
                      nf0 * 1,
                      kernel_size=3,
                      padding=0,
                      stride=1,
                      bias=True),
            ResConv2D(nf0 * 1, inplace=False),
            ResConv2D(nf0 * 1, inplace=False),
        )

        self.conv2 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(nf0 * 1 + out_channels,
                      nf0 * 2,
                      kernel_size=3,
                      padding=0,
                      stride=1,
                      bias=True),
            ResConv2D(nf0 * 2, inplace=False),
            ResConv2D(nf0 * 2, inplace=False),

            nn.ReflectionPad2d(1),
            nn.Conv2d(nf0 * 2,
                      out_channels,
                      kernel_size=3,
                      padding=0,
                      stride=1,
                      bias=True),
        )

    def forward(self, x0):

        dim = x0.shape[1] // 2
        x0_im = x0[:, 0:self.out_channels, :, :]
        x0_dep = x0[:, dim:dim + self.out_channels, :, :]
        x0_raw_128 = torch.cat([x0_im, x0_dep], dim=1)
        x0_raw_256 = self.resize(x0_raw_128)
        x0_conv_256 = F.conv2d(x0_raw_256, self.weights, \
                               bias=None, stride=1, padding=0, dilation=1, groups=1)

        ###################################
        x1 = self.conv1(x0)
        x1_up = self.resize(x1)

        x2 = torch.cat([x0_conv_256, x1_up], dim=1)
        x2 = self.conv2(x2)

        re = x0_conv_256 + 1 * x2

        return re