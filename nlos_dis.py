import math
import torch
import torch.nn as nn
import clip
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class CLIP_Semantic(ModifiedResNet):
    def __init__(self, layers=(3, 4, 6, 3), pretrained=True, path=None, output_dim=1024, heads=32):
        super(CLIP_Semantic, self).__init__(layers=layers, output_dim=output_dim, heads=heads)

        ckpt = 'RN50' if path is None else path
        if pretrained:
            model, _ = clip.load(ckpt, device='cpu')
        self.load_state_dict(model.visual.state_dict())
        self.requires_grad_(False)

        del model

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        def stem(x):
            x = self.relu1(self.bn1(self.conv1(x)))
            x = self.relu2(self.bn2(self.conv2(x)))
            x = self.relu3(self.bn3(self.conv3(x)))
            # x = self.avgpool(x)
            return x

        # x = (x - self.mean) / self.std
        x = x.type(self.conv1.weight.dtype)
        x = stem(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        return x1, x2, x3



class Dis(nn.Module):
    def __init__(self, num_in_ch=1, num_feat=32, skip_connection=True, nheads=1, dhead=32):
        super(Dis, self).__init__()
        self.skip_connection = skip_connection
        norm = spectral_norm

        # 初始卷积
        self.conv0 = nn.Conv2d(num_in_ch, num_feat, kernel_size=3, stride=1, padding=1)

        # 第一层
        self.conv1 = norm(nn.Conv2d(num_feat, num_feat * 2, 4, 2, 1, bias=False))  # 64通道
        self.conv1_sen = nn.Conv2d(256, num_feat * 2, kernel_size=1)  # 256->64
        self.att1 = TransformerSP(in_channels=num_feat * 2, n_heads=nheads,
                                               d_head=dhead, context_dim=num_feat * 2)
        self.conv1_out = norm(nn.Conv2d(num_feat * 4, num_feat * 2, 3, 1, 1))

        # 第二层
        self.conv2 = norm(nn.Conv2d(num_feat * 2, num_feat * 4, 4, 2, 1, bias=False))  # 128通道
        self.conv2_sen = nn.Conv2d(512, num_feat * 4, kernel_size=1)  # 512->128
        self.att2 = TransformerSP(in_channels=num_feat * 4, n_heads=nheads,
                                               d_head=dhead, context_dim=num_feat * 4)
        self.conv2_out = norm(nn.Conv2d(num_feat * 8, num_feat * 4, 3, 1, 1))

        # 第三层
        self.conv3 = norm(nn.Conv2d(num_feat * 4, num_feat * 8, 4, 2, 1, bias=False))  # 256通道
        self.conv3_sen = nn.Conv2d(1024, num_feat * 8, kernel_size=1)  # 1024->256
        self.att3 = TransformerSP(in_channels=num_feat * 8, n_heads=nheads,
                                               d_head=dhead, context_dim=num_feat * 8)
        self.conv3_out = norm(nn.Conv2d(num_feat * 16, num_feat * 8, 3, 1, 1))

        # 上采样
        self.conv4 = norm(nn.Conv2d(num_feat * 8, num_feat * 4, 3, 1, 1, bias=False))
        self.conv5 = norm(nn.Conv2d(num_feat * 4, num_feat * 2, 3, 1, 1, bias=False))
        self.conv6 = norm(nn.Conv2d(num_feat * 2, num_feat, 3, 1, 1, bias=False))
        self.conv7 = nn.Conv2d(num_feat, 1, 3, 1, 1)

        # init_weights(self, init_type='orthogonal')

    def forward(self, x, semantic1, semantic2, semantic3):
        # 第一层处理
        x0 = F.leaky_relu(self.conv0(x), negative_slope=0.2, inplace=True)
        x1 = F.leaky_relu(self.conv1(x0), negative_slope=0.2, inplace=True)
        x1_sen = F.leaky_relu(self.conv1_sen(semantic1), negative_slope=0.2, inplace=True)
        # x1_att = self.att1(x1, x1_sen)
        x1_att = self.att1(x1_sen, x1)
        x1_cat = torch.cat([x1, x1_att], dim=1)  # 64+64=128通道
        x1_out = F.leaky_relu(self.conv1_out(x1_cat), negative_slope=0.2, inplace=True)  # 1 64 64 64

        x2 = F.leaky_relu(self.conv2(x1_out), negative_slope=0.2, inplace=True)
        x2_sen = F.leaky_relu(self.conv2_sen(semantic2), negative_slope=0.2, inplace=True)
        # x2_att = self.att2(x2, x2_sen)
        x2_att = self.att2(x2_sen, x2)
        x2_cat = torch.cat([x2, x2_att], dim=1)
        x2_out = F.leaky_relu(self.conv2_out(x2_cat), negative_slope=0.2, inplace=True)  # 1 128 32 32

        x3 = F.leaky_relu(self.conv3(x2_out), negative_slope=0.2, inplace=True)
        x3_sen = F.leaky_relu(self.conv3_sen(semantic3), negative_slope=0.2, inplace=True)
        # x3_att = self.att3(x3, x3_sen)
        x3_att = self.att3(x3_sen, x3)
        x3_cat = torch.cat([x3, x3_att], dim=1)
        x3_out = F.leaky_relu(self.conv3_out(x3_cat), negative_slope=0.2, inplace=True)  # 1 256 16 16

        if self.skip_connection:
            x3_out = x3_out + x3
        x4 = F.interpolate(x3_out, scale_factor=2, mode='bilinear', align_corners=False)
        x4 = F.leaky_relu(self.conv4(x4), negative_slope=0.2, inplace=True)  # 1 128 32 32
        if self.skip_connection:
            x2_out = x2_out + x4
        x5 = F.interpolate(x2_out, scale_factor=2, mode='bilinear', align_corners=False)
        x5 = F.leaky_relu(self.conv5(x5), negative_slope=0.2, inplace=True)  # 1 64 64 64
        if self.skip_connection:
            x1_out = x1_out + x5
        x6 = F.interpolate(x1_out, scale_factor=2, mode='bilinear', align_corners=False)
        x6 = F.leaky_relu(self.conv6(x6), negative_slope=0.2, inplace=True)  # 1 32 128 128
        out = self.conv7(x6)

        return out  # 1 1 128 128




