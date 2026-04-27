import torch
from torch import nn
from gen_clip.models.utils_pytorch import lct_1_10
from gen_clip.models.generator import RRDBNet

class Gen(nn.Module):
    def __init__(self, basedim=3, in_ch=1, out_ch=1, spatial=64, tlen=256, bin_len=0.02, views=1, wall_size=2):
        super(Gen, self).__init__()
        self.in_channels = in_ch
        self.out_channels = out_ch
        self.spatial = spatial
        self.tlen = tlen
        self.bin_len = bin_len
        self.views = views
        self.wall_size = wall_size
        # Extraction
        self.down_net = Transient2volumn_gray(nf0=basedim, in_channels=self.in_channels)
        # Transform
        # self.tra2vlo = fk_1_10.lct_fk(spatial=self.spatial, crop=self.tlen, bin_len=self.bin_len,
        #                               dnum=basedim + self.in_channels)
        self.tra2vlo = lct_1_10.lct(spatial=self.spatial, crop=self.tlen, wall_size=self.wall_size,
                                    bin_len=self.bin_len, method='lct', dnum=basedim + self.in_channels)
        # Refinement
        self.refine = DLK(dim=4)

        # Projection
        self.rendernet = Rendering(nf0=(basedim * 1 + self.in_channels) * 2, out_channels=self.out_channels)
        self.depnet = Rendering(nf0=(basedim * 1 + self.in_channels) * 2, out_channels=self.out_channels, isdep=True)
        # GAN
        self.rrdb = RRDBNet(in_nc=1, out_nc=1, nf=32, nb=5, gc=16)

    # def forward(self, inputs, target=None, n_views=0):
    def forward(self, inputs, target=None, n_views=1):
        # if self.training:
        #     inputs = self.noise(inputs)
        # else:
        #     inputs = inputs
        inputs = self.noise(inputs)
        inputs = self.normalize(inputs)  # b 1 512 h w
        fea = self.down_net(inputs)

        # --------------- LCT
        vlo_lct = self.tra2vlo(fea, [0, 0, 0], [self.tlen, self.tlen, self.tlen])  # b,4,256,64,64

        zdim = vlo_lct.shape[2]
        zdimnew = zdim * 100 // 128
        vlo_lct = vlo_lct[:, :, :zdimnew]
        vlo_lct = nn.ReLU()(vlo_lct)
        vlo_lct = self.normalize(vlo_lct)
        results = self.refine(vlo_lct)

        # raw = self.visnet(results)

        rendered_img = self.rendernet(raw)
        rendered_img = rendered_img.reshape(inputs.shape[0], -1, *rendered_img.shape[-3:])
        rendered_depth = self.depnet(raw)
        rendered_depth = rendered_depth.reshape(inputs.shape[0], -1, *rendered_img.shape[-3:])
        rendered_depth = torch.mean(rendered_depth, dim=2, keepdim=True)

        # refine_intensity = rendered_img * 2 - 1
        # refine_dep = rendered_depth * 2 - 1

        refine_intensity = rendered_img.reshape(-1, 1, 128, 128)
        refine_dep = rendered_depth.reshape(-1, 1, 128, 128)
        # refine_intensity, target = self.rrdb(refine_intensity, target, n_views)
        refine_intensity = self.rrdb(refine_intensity)
        return results, refine_intensity, refine_dep, target



