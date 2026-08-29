import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.double_conv(x)

class SegmentationHead(nn.Module):
    def __init__(self, in_channels, out_channels, hidden_channels=32):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1)
        )
    def forward(self, x):
        return self.block(x)

class BaseUNet(nn.Module):
    def __init__(self, n_channels=1, n_classes=3, start_filts=32):
        super(BaseUNet, self).__init__()
        f = [start_filts * (2**i) for i in range(5)]
        self.inc = DoubleConv(n_channels, f[0])
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f[0], f[1]))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f[1], f[2]))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f[2], f[3]))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f[3], f[4]))
        self.up1 = nn.ConvTranspose2d(f[4], f[3], kernel_size=2, stride=2)
        self.conv1 = DoubleConv(f[4], f[3])
        self.up2 = nn.ConvTranspose2d(f[3], f[2], kernel_size=2, stride=2)
        self.conv2 = DoubleConv(f[3], f[2])
        self.up3 = nn.ConvTranspose2d(f[2], f[1], kernel_size=2, stride=2)
        self.conv3 = DoubleConv(f[2], f[1])
        self.up4 = nn.ConvTranspose2d(f[1], f[0], kernel_size=2, stride=2)
        self.conv4 = DoubleConv(f[1], f[0])
        self.outc = nn.Conv2d(f[0], n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        u1 = self.up1(x5)
        u1 = self.conv1(torch.cat([x4, u1], dim=1))
        u2 = self.up2(u1)
        u2 = self.conv2(torch.cat([x3, u2], dim=1))
        u3 = self.up3(u2)
        u3 = self.conv3(torch.cat([x2, u3], dim=1))
        u4 = self.up4(u3)
        u4 = self.conv4(torch.cat([x1, u4], dim=1))
        # [FIX] Return output of the last decoder layer (u4), not input (x)
        return self.outc(u4)

class DeepSupervisionUNet(BaseUNet):
    def __init__(self, n_channels=1, start_filts=32, use_guidance=True):
        super(DeepSupervisionUNet, self).__init__(n_channels, n_classes=3, start_filts=start_filts)
        del self.outc
        self.use_guidance = use_guidance
        f = [start_filts * (2**i) for i in range(5)]
        self.head_l1 = SegmentationHead(f[2], 2, hidden_channels=16) 
        if self.use_guidance:
            self.head_l2 = SegmentationHead(f[1] + 2, 3, hidden_channels=32) 
            self.head_l3 = SegmentationHead(f[0] + 3, 3, hidden_channels=32) 
        else:
            self.head_l2 = SegmentationHead(f[1], 3, hidden_channels=32) 
            self.head_l3 = SegmentationHead(f[0], 3, hidden_channels=32)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        u1 = self.up1(x5)
        u1 = self.conv1(torch.cat([x4, u1], dim=1))
        u2 = self.up2(u1)
        u2 = self.conv2(torch.cat([x3, u2], dim=1))
        logits_l1 = self.head_l1(u2) 
        u3 = self.up3(u2)
        u3 = self.conv3(torch.cat([x2, u3], dim=1))
        if self.use_guidance:
            l1_up = F.interpolate(logits_l1, size=u3.shape[2:], mode='bilinear', align_corners=True)
            l1_guide = F.softmax(l1_up, dim=1)
            u3_input = torch.cat([u3, l1_guide], dim=1)
        else:
            u3_input = u3
        logits_l2 = self.head_l2(u3_input) 
        u4 = self.up4(u3)
        u4 = self.conv4(torch.cat([x1, u4], dim=1))
        if self.use_guidance:
            l2_up = F.interpolate(logits_l2, size=u4.shape[2:], mode='bilinear', align_corners=True)
            l2_guide = F.softmax(l2_up, dim=1)
            u4_input = torch.cat([u4, l2_guide], dim=1)
        else:
            u4_input = u4
        logits_l3 = self.head_l3(u4_input) 
        logits_l1_out = F.interpolate(logits_l1, size=x.shape[2:], mode='bilinear', align_corners=True)
        logits_l2_out = F.interpolate(logits_l2, size=x.shape[2:], mode='bilinear', align_corners=True)
        return logits_l1_out, logits_l2_out, logits_l3