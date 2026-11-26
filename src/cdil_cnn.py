"""CDIL-CNN architecture used in the completed eight-class experiment.

Input: float tensor (batch, 39), using the existing training-fitted scaling.
Output: eight logits. Features form a within-record sequence, not temporal traffic.
Training and evaluation provenance is recorded in docs/cdil_cnn_source.md.
"""
import torch
from torch import nn
from torch.nn.utils import weight_norm

class CDILBlock(nn.Module):
    def __init__(self,cin,cout,dilation):
        super().__init__()
        self.conv=weight_norm(nn.Conv1d(cin,cout,3,padding=dilation,dilation=dilation,padding_mode='circular'))
        self.conv.weight.data.normal_(0,.01);self.conv.bias.data.normal_(0,.01)
        self.res=nn.Conv1d(cin,cout,1) if cin!=cout else None
        if self.res is not None:
            self.res.weight.data.normal_(0,.01);self.res.bias.data.normal_(0,.01)
    def forward(self,x):
        return torch.relu(self.conv(x))+(x if self.res is None else self.res(x))

class CDILCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(CDILBlock(1,20,1),CDILBlock(20,20,2),CDILBlock(20,20,4))
        self.classifier=nn.Linear(20,8)
    def forward(self,x):return self.classifier(self.conv(x.unsqueeze(1)).mean(dim=2))
