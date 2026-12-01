"""Flatten-based heads; filename avoids shadowing the project's models package."""
import os
from torch import nn


class AuxiliaryMLP128(nn.Module):
    def __init__(self,num_classes=10):
        super().__init__()
        self.classifier=nn.Sequential(nn.Flatten(start_dim=1),nn.Linear(32768,128),
                                      nn.ReLU(inplace=False),nn.Linear(128,num_classes))
    def forward(self,x):return self.classifier(x)


class AuxiliaryLinear(nn.Module):
    def __init__(self,num_classes=10):
        super().__init__();self.classifier=nn.Sequential(nn.Flatten(start_dim=1),nn.Linear(32768,num_classes))
    def forward(self,x):return self.classifier(x)


def build_auxiliary(architecture=None):
    name=architecture or os.environ.get('HSFL_AUX_ARCH')
    if name not in ('MLP128','Linear'):raise ValueError('Explicit MLP128/Linear architecture required')
    return {'MLP128':AuxiliaryMLP128,'Linear':AuxiliaryLinear}[name]()
