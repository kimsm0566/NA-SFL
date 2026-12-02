"""FedOptima Aux: identical copy of reference_external/FedOptima/hsfl/model_data.AuxiliaryNetwork
(copied so importing it does not pull the reference package; equality is unit-tested)."""
import hashlib
import torch
from torch import nn


class AuxiliaryNetwork(nn.Module):
    model_type='auxiliary_net'
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(128,32,kernel_size=3,padding=1,bias=True),nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),nn.MaxPool2d(kernel_size=2,stride=2))
        self.classifier=nn.Linear(32*8*8,10)
        nn.init.kaiming_normal_(self.features[0].weight,mode='fan_out',nonlinearity='relu')
        nn.init.constant_(self.features[1].weight,1);nn.init.constant_(self.features[1].bias,0)
    def forward(self,inputs):return self.classifier(torch.flatten(self.features(inputs),start_dim=1))


def _seed(seed,*parts):
    text=':'.join(map(str,(seed,*parts)))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],'little')%(2**63-1)


def initial_auxiliary(seed=42):
    """As hsfl/model_data.make_models: Aux drawn from seed('fedoptima_auxiliary_initialization'), CPU RNG forked."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(_seed(seed,'fedoptima_auxiliary_initialization'))
        return AuxiliaryNetwork()
