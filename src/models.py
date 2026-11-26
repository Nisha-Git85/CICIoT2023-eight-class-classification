import torch
from torch import nn

class MLP(nn.Module):
    def __init__(self):
        super().__init__(); self.layers=nn.Sequential(nn.Linear(39,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,8))
    def forward(self,x): return self.layers(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__(); self.layers=nn.Sequential(nn.Conv1d(1,32,3,padding=1),nn.ReLU(),nn.Conv1d(32,64,3,padding=1),nn.ReLU(),nn.Flatten(),nn.Linear(64*39,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,8))
    def forward(self,x): return self.layers(x.unsqueeze(1))

