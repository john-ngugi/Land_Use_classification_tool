import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import pandas as pd
from collections import defaultdict

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)





class ResidualBlock(nn.Module):
    """Residual block for better gradient flow"""
    def __init__(self, in_size, out_size, dropout=0.3):
        super(ResidualBlock, self).__init__()
        self.fc = nn.Linear(in_size, out_size)
        self.bn = nn.BatchNorm1d(out_size)
        self.dropout = nn.Dropout(dropout)
        self.shortcut = nn.Linear(in_size, out_size) if in_size != out_size else nn.Identity()
        
    def forward(self, x):
        residual = self.shortcut(x)
        out = torch.relu(self.bn(self.fc(x)))
        out = self.dropout(out)
        return out + residual


# Custom Dataset with stratified sampling support
class SpectralDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

# DNN Model Architecture
class SpectralClassifier(nn.Module):
    def __init__(self, input_size=21, num_classes=None, hidden_sizes=[128, 64, 32], 
                 dropout_rates=None, use_residual=False):
        super(SpectralClassifier, self).__init__()
        
        if dropout_rates is None:
            dropout_rates = [0.3, 0.4, 0.5]  # Increasing dropout in deeper layers
        
        assert len(dropout_rates) == len(hidden_sizes), "dropout_rates must match hidden_sizes length"
        
        self.use_residual = use_residual
        layers = []
        prev_size = input_size
        
        # Hidden layers with BatchNorm and Dropout
        for hidden_size, dropout in zip(hidden_sizes, dropout_rates):
            if use_residual:
                layers.append(ResidualBlock(prev_size, hidden_size, dropout))
            else:
                layers.extend([
                    nn.Linear(prev_size, hidden_size),
                    nn.BatchNorm1d(hidden_size),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                ])
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, num_classes))
        
        self.network = nn.Sequential(*layers)
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Kaiming initialization"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.network(x)

