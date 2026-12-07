"""The CNN from my assignment, as a small PyTorch module.

Same shape as the notebook in my Mango_Leaf_CNN_Assignment repo: 3 conv
blocks (16, 32, 64 filters), 64x64 images, then a dense head. I kept it
exactly like that on purpose, so the app really is the assignment model
put into a web app, not a different model with the same name.
"""

import torch.nn as nn


class MangoCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        # block 1: 64x64 -> 32x32
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        # block 2: 32x32 -> 16x16
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        # block 3: 16x16 -> 8x8
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu = nn.ReLU()

        # after 3 pools a 64x64 image is 8x8 with 64 channels
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x
