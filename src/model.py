import torch
import torch.nn as nn
import torchvision.models as models
import logging

# Professional logging setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class CropDiseaseResNet(nn.Module):
    def __init__(self, num_classes: int = 10):
        """
        Crop Disease Classification Model using Pre-trained ResNet18.
        """
        super(CropDiseaseResNet, self).__init__()
        logging.info("Initializing ResNet18 Backbone for Transfer Learning...")
        
        # Loading pre-trained weights (Professional industry standard approach)
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        
        # Original fully connected layer features ko fetch karna
        in_features = self.backbone.fc.in_features
        
        # Custom classification head mapping to our specific crop classes
        self.backbone.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.4),  # Overfitting prevent karne ke liye dropout layer
            nn.Linear(256, num_classes)
        )
        logging.info(f"Model successfully reconfigured for {num_classes} crop categories.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass execution logic.
        """
        return self.backbone(x)

if __name__ == "__main__":
    # Smoke testing the model architecture with dummy data
    model = CropDiseaseResNet(num_classes=5)
    dummy_input = torch.randn(1, 3, 224, 224)
    output = model(dummy_input)
    print(f"Test Successful! Model Output Shape: {output.shape}")