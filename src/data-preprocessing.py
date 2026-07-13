import os
import logging
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def get_data_transformers():
    """
    Returns standard professional transforms for training and validation.
    Includes data augmentation to prevent overfitting.
    """
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def create_data_loaders(data_dir: str, batch_size: int = 32):
    """
    Scans data directory and builds PyTorch DataLoaders natively.
    """
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    
    if not os.path.exists(train_dir) or not os.path.exists(val_dir):
        logging.warning(f"Data directories missing at {data_dir}. Please organize into 'train/' and 'val/' subfolders.")
        return None, None
        
    train_transform, val_transform = get_data_transformers()
    
    train_dataset = ImageFolder(root=train_dir, transform=train_transform)
    val_dataset = ImageFolder(root=val_dir, transform=val_transform)
    
    logging.info(f"Loaded {len(train_dataset)} training samples across {len(train_dataset.classes)} classes.")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loader, val_loader

if __name__ == "__main__":
    # Smoke testing pipeline logic
    t, v = get_data_transformers()
    print("Transforms setup: Successful")