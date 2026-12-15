import torch
import torchvision
from torch.utils.data import DataLoader

from photos import Photos, TableModel

NUM_CLASSES = 10

TableModel.bind_all('photos')
good_images = Photos.where(Photos.quality > 0.8).select(
    Photos.label, image=Photos.image.convert('RGB').resize((224, 224))
)
dataset = good_images.to_pytorch_dataset()

# simplified training loop example
net = torchvision.models.resnet18(weights='DEFAULT')
net.fc = torch.nn.Linear(net.fc.in_features, NUM_CLASSES)
optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4)
loader = DataLoader(dataset, batch_size=64)
for epoch in range(10):
    for batch in loader:
        images, labels = batch['image'], batch['label']  # shapes (N, 3, 224, 224) and (N,), with N <= 64
        loss = torch.nn.functional.cross_entropy(net(images), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
torch.save(net.state_dict(), 'classifier.pt')
