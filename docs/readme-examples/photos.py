import PIL.Image
import pixeltable as pxt
import torch
from pixeltable.func import Batch
from torchvision.transforms.functional import to_tensor

model = torch.load('/models/quality.pt', weights_only=False).eval()  # your own PyTorch model


@pxt.udf(batch_size=32)
def rate_quality(images: Batch[PIL.Image.Image]) -> Batch[float]:
    batch = torch.stack([to_tensor(img) for img in images])
    return model(batch).squeeze(1).tolist()


TableModel = pxt.model_base()


class Photos(TableModel, name='photos'):
    image: pxt.Image
    label: pxt.Int  # class index
    quality = rate_quality(image.convert('RGB').resize((224, 224)))
