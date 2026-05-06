import numpy as np
from torchvision import utils


def show_batch(images, title: str = ""):
    inp = images.numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    inp = std * inp + mean
    inp = np.clip(inp, 0, 1)

    import matplotlib.pyplot as plt

    plt.imshow(inp)
    if title:
        plt.title(title)
    plt.axis("off")


def make_grid_from_loader(train_loader, n: int = 24):
    images, _ = next(iter(train_loader))
    return utils.make_grid(images[:n], nrow=6)
