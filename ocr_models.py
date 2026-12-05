import math
import random

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset
from torchvision import datasets, transforms

from ocr_data import BLANK, DIGITS, digit_canvas, grayscale, line_image, segment


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
                         nn.BatchNorm2d(outputs), nn.SiLU())


class DigitCNN(nn.Sequential):
    def __init__(self):
        super().__init__(block(1, 24), nn.MaxPool2d(2), block(24, 48), nn.MaxPool2d(2),
                         block(48, 64), nn.AdaptiveAvgPool2d(3), nn.Flatten(),
                         nn.Linear(64 * 9, 96), nn.SiLU(), nn.Dropout(0.15), nn.Linear(96, 10))


class CRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList([
            nn.Sequential(block(1, 24), nn.MaxPool2d(2)),
            nn.Sequential(block(24, 40), nn.MaxPool2d(2)),
            nn.Sequential(block(40, 64), nn.MaxPool2d((2, 1))),
            nn.Sequential(block(64, 96), nn.MaxPool2d((2, 1))),
        ])
        self.projection = nn.Sequential(nn.Linear(96 * 3, 128), nn.LayerNorm(128), nn.Dropout(0.15))
        self.sequence = nn.LSTM(128, 96, num_layers=2, dropout=0.15,
                                bidirectional=True, batch_first=True)
        self.head = nn.Linear(192, len(DIGITS) + 1)

    def forward(self, images, lengths):
        features = images
        valid = lengths.to(images.device)
        for stage, factor in zip(self.encoder, (2, 1, 1, 1)):
            features = stage(features)
            columns = torch.arange(features.shape[-1], device=images.device)
            valid_columns = columns[None, :] < (valid * factor)[:, None]
            features = features.masked_fill(~valid_columns[:, None, None, :], 0)
        features = features.permute(0, 3, 1, 2).flatten(2)
        packed = pack_padded_sequence(self.projection(features), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        encoded, _ = self.sequence(packed)
        encoded, _ = pad_packed_sequence(encoded, batch_first=True)
        return self.head(encoded).log_softmax(-1)


class Lines(Dataset):
    def __init__(self, samples, training=False):
        self.samples, self.training = samples, training

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        return torch.from_numpy(line_image(grayscale(sample.path), self.training)), sample


def collate_lines(batch):
    images, samples = zip(*batch)
    widths = torch.tensor([image.shape[-1] for image in images])
    padded = torch.zeros((len(images), 1, images[0].shape[0], int(widths.max())))
    for index, image in enumerate(images):
        padded[index, 0, :, :image.shape[-1]] = image
    labels = [sample.label for sample in samples]
    lengths = widths // 4
    minimum = [len(label) + sum(a == b for a, b in zip(label, label[1:])) for label in labels]
    if any(int(steps) < required for steps, required in zip(lengths, minimum)):
        raise ValueError("A label needs more CTC frames than its image provides")
    targets = torch.tensor([int(digit) for label in labels for digit in label])
    return padded, lengths, targets, torch.tensor(list(map(len, labels))), samples


def mnist_image(image):
    return torch.from_numpy(digit_canvas(np.asarray(image))).unsqueeze(0)


def mnist_training(root):
    transform = transforms.Compose([
        transforms.RandomAffine(12, translate=(0.10, 0.10), scale=(0.8, 1.15), shear=8),
        transforms.Lambda(mnist_image),
    ])
    return datasets.MNIST(root, train=True, transform=transform, download=True)


class WeakCrops(Dataset):
    """Associate left-to-right crops only when the crop count matches the train label."""

    def __init__(self, samples):
        self.items = []
        self.accepted = 0
        for sample in samples:
            _, crops = segment(grayscale(sample.path))
            if len(crops) == len(sample.label):
                self.accepted += 1
                self.items.extend(zip(crops, map(int, sample.label)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        crop, label = self.items[index]
        return torch.from_numpy(crop).unsqueeze(0), label


def greedy_decode(log_probs):
    previous, output = BLANK, []
    for token in log_probs.argmax(-1).tolist():
        if token != previous and token != BLANK:
            output.append(DIGITS[token])
        previous = token
    return "".join(output)


def beam_decode(log_probs, width=8):
    """Prefix search with distinct blank and nonblank masses."""
    negative = -math.inf
    beams = {"": (0.0, negative)}
    for frame in log_probs.tolist():
        updated = {}

        def add(prefix, channel, value):
            if value == negative:
                return
            scores = updated.setdefault(prefix, [negative, negative])
            scores[channel] = float(np.logaddexp(scores[channel], value))

        for prefix, (blank, ink) in beams.items():
            total = float(np.logaddexp(blank, ink))
            add(prefix, 0, total + frame[BLANK])
            for digit, token in enumerate(DIGITS):
                if prefix.endswith(token):
                    add(prefix, 1, ink + frame[digit])
                    add(prefix + token, 1, blank + frame[digit])
                else:
                    add(prefix + token, 1, total + frame[digit])
        ranked = sorted(updated, key=lambda p: np.logaddexp(*updated[p]), reverse=True)
        beams = {p: updated[p] for p in ranked[:width]}
    return next(iter(beams))


@torch.inference_mode()
def segment_predict(model, gray, device):
    boxes, crops = segment(gray)
    if not crops:
        return "", boxes
    images = torch.from_numpy(np.stack(crops))[:, None].to(device)
    digits = model(images).argmax(-1).tolist()
    return "".join(DIGITS[index] for index in digits), boxes


@torch.inference_mode()
def line_predictions(model, loader, device, decoder=greedy_decode):
    model.eval()
    for images, lengths, _, _, samples in loader:
        output = model(images.to(device), lengths).cpu()
        for scores, length, sample in zip(output, lengths, samples):
            yield sample, decoder(scores[:int(length)])
