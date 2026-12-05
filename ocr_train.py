import time
from pathlib import Path
from random import Random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from ocr_data import BLANK, grayscale
from ocr_metrics import prediction_row
from ocr_models import (CRNN, DigitCNN, Lines, WeakCrops, collate_lines, greedy_decode,
                        line_predictions, mnist_training, seed_all, segment_predict)


def digit_rows(model, samples, device):
    model.eval()
    rows = []
    for sample in samples:
        prediction, boxes = segment_predict(model, grayscale(sample.path), device)
        rows.append(prediction_row(sample, prediction, crops=len(boxes)))
    return pd.DataFrame(rows)


def validation_score(frame):
    return float(frame.exact.mean()), -float(frame.edits.sum() / frame.length.sum())


def training_probe(train, validation, seed):
    # Match the validation size and reuse the same unaugmented lines each epoch.
    return Random(seed).sample(train, min(len(train), len(validation)))


def fit_digit(train, validation, root, device, seed, pretrain_epochs=3, adapt_epochs=8, fast=False):
    seed_all(seed)
    baseline = DigitCNN().to(device)
    mnist = mnist_training(Path(root) / "mnist")
    if fast:
        indices = torch.randperm(len(mnist))[:6000].tolist()
        mnist = Subset(mnist, indices)
    weak = WeakCrops(train)
    print(f"Weak supervision: {weak.accepted:,}/{len(train):,} lines, {len(weak):,} crops", flush=True)
    optimizer = torch.optim.AdamW(baseline.parameters(), lr=0.002)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    loader = DataLoader(mnist, batch_size=192, shuffle=True)
    history = []

    def step(images, labels):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(baseline(images.to(device)), labels.to(device))
        loss.backward()
        optimizer.step()
        return loss.detach()

    for epoch in range(1, pretrain_epochs + 1):
        baseline.train()
        losses = [step(images, labels) for images, labels in loader]
        mean_loss = torch.stack(losses).mean().item()
        history.append(dict(stage="MNIST", epoch=epoch, loss=mean_loss))
        print(f"Digit CNN pretraining {epoch:2d} | loss {mean_loss:.4f}", flush=True)

    probe = training_probe(train, validation, seed)

    def evaluate(epoch):
        frame = digit_rows(baseline, validation, device)
        exact, neg_cer = validation_score(frame)
        print(f"Digit CNN adaptation {epoch:2d} | exact {exact:.2%} | CER {-neg_cer:.2%}", flush=True)
        train_exact, train_neg_cer = validation_score(digit_rows(baseline, probe, device))
        history.append(dict(stage="ORAND", epoch=epoch, exact=exact, cer=-neg_cer,
                            train_exact=train_exact, train_cer=-train_neg_cer))
        return exact, neg_cer

    best_score = evaluate(0)
    best_state = {key: value.detach().cpu().clone() for key, value in baseline.state_dict().items()}
    if len(weak):
        optimizer = torch.optim.AdamW(baseline.parameters(), lr=0.0005)
        adaptation = DataLoader(weak, batch_size=128, shuffle=True)
        # Rehearse a small, fresh MNIST subset each epoch while adapting to noisy ORAND crops.
        for epoch in range(1, adapt_epochs + 1):
            baseline.train()
            losses = []
            for index, (images, labels) in enumerate(adaptation):
                if index % 4 == 0:
                    rehearsal = np.random.randint(len(mnist), size=min(32, len(images)))
                    extra_images, extra_labels = zip(*(mnist[int(i)] for i in rehearsal))
                    images = torch.cat((images, torch.stack(extra_images)))
                    labels = torch.cat((labels, torch.tensor(extra_labels)))
                losses.append(step(images, labels))
            score = evaluate(epoch)
            history[-1]["loss"] = torch.stack(losses).mean().item()
            if score > best_score:
                best_score = score
                best_state = {key: value.detach().cpu().clone() for key, value in baseline.state_dict().items()}
    baseline.load_state_dict(best_state)
    return baseline, pd.DataFrame(history), weak.accepted


def line_loader(samples, batch, training=False):
    return DataLoader(Lines(samples, training), batch_size=batch, shuffle=training,
                      collate_fn=collate_lines)


def fit_crnn(train, validation, device, seed, epochs=35, batch=24, checkpoint=None):
    seed_all(seed)
    model = CRNN().to(device)
    loader = line_loader(train, batch, training=True)
    val_loader = line_loader(validation, batch)
    probe_loader = DataLoader(
        Lines(training_probe(train, validation, seed)), batch_size=batch,
        collate_fn=collate_lines, generator=torch.Generator().manual_seed(seed))
    loss_fn = nn.CTCLoss(blank=BLANK)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00015)
    best_score, best_state = (-1, -float("inf"), -float("inf")), None
    history = []
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        losses = []
        for images, lengths, targets, target_lengths, _ in loader:
            optimizer.zero_grad(set_to_none=True)
            scores = model(images.to(device), lengths)
            loss = loss_fn(scores.transpose(0, 1), targets.to(device), lengths, target_lengths)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
        scheduler.step()
        model.eval()
        rows, validation_total = [], 0.0
        with torch.inference_mode():
            for images, lengths, targets, target_lengths, samples in val_loader:
                scores = model(images.to(device), lengths)
                validation_total += len(samples) * loss_fn(
                    scores.transpose(0, 1), targets.to(device), lengths, target_lengths).item()
                for sequence, length, sample in zip(scores.cpu(), lengths, samples):
                    rows.append(prediction_row(sample, greedy_decode(sequence[:int(length)])))
        validation_loss = validation_total / len(validation)
        exact, neg_cer = validation_score(pd.DataFrame(rows))
        mean_loss = torch.stack(losses).mean().item()
        probe_frame = pd.DataFrame(
            prediction_row(sample, prediction)
            for sample, prediction in line_predictions(model, probe_loader, device))
        train_exact, train_neg_cer = validation_score(probe_frame)
        history.append(dict(epoch=epoch, loss=mean_loss, validation_loss=validation_loss,
                            exact=exact, cer=-neg_cer, train_exact=train_exact, train_cer=-train_neg_cer))
        score = (exact, neg_cer, -validation_loss)
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            if checkpoint is not None:
                torch.save(best_state, checkpoint)
        print(f"CRNN {epoch:2d}/{epochs} | loss {mean_loss:.4f} | exact {exact:.2%} | "
              f"CER {-neg_cer:.2%} | {time.perf_counter() - started:.1f}s", flush=True)
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def compare_decoders(model, samples, batch, device, decoders):
    # Score both decoders on each forward pass.
    model.eval()
    rows = {name: [] for name in decoders}
    with torch.inference_mode():
        for images, lengths, _, _, batch_samples in line_loader(samples, batch):
            scores = model(images.to(device), lengths).cpu()
            for sequence, length, sample in zip(scores, lengths, batch_samples):
                for name, decode in decoders.items():
                    rows[name].append(prediction_row(sample, decode(sequence[:int(length)])))
    return {name: pd.DataFrame(items) for name, items in rows.items()}

