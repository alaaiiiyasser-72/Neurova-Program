import torch

from src.config import DEVICE


def train_one_epoch(model, loader, criterion, optimizer):

    model.to(DEVICE)
    model.train()

    total_loss = 0

    for X_batch, y_batch in loader:

        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(X_batch)

        loss = criterion(outputs, y_batch)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate_loss(model, loader, criterion):

    model.to(DEVICE)
    model.eval()

    total_loss = 0

    with torch.no_grad():

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            outputs = model(X_batch)

            loss = criterion(outputs, y_batch)

            total_loss += loss.item()

    return total_loss / len(loader)
