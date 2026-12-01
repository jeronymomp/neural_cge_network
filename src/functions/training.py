# =============================================================================
# Shared training loop for the FNN and Neural IOM wrappers
# =============================================================================
"""
Common training loop used by FlexibleNeuralNetwork and
LogCobbDouglasNeuralNetwork.

Fixes relative to the previous per-wrapper loops:
  * the best model is stored with copy.deepcopy(model.state_dict()).
    `state_dict()` returns references to the live parameter tensors, so the
    old code "restored" the last-epoch weights, not the best ones;
  * optional mini-batches (batch_size=None keeps full-batch training);
  * early stopping uses a minimum improvement (min_delta) on the
    validation loss.
"""
import copy

import torch


def fit(model, criterion, optimizer, X_train, y_train, X_valid, y_valid,
        epochs=1000, early_stopping_patience=50, batch_size=None,
        min_delta=0.0, verbose=False, print_every=100, generator=None):
    """Trains `model` in place and reloads the best (lowest validation loss) state.

    Returns
    -------
    train_losses, val_losses, best_val_loss
    """
    n = X_train.shape[0]
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience_counter = 0
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        if batch_size is None or batch_size >= n:
            optimizer.zero_grad()
            loss = criterion(model(X_train), y_train)
            loss.backward()
            optimizer.step()
            epoch_loss = loss.item()
        else:
            perm = torch.randperm(n, device=X_train.device, generator=generator)
            running = 0.0
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                optimizer.zero_grad()
                loss = criterion(model(X_train[idx]), y_train[idx])
                loss.backward()
                optimizer.step()
                running += loss.item() * len(idx)
            epoch_loss = running / n

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_valid), y_valid).item()

        train_losses.append(epoch_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())   # FIX: real copy
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch + 1}")
                break

        if verbose and (epoch + 1) % print_every == 0:
            print(f"Epoch {epoch + 1}/{epochs}, Train Loss: {epoch_loss:.5f}, "
                  f"Val Loss: {val_loss:.5f}")

    model.load_state_dict(best_state)
    model.eval()
    return train_losses, val_losses, best_val_loss
