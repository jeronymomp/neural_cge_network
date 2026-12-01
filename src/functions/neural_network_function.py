# =============================================================================
# Packages
# =============================================================================
import torch
import torch.nn as nn
import torch.optim as optim

from src.functions.training import fit


# =============================================================================
# Fixed affine layers (used to embed standardisation inside the model)
# =============================================================================
class Affine(nn.Module):
    """y = (x - shift) / scale, with shift/scale stored as non-trainable buffers.

    Embedding the standardisation in the model means the trained network maps
    RAW inputs to RAW outputs, so gradients, elasticities and post-hoc
    attributions are all expressed in the original units of the data.
    """
    def __init__(self, shift, scale, inverse=False):
        super().__init__()
        self.register_buffer("shift", torch.as_tensor(shift, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.inverse = inverse

    def forward(self, x):
        if self.inverse:
            return x * self.scale + self.shift
        return (x - self.shift) / self.scale


# =============================================================================
# Flexible Neural Network
# =============================================================================
class FlexibleNeuralNetwork:
    def __init__(self, X_train, X_valid, X_test, y_train, y_valid, y_test, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.X_train_tensor = torch.from_numpy(X_train).float().to(self.device)
        self.y_train_tensor = torch.from_numpy(y_train).float().to(self.device)
        self.X_valid_tensor = torch.from_numpy(X_valid).float().to(self.device)
        self.y_valid_tensor = torch.from_numpy(y_valid).float().to(self.device)
        self.X_test_tensor = torch.from_numpy(X_test).float().to(self.device)
        self.y_test_tensor = torch.from_numpy(y_test).float().to(self.device)

    def train_model(
        self,
        hidden_layers=[64, 32],
        activation_fn=nn.ReLU,
        loss_fn=nn.MSELoss,
        optimizer_class=optim.Adam,
        optimizer_kwargs={"lr": 0.001},
        dropout_rate=0.0,
        use_batchnorm=False,
        early_stopping_patience=20,
        epochs=200,
        print_every=10,
        verbose=False,
        standardize=True,
        batch_size=None,
    ):
        """Trains a feedforward network.

        standardize=True (new default) standardises inputs and target with
        training-sample moments *inside* the model (see Affine), so the
        returned model still maps raw inputs to raw outputs.
        """
        input_size = self.X_train_tensor.shape[1]
        output_size = self.y_train_tensor.shape[1]

        if standardize:
            x_mu = self.X_train_tensor.mean(0)
            x_sd = self.X_train_tensor.std(0).clamp_min(1e-8)
            y_mu = self.y_train_tensor.mean(0)
            y_sd = self.y_train_tensor.std(0).clamp_min(1e-8)

        layers = []
        if standardize:
            layers.append(Affine(x_mu, x_sd))
        sizes = [input_size] + list(hidden_layers)
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(sizes[i + 1]))
            layers.append(activation_fn())
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
        layers.append(nn.Linear(sizes[-1], output_size))
        if standardize:
            layers.append(Affine(y_mu, y_sd, inverse=True))

        model = nn.Sequential(*layers).to(self.device)

        # Loss computed on the standardised scale when standardize=True so
        # that early stopping / lr behave the same for any scale of y.
        base_criterion = loss_fn()
        if standardize:
            def criterion(pred, target):
                return base_criterion(pred / y_sd, target / y_sd)
        else:
            criterion = base_criterion

        optimizer = optimizer_class(model.parameters(), **optimizer_kwargs)
        train_losses, val_losses, best_val_loss = fit(
            model, criterion, optimizer,
            self.X_train_tensor, self.y_train_tensor,
            self.X_valid_tensor, self.y_valid_tensor,
            epochs=epochs, early_stopping_patience=early_stopping_patience,
            batch_size=batch_size, verbose=verbose, print_every=print_every)

        with torch.no_grad():
            test_loss = base_criterion(model(self.X_test_tensor), self.y_test_tensor).item()
        if verbose:
            print(f"Test Loss: {test_loss:.5f}")

        architecture = [str(layer) for layer in model]
        weights = model.state_dict()
        return model, train_losses, val_losses, best_val_loss, test_loss, architecture, weights

# =============================================================================
# =============================================================================
