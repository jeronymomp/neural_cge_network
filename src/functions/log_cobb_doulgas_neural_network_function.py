# =============================================================================
# Packages
# =============================================================================
import torch
import torch.nn as nn
import torch.optim as optim

from src.functions.log_cobb_douglas_act_function import CobbDouglasLogActivationFunction
from src.functions.neural_network_function import Affine
from src.functions.training import fit


class LogSpaceMSELoss(nn.Module):
    """MSE between ln(prediction) and a target that is ALREADY in logs."""
    def forward(self, pred, target_log):
        return nn.functional.mse_loss(torch.log(torch.clamp(pred, min=1e-6)), target_log)


# =============================================================================
# Log Cobb-Douglas Neural Network (Neural IOM) Wrapper
# =============================================================================
class LogCobbDouglasNeuralNetwork:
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
        loss_fn=nn.MSELoss,
        optimizer_class=optim.Adam,
        optimizer_kwargs={"lr": 0.001},
        dropout_rate=0.0,
        use_batchnorm=False,
        early_stopping_patience=20,
        epochs=200,
        print_every=10,
        verbose=False,
        normalized=1,
        scale_inputs=True,
        batch_size=None,
    ):
        """Trains a Neural IOM.

        scale_inputs=True (new default) divides each input by its training
        maximum inside the model, so the layers operate on (0, 1] as assumed
        by Theorem 2.  Pure rescaling x -> x / c only shifts ln x by a
        constant that is absorbed by the bias, so the extracted elasticities
        are unchanged and still refer to the raw inputs.

        Dropout / batch-norm between Cobb-Douglas layers are still accepted for
        backward compatibility but are NOT recommended: a dropped unit enters
        the next layer as ln(1e-6) = -13.8, and batch-norm can produce
        non-positive inputs; both break the elasticity interpretation.
        """
        input_size = self.X_train_tensor.shape[1]
        output_size = self.y_train_tensor.shape[1]

        layers = []
        if scale_inputs:
            x_max = self.X_train_tensor.abs().max(0).values.clamp_min(1e-8)
            layers.append(Affine(torch.zeros_like(x_max), x_max))
        sizes = [input_size] + list(hidden_layers)
        for i in range(len(hidden_layers)):
            layers.append(CobbDouglasLogActivationFunction(sizes[i], sizes[i + 1], normalized))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(sizes[i + 1]))
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
        layers.append(CobbDouglasLogActivationFunction(sizes[-1], output_size, normalized))

        model = nn.Sequential(*layers).to(self.device)

        criterion = loss_fn()
        optimizer = optimizer_class(model.parameters(), **optimizer_kwargs)
        train_losses, val_losses, best_val_loss = fit(
            model, criterion, optimizer,
            self.X_train_tensor, self.y_train_tensor,
            self.X_valid_tensor, self.y_valid_tensor,
            epochs=epochs, early_stopping_patience=early_stopping_patience,
            batch_size=batch_size, verbose=verbose, print_every=print_every)

        with torch.no_grad():
            test_loss = criterion(model(self.X_test_tensor), self.y_test_tensor).item()
        if verbose:
            print(f"Test Loss: {test_loss:.5f}")

        architecture = [str(layer) for layer in model]
        weights = model.state_dict()
        return model, train_losses, val_losses, best_val_loss, test_loss, architecture, weights

# =============================================================================
# =============================================================================
