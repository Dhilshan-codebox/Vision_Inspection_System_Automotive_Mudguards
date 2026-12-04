"""Post-hoc temperature scaling utilities for multiclass confidence calibration."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TemperatureScaler:
    """Fit a positive scalar temperature on held-out validation logits."""

    temperature: float = 1.0
    num_bins: int = 15

    def fit(self, logits, labels) -> "TemperatureScaler":
        import torch
        import torch.nn.functional as F

        logits = logits.detach().float()
        labels = labels.detach().long()
        log_temperature = torch.zeros((), requires_grad=True)
        optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=100)

        def closure():
            optimizer.zero_grad()
            temperature = log_temperature.exp().clamp(0.05, 20.0)
            loss = F.cross_entropy(logits / temperature, labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        self.temperature = float(log_temperature.detach().exp().clamp(0.05, 20.0).item())
        return self

    def expected_calibration_error(self, logits, labels) -> float:
        import torch
        import torch.nn.functional as F

        probabilities = F.softmax(logits.detach().float() / max(self.temperature, 0.05), dim=1)
        confidence, prediction = probabilities.max(dim=1)
        correct = prediction.eq(labels.detach().long()).float()
        ece = torch.zeros((), dtype=torch.float32)
        boundaries = torch.linspace(0.0, 1.0, self.num_bins + 1)
        for index in range(self.num_bins):
            lower, upper = boundaries[index], boundaries[index + 1]
            mask = (confidence > lower if index else confidence >= lower) & (confidence <= upper if index == self.num_bins - 1 else confidence < upper)
            if mask.any():
                ece += mask.float().mean() * torch.abs(correct[mask].mean() - confidence[mask].mean())
        return float(ece.item())
