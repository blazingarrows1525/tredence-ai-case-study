import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PrunableLinear(nn.Module):
    """A fully differentiable, self-pruning linear transformation layer."""
    def __init__(self, in_features: int, out_features: int):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        self.weight = nn.Parameter(torch.empty((out_features, in_features)))
        self.bias = nn.Parameter(torch.empty(out_features))
        self.gate_scores = nn.Parameter(torch.empty((out_features, in_features)))
        
        self._initialize_parameters()

    def _initialize_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
        # Initialize gate scores to 3.0 to prevent early signal collapse
        nn.init.constant_(self.gate_scores, 3.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = torch.sigmoid(self.gate_scores)
        if not self.training:
            gates = (gates >= 1e-2).float() * gates
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)

class PrunableCIFAR10MLP(nn.Module):
    """Feed-Forward Network designed for CIFAR-10 image classification."""
    def __init__(self, hidden_dim: int = 1024, num_classes: int = 10):
        super(PrunableCIFAR10MLP, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = PrunableLinear(3072, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = PrunableLinear(hidden_dim, hidden_dim // 2)
        self.bn2 = nn.BatchNorm1d(hidden_dim // 2)
        self.fc3 = PrunableLinear(hidden_dim // 2, hidden_dim // 4)
        self.bn3 = nn.BatchNorm1d(hidden_dim // 4)
        self.classifier = PrunableLinear(hidden_dim // 4, num_classes)
        self.activation = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.dropout(self.activation(self.bn1(self.fc1(x))))
        x = self.dropout(self.activation(self.bn2(self.fc2(x))))
        x = self.activation(self.bn3(self.fc3(x)))
        return self.classifier(x)
        
    def compute_global_sparsity(self, threshold: float = 1e-2) -> float:
        total_pruned, total_parameters = 0, 0
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                with torch.no_grad():
                    gates = torch.sigmoid(module.gate_scores)
                    total_pruned += (gates < threshold).sum().item()
                    total_parameters += gates.numel()
        return (total_pruned / total_parameters) * 100.0 if total_parameters > 0 else 0.0

def compute_adaptive_sparsity_loss(model: nn.Module, lambda_reg: float, collapse_threshold: float = 0.02) -> torch.Tensor:
    device = next(model.parameters()).device
    total_sparsity_loss = torch.tensor(0.0, device=device)
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            with torch.no_grad():
                layer_density = (gates >= 1e-2).float().mean().item()
            if layer_density <= collapse_threshold:
                continue
            total_sparsity_loss += torch.sum(gates)
    return lambda_reg * total_sparsity_loss

def configure_decoupled_optimizer(model: nn.Module, learning_rate: float, weight_decay: float):
    structural_weights = list()
    metadata_parameters = list()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'gate_scores' in name or 'bias' in name or 'bn' in name:
            metadata_parameters.append(param)
        else:
            structural_weights.append(param)
    return torch.optim.AdamW([
        {'params': structural_weights, 'weight_decay': weight_decay},
        {'params': metadata_parameters, 'weight_decay': 0.0}
    ], lr=learning_rate)

def execute_training_epoch(model, dataloader, optimizer, criterion, lambda_reg, device):
    model.train()
    total_loss, correct, samples = 0.0, 0, 0
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, labels) + compute_adaptive_sparsity_loss(model, lambda_reg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += loss.item()
        _, preds = logits.max(dim=1)
        correct += preds.eq(labels).sum().item()
        samples += labels.size(0)
    return total_loss / len(dataloader), (correct / samples) * 100.0