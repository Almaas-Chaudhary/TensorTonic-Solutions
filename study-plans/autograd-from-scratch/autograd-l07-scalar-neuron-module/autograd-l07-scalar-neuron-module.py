import torch

def scalar_neuron_module(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, nonlinear: bool) -> torch.Tensor:
    """
    Returns a scalar tensor preserving the input dtype and device.
    """
    n = inputs.shape[0]
    output = torch.zeros((), dtype = inputs.dtype, device = inputs.device)

    for i in range(n):
        output = output + inputs[i]*weights[i]

    output = output + bias

    if nonlinear:
        return torch.tanh(output)
    else:
        return output