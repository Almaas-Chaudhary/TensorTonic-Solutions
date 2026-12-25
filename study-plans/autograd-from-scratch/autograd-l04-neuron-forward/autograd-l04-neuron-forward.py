import torch

def neuron_forward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor) -> tuple:
    """
    Returns a tuple of scalar tensors: preactivation and tanh output.
    """
    n = inputs.shape[0]
    a = torch.zeros((), dtype = inputs.dtype, device = inputs.device)

    for i in range(n):
        a = a + inputs[i] * weights[i]
    
    a = a + bias

    b = torch.tanh(a)

    return a,b