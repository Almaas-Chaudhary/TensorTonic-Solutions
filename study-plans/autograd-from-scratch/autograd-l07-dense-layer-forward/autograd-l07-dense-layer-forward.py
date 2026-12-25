import torch

def dense_layer_forward(inputs: torch.Tensor, weight_matrix: torch.Tensor, biases: torch.Tensor, nonlinear: bool) -> torch.Tensor:
    """
    Returns an output vector in neuron order, preserving input dtype and device.
    """
    m, n = weight_matrix.shape

    output = torch.zeros(m, dtype=inputs.dtype, device=inputs.device)

    for hid in range(m):
        weighted_sum = 0

        for inp in range(n):
            weighted_sum += weight_matrix[hid][inp] * inputs[inp]

        output[hid] = biases[hid] + weighted_sum

    if nonlinear:
        return torch.tanh(output)
    else:
        return output