def neuron_backward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, upstream_gradient: torch.Tensor) -> tuple:

    n = weights.shape[0]

    scalar_output = torch.zeros((), dtype=inputs.dtype, device=inputs.device)

    for i in range(n):
        scalar_output = scalar_output + weights[i] * inputs[i]

    scalar_output = scalar_output + bias

    y = torch.tanh(scalar_output)

    # Backward pass
    delta = upstream_gradient * (1 - y**2)

    input_grad = torch.zeros_like(inputs)
    weight_grad = torch.zeros_like(weights)

    for i in range(n):
        input_grad[i] = delta * weights[i]
        weight_grad[i] = delta * inputs[i]

    bias_grad = delta

    return y, input_grad, weight_grad, bias_grad
    