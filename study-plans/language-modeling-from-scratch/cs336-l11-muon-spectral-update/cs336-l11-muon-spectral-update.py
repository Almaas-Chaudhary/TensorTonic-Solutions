import torch

def muon_spectral_update(parameter: torch.Tensor, gradient: torch.Tensor, previous_momentum: torch.Tensor, momentum_coefficient: int | float, learning_rate: int | float) -> dict:

    new_mom = momentum_coefficient * previous_momentum + gradient
    svd_input = new_mom

    if svd_input.dtype in (torch.float16, torch.bfloat16):
        svd_input = svd_input.float()

    u, s, vh = torch.linalg.svd(svd_input, full_matrices=False)

    ot = u @ vh

    ot = ot.to(parameter)

    new_para = parameter - learning_rate * ot

    return {
        "new_parameter": new_para.to(parameter),
        "new_momentum": new_mom.to(parameter),
        "orthogonalized_update": ot
    }