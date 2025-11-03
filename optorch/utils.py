def get_params_grad(model):
    params = []
    grads = []
    for param in model.parameters():
        if not param.requires_grad: continue
        params.append(param)
        grads.append(0. if param.grad is None else param.grad + 0.)
    return params, grads