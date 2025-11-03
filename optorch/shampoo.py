import torch
import torch.optim as optim

class Shampoo(optim.Optimizer):
    """Shampoo

    Examples:
    ```
    for _ in range(10000):
        x, y = data
        loss = criterion(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    ```
    """
    def __init__(self, params, lr:float, momentum:float = 0., weight_decay:float = 0., epsilon:float = 1e-4, update_freq:int = 1)->None:
        super().__init__(params, dict(lr = lr, momentum = momentum, weight_decay = weight_decay, epsilon = epsilon, update_freq = update_freq))
    
    def _matrix_power(self, matrix:torch.Tensor, p:float)->torch.Tensor:
        u, s, v = torch.svd(matrix)
        return (u@(s**p).diag()@v.T)
    
    def step(self)->None:
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                grad = p.grad.data
                order = grad.ndimension()
                original_size = grad.size()
                state = self.state[p]
                momentum = group["momentum"]
                weight_decay = group["weight_decay"]

                if len(state) == 0:
                    state["step"] = 0
                    if momentum > 0:
                        state["momentum_buffer"] = grad.clone()
                    for dim_id, dim in enumerate(grad.size()):
                        state[f"precond_{dim_id}"] = group["epsilon"] * torch.eye(dim, out=grad.new(dim, dim))
                        state[f"inv_precond_{dim_id}"] = torch.zeros((dim, dim), dtype = grad.dtype, device = grad.device)

                if momentum > 0:
                    grad.mul_(1 - momentum).add_(state["momentum_buffer"], alpha = momentum)
                if weight_decay > 0:
                    grad.add_(p.data, alpha = group["weight_decay"])

                for dim_id, dim in enumerate(grad.size()):
                    precond = state[f"precond_{dim_id}"]
                    inv_precond = state[f"inv_precond_{dim_id}"]

                    grad = grad.transpose_(0, dim_id).contiguous()
                    transposed_size = grad.size()
                    grad = grad.view(dim, -1)

                    grad_t = grad.t()
                    precond.add_(grad @ grad_t)
                    if state["step"] % group["update_freq"] == 0:
                        inv_precond.copy_(self._matrix_power(precond, -1 / order))

                    if dim_id == order - 1:
                        grad = grad_t @ inv_precond
                        grad = grad.view(original_size)
                    else:
                        grad = inv_precond @ grad
                        grad = grad.view(transposed_size)

                state["step"] += 1
                state["momentum_buffer"] = grad
                p.data.add_(grad, alpha = -group["lr"])