import torch
import torch.optim as optim


class ISGD(optim.Optimizer):
    """Implicit Gradient Descent

    Examples:
    ```
    opt = fais.ISGD(net.parameters(), optim.SGD, 10, 0.1, lr = 1e-2)
    for _ in range(10000):
        x, y = data
        def closure():
            loss = criterion(net(x), y)
            return loss
        loss = opt.step(closure)
    ```
    """
    def __init__(self, params, base_optim:any, internal_itr:int, alpha:float, **kwargs)->None:
        super().__init__(params, dict(**kwargs))
        self.base_optim = base_optim(self.param_groups, **kwargs)
        self.param_groups = self.base_optim.param_groups
        self.defaults.update(self.base_optim.defaults)
        self.internal_itr = internal_itr
        self.alpha = alpha
    
    def step(self, closure)->None:
        for group in self.param_groups:
            for p in group["params"]:
                if not p.requires_grad: continue
                self.state[p]["old_p"] = p.data.clone()
        
        for itr in range(self.internal_itr):
            self.zero_grad()
            loss = self.alpha*closure()
            norm2 = torch.norm(torch.stack([torch.norm(p - self.state[p]["old_p"], p = 2)**2 for group in self.param_groups for p in group["params"] if p.requires_grad]), p = 2)

            loss = self.alpha*closure() + 0.5*norm2
            loss.backward()
            self.base_optim.step()
        
        return loss.item()
    
    def load_state_dict(self, state_dict)->None:
        super().load_state_dict(state_dict)
        self.base_optim.param_groups = self.param_groups