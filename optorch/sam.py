import torch
import torch.optim as optim

class SAM(optim.Optimizer):
    """Sharpness Aware Minimization

    Examples:
    ```
    opt = fais.SAM(net.parameters(), optim.SGD, lr = 1e-2)

    for _ in range(10000):
        x, y = data
        def closure():
            loss = criterion(net(x), y)
            loss.backward()
            return loss
            
        loss = criterion(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step(closure)
    ```
    """
    def __init__(self, params, base_optim:any, rho:float = 0.05, adaptive:bool = False, **kwargs)->None:
        assert rho > 0.
        super().__init__(params, dict(rho = rho, adaptive = adaptive, **kwargs))

        self.base_optim = base_optim(self.param_groups, **kwargs)
        self.param_groups = self.base_optim.param_groups
        self.defaults.update(self.base_optim.defaults)
    
    @torch.no_grad()
    def first_step(self)->None:
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"]/(grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None: continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0)*p.grad*scale.to(p)
                p.add_(e_w)
        
        self.zero_grad()
    
    def _grad_norm(self)->torch.Tensor:
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
            torch.stack([((torch.abs(p) if group["adaptive"] else 1.0)*p.grad).norm(p = 2).to(shared_device)
                for group in self.param_groups for p in group["params"] if p.grad is not None]),
            p = 2)
        
        return norm
    
    @torch.no_grad()
    def second_step(self)->None:
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                p.data = self.state[p]["old_p"]
        self.base_optim.step()
    
    @torch.no_grad()
    def step(self, closure)->None:
        closure = torch.enable_grad()(closure)

        self.first_step()
        closure()
        self.second_step()
    
    def load_state_dict(self, state_dict)->None:
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups