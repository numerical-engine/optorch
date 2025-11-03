import math
import torch
from torch.optim import Optimizer


class DeepMemory(Optimizer):
    def __init__(self, params, lr=4e-3, betas=(0.9, 0.999), len_memory=200, version=1, eps=1e-6, weight_decay=0, debug_print=False):
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError("Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameter at index 1: {}".format(betas[1]))

        base = 1/len_memory
        beta3 = 1-(base)
        self.debug_print=debug_print
        if not 0.0 <= beta3 < 1.0:
            raise ValueError("Invalid len_memory parameter: {}".format(beta3))
        
        defaults = dict(lr=lr, betas=betas, beta3=beta3, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.version = version

    def __setstate__(self, state):
        super().__setstate__(state)

    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None: continue
                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError('DiffMod does not support sparse gradients')
                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p.data)
                    state['exp_avg_sq'] = torch.zeros_like(p.data)
                    state['exp_avg_lr'] = torch.zeros_like(p.data)
                    state['previous_grad'] = torch.zeros_like(p.data)
                exp_avg, exp_avg_sq, exp_avg_lr = state['exp_avg'], state['exp_avg_sq'], state['exp_avg_lr']
                previous_grad = state['previous_grad']
                beta1, beta2 = group['betas']
                state['step'] += 1
                exp_avg.mul_(beta1).add_(grad, alpha = 1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value = 1 - beta2)
                denom = exp_avg_sq.sqrt().add_(group['eps'])
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                step_size = group['lr'] * math.sqrt(bias_correction2) / bias_correction1
                if self.version==0:
                    diff = abs(previous_grad - grad)
                elif self.version ==1:
                    diff = previous_grad-grad
                if self.version==0 or self.version==1:    
                    dfc = 1. / (1. + torch.exp(-diff))
                state['previous_grad'] = grad                
                if group['weight_decay'] != 0:
                    p.data.add_(p.data, alpha = -group['weight_decay'] * group['lr'])
                step_size = torch.full_like(denom, step_size)
                step_size.div_(denom)
                exp_avg_lr.mul_(group['beta3']).add_(step_size, alpha = 1 - group['beta3'])
                step_size = step_size.add(exp_avg_lr)
                step_size = step_size.div(2.)
                exp_avg1 = exp_avg * dfc
                step_size.mul_(exp_avg1)
                p.data.add_(-step_size)