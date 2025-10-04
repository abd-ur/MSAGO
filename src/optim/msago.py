import torch
from torch.optim import Optimizer
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.helpers import find_optimal_block_size

#MSAGO structure
class MSAGO(Optimizer):
    def __init__(self, params, lr=1e-3, beta=0.9, eps=1e-8,
                 block_size=None, lazy_scale_threshold=1.05):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"Invalid beta parameter: {beta}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")

        defaults = dict(lr=lr, beta=beta, eps=eps,
                        block_size=block_size, lazy_scale_threshold=lazy_scale_threshold)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None

        for group in self.param_groups:
            lr = group['lr']

            beta = group['beta']
            eps = group['eps']
            lazy_scale_threshold = group['lazy_scale_threshold']

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad.detach()
                param_data = p.data
                grad_flat = grad.view(-1).to(param_data.device, dtype=torch.float32)
                param_flat = param_data.view(-1)
                numel = param_data.numel()

                state = self.state[p]

                if len(state) == 0:
                    if group['block_size'] is None:
                        chosen_block_size = find_optimal_block_size(grad_flat)
                        group['block_size'] = chosen_block_size
                    else:
                        chosen_block_size = group['block_size']

                    num_blocks = (numel + chosen_block_size - 1) // chosen_block_size
                    state['block_size'] = chosen_block_size
                    state['m_int8'] = torch.zeros(numel, dtype=torch.int8, device='cpu')
                    state['scale'] = torch.ones(num_blocks, dtype=torch.float32, device='cpu')

                block_size = state['block_size']
                m_int8 = state['m_int8']
                scale = state['scale']

                m_int8_device = m_int8.to(param_data.device)
                scale_device = scale.to(param_data.device)

                # Dequantization
                block_indices = torch.arange(numel, device=param_data.device) // block_size
                s = scale_device[block_indices]
                m = m_int8_device.to(torch.float32) * s

                # Momentum update
                m = beta * m + (1 - beta) * grad_flat

                # Lazy scaling decision
                old_max = torch.abs(m_int8_device.to(torch.float32) * s).max()
                new_max = torch.abs(m).max()
                if new_max > lazy_scale_threshold * old_max:
                    s_new_val = (new_max / 127).clamp_min(1e-8)
                    s_new = s_new_val.expand_as(s)
                else:
                    s_new = s

                # Quantization
                m_q_new = torch.clamp((m / s_new).round(), -128, 127).to(torch.int8)

                # Save updated states back to CPU
                m_int8.copy_(m_q_new.to('cpu'))
                scale.copy_(s_new[::block_size].to('cpu'))

                # Dequantized momentum for update
                m_deq = m_q_new.to(torch.float32) * s_new

                # Parameter update
                update = lr * (m_deq / (m_deq.abs() + eps))
                param_flat -= update.view_as(param_flat)

        return loss
