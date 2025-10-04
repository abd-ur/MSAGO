import torch
#func for block_size
def find_optimal_block_size(tensor, error_threshold=0.01):
    max_block_size = tensor.numel()
    candidate_sizes = [64, 128, 256, 512, 1024, max_block_size]

    for block_size in reversed(candidate_sizes):  # Try largest first
        passed = True
        for i in range(0, tensor.numel(), block_size):
            end = min(i + block_size, tensor.numel())
            block = tensor[i:end]

            max_abs = block.abs().max()
            if max_abs == 0:
                continue

            scale = max_abs / 127
            q = torch.clamp((block / scale).round(), -128, 127).to(torch.int8)
            deq = q.float() * scale

            error = torch.norm(block - deq) / (torch.norm(block) + 1e-8)
            if error > error_threshold:
                passed = False
                break

        if passed:
            return block_size

    return 64  # Fall back to smallest block

#func for memory check
def optimizer_memory(optimizer):
    opt_state_size = 0
    for group in optimizer.state_dict()['state'].values():
        for v in group.values():
            if isinstance(v, torch.Tensor):
                opt_state_size += v.numel() * v.element_size()
    return opt_state_size / 1024**2  # MB

'''
usage
block_size = find_optimal_block_size(tensor, error_threshold=0.01)
mem = optimizer_memory(optimizer) |for both pre and post training|
'''