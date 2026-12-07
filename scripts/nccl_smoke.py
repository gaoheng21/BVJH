import torch
import torch.distributed as dist

dist.init_process_group("nccl")
t = torch.ones(4, device="cuda")
dist.broadcast(t, 0)
print("NCCL_OK", t.sum().item(), torch.cuda.get_device_name(0))
dist.destroy_process_group()
