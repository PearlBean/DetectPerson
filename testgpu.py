import torch
import time

print("Bắt đầu stress test GPU...")
device = torch.device("cuda")

# Tạo tensor lớn và tính toán liên tục
a = torch.randn(4096, 4096, device=device)
b = torch.randn(4096, 4096, device=device)

for i in range(1000):
    c = torch.matmul(a, b)
    torch.cuda.synchronize()
    if i % 50 == 0:
        mem = torch.cuda.memory_allocated() / 1024**2
        print(f"Step {i} - VRAM: {mem:.0f} MB")
    time.sleep(0.01)

print("Done - GPU ổn định!")