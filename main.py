import tiktoken
import torch
from config import GPT2_774M_Config
from model import GPT

tokenizer = tiktoken.get_encoding("gpt2")
device = 'mps' if torch.mps.is_available() else 'cpu'
print("Initialising model...")
model = GPT(GPT2_774M_Config).to(device)
model.eval()

total_params = sum(p.numel() for p in model.parameters())
# accounting for weight tying
print(f"Total parameter count: {total_params - model.tok_embed.weight.numel():,}",)
print("Loading weights...")
model.load_state_dict(torch.load("weights/774M/base_gpt2_large_base_fp16.pt"))

model.to(device)


