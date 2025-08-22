import os
import glob
import torch
import tiktoken
from config import GPT2_774M_Config
from model import GPT


tokenizer = tiktoken.get_encoding("gpt2")
device = 'mps' if torch.mps.is_available() else 'cpu'

print("Initialising model...")
model = GPT(GPT2_774M_Config).to(device)
model.eval()

total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameter count: {total_params - model.tok_embed.weight.numel():,}")

# --- Find latest checkpoint ---
save_dir = "weights/774M"
pattern = os.path.join(save_dir, "gpt2_large_*.pt")
checkpoints = glob.glob(pattern)

if not checkpoints:
    raise FileNotFoundError(f"No checkpoints found in {save_dir}")

# Sort by modification time
latest_checkpoint = max(checkpoints, key=os.path.getmtime)

print(f"Loading fine tuned weights from: {latest_checkpoint}")
model.load_state_dict(torch.load(latest_checkpoint, map_location=device))
model.to(device)
