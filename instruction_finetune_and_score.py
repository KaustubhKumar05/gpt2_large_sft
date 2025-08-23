import torch
import tiktoken
import time
import os
import json

from tqdm import tqdm
from torch.utils.data import DataLoader
from instruction_dataset import data
from utils import custom_collate, InstructionDataset, train_model_simple, format_instructions, get_completion_text, \
    generate_model_scores
from functools import partial
from main import model


device = torch.device('mps' if torch.mps.is_available() else 'cpu')
tokenizer = tiktoken.get_encoding('gpt2')

train_portion = int(0.85 * len(data))
test_portion = int(0.1 * len(data))
validation_portion = len(data) - train_portion - test_portion

train_data = data[:train_portion]
test_data = data[train_portion:train_portion + test_portion]
validation_data = data[train_portion + test_portion:]

num_workers = 0
batch_size = 10

torch.manual_seed(123)

customized_collate_fn = partial(custom_collate, device=device, allowed_max_len=1024)

train_dataset = InstructionDataset(train_data, tokenizer)
train_loader = DataLoader(train_dataset,
                          collate_fn=customized_collate_fn,
                          batch_size=batch_size,
                          shuffle=True,
                          drop_last=True,
                          num_workers=num_workers)

test_dataset = InstructionDataset(test_data, tokenizer)
test_loader = DataLoader(test_dataset,
                         collate_fn=customized_collate_fn,
                         batch_size=batch_size,
                         shuffle=False,
                         drop_last=False,
                         num_workers=num_workers)

validation_dataset = InstructionDataset(validation_data, tokenizer)
validation_loader = DataLoader(validation_dataset,
                               collate_fn=customized_collate_fn,
                               batch_size=batch_size,
                               shuffle=False,
                               drop_last=False,
                               num_workers=num_workers)


torch.manual_seed(123)
model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=0.000005, weight_decay=0.1)
num_epochs = 2

start_time = time.time()

train_losses, validation_losses, tokens_seen = train_model_simple(
    model, train_loader, validation_loader, optimizer, num_epochs = num_epochs, device=device,
    eval_freq = 5, eval_iter = 5, start_context = format_instructions(validation_data[0]), tokenizer=tokenizer)

end_time = time.time()
exec_time_mins = (end_time - start_time)/60
print(f"Training completed in {exec_time_mins:.2f} mins")
print(f"Tokens seen: {tokens_seen}")

save_dir = "weights/774M"
date_str = time.strftime("%Y-%m-%d")
existing = [
    f for f in os.listdir(save_dir)
    if f.startswith(f"gpt2_instruct_{date_str}")
]

index = len(existing) + 1

save_path = os.path.join(
    save_dir,
    f"gpt2_large_{date_str}_{index:03d}_sft_fp16.pt"
)
print("Saving weights at", save_path)
state = {k: v.half() for k, v in model.state_dict().items()}
torch.save(state, save_path)


print("\nGenerating and saving responses to test dataset:\n")
for i, entry in tqdm(enumerate(test_data), total=len(test_data)):
    input = format_instructions(entry)
    test_data[i]['model_response'] = get_completion_text(model, input, device=device, truncate_output_prefix='\n\n### Output:\n')

with open('instruction_data_with_response.json', 'w') as file:
    json.dump(test_data, file, indent=4)

print("Scoring model using qwen3-4b-2507 via LMStudio:\n")
scores = generate_model_scores(test_data)
print("Number of questions scored:", len(scores))
print("Average score:", sum(scores)/len(scores))
