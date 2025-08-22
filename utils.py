import requests
from tqdm import tqdm
import re

import tiktoken
import torch
from torch.utils.data import Dataset
import numpy as np
from config import GPT2_774M_Config


def tokenize(text, tokenizer):
    encoded_text = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    # x -> [1, x]
    tokens = torch.tensor(encoded_text).unsqueeze(0)
    return tokens

def tokens_to_text(tokens, tokenizer):
    flat_list = tokens.squeeze(0)
    text = tokenizer.decode(flat_list.tolist())
    return text

def get_completion_stream(
    model,
    text,
    device,
    max_new_tokens=25,
    ctx_size=GPT2_774M_Config["ctx_length"],
    tokenizer=tiktoken.get_encoding("gpt2"),
    temperature=1,
):
    tokens = tokenize(text, tokenizer).to(device)

    for _ in range(max_new_tokens):
        truncated_tokens = tokens[:, -ctx_size:]

        with torch.no_grad():
            logits = model(truncated_tokens)

        logits = logits[:, -1, :]
        probas = torch.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probas, num_samples=1)

        if next_token.item() == tokenizer.eot_token:
            break

        yield tokens_to_text(next_token, tokenizer)
        tokens = torch.cat((tokens, next_token), dim=1)


def get_completion_text(
    model,
    text,
    device,
    max_new_tokens=50,
    ctx_size=GPT2_774M_Config["ctx_length"],
    tokenizer=tiktoken.get_encoding("gpt2"),
    temperature=1,
    truncate_output_prefix=None,
):
    tokens = tokenize(text, tokenizer).to(device)
    output = ''

    for _ in range(max_new_tokens):
        truncated_tokens = tokens[:, -ctx_size:]

        with torch.no_grad():
            logits = model(truncated_tokens)

        logits = logits[:, -1, :]
        probas = torch.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probas, num_samples=1)

        if next_token.item() == tokenizer.eot_token:
            break

        output += tokens_to_text(next_token, tokenizer)
        tokens = torch.cat((tokens, next_token), dim=1)

    if truncate_output_prefix and output.startswith(truncate_output_prefix):
        output = output[len(truncate_output_prefix):]

    return output



def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch!\nLeft: {left.shape}\nRight: {right.shape}")
    return torch.nn.Parameter(torch.tensor(right, device=left.device))


def load_weights_into_gpt(gpt, params):
    gpt.pos_embed.weight = assign(gpt.pos_embed.weight, params["wpe"])
    gpt.tok_embed.weight = assign(gpt.tok_embed.weight, params["wte"])

    for b in range(len(params["blocks"])):
        q_w, k_w, v_w = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["w"], 3, axis=-1)
        gpt.trf_blocks[b].attn.Wq.weight = assign(
            gpt.trf_blocks[b].attn.Wq.weight, q_w.T)
        gpt.trf_blocks[b].attn.Wk.weight = assign(
            gpt.trf_blocks[b].attn.Wk.weight, k_w.T)
        gpt.trf_blocks[b].attn.Wv.weight = assign(
            gpt.trf_blocks[b].attn.Wv.weight, v_w.T)

        q_b, k_b, v_b = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["b"], 3, axis=-1)
        gpt.trf_blocks[b].attn.Wq.bias = assign(
            gpt.trf_blocks[b].attn.Wq.bias, q_b)
        gpt.trf_blocks[b].attn.Wk.bias = assign(
            gpt.trf_blocks[b].attn.Wk.bias, k_b)
        gpt.trf_blocks[b].attn.Wv.bias = assign(
            gpt.trf_blocks[b].attn.Wv.bias, v_b)

        gpt.trf_blocks[b].attn.out_proj.weight = assign(
            gpt.trf_blocks[b].attn.out_proj.weight,
            params["blocks"][b]["attn"]["c_proj"]["w"].T)
        gpt.trf_blocks[b].attn.out_proj.bias = assign(
            gpt.trf_blocks[b].attn.out_proj.bias,
            params["blocks"][b]["attn"]["c_proj"]["b"])

        gpt.trf_blocks[b].ff.layers[0].weight = assign(
            gpt.trf_blocks[b].ff.layers[0].weight,
            params["blocks"][b]["mlp"]["c_fc"]["w"].T)
        gpt.trf_blocks[b].ff.layers[0].bias = assign(
            gpt.trf_blocks[b].ff.layers[0].bias,
            params["blocks"][b]["mlp"]["c_fc"]["b"])
        gpt.trf_blocks[b].ff.layers[2].weight = assign(
            gpt.trf_blocks[b].ff.layers[2].weight,
            params["blocks"][b]["mlp"]["c_proj"]["w"].T)
        gpt.trf_blocks[b].ff.layers[2].bias = assign(
            gpt.trf_blocks[b].ff.layers[2].bias,
            params["blocks"][b]["mlp"]["c_proj"]["b"])

        gpt.trf_blocks[b].ln1.scale = assign(
            gpt.trf_blocks[b].ln1.scale,
            params["blocks"][b]["ln_1"]["g"])
        gpt.trf_blocks[b].ln1.shift = assign(
            gpt.trf_blocks[b].ln1.shift,
            params["blocks"][b]["ln_1"]["b"])
        gpt.trf_blocks[b].ln2.scale = assign(
            gpt.trf_blocks[b].ln2.scale,
            params["blocks"][b]["ln_2"]["g"])
        gpt.trf_blocks[b].ln2.shift = assign(
            gpt.trf_blocks[b].ln2.shift,
            params["blocks"][b]["ln_2"]["b"])

    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"])

def format_instructions(entry):
    instruction_text = (
        "Below is an instruction that describes a task" 
        "\nWrite a response that appropriately satisfies the request."
        f"\n\n### Instruction:\n {entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry['input'] else ''

    return instruction_text + input_text

class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        super().__init__()
        self.data = data
        self.encoded_data = []

        for entry in data:
            instruct_input = format_instructions(entry)
            output_text = f"\n\n### Output:\n{entry['output']}"
            complete_instruct_input = instruct_input + output_text
            self.encoded_data.append(tokenizer.encode(complete_instruct_input))

    def __getitem__(self, item):
        return self.encoded_data[item]

    def __len__(self):
        return len(self.data)


def custom_collate(batch, pad_token_id = 50256, ignore_index = -100, allowed_max_len = None, device = 'cpu'):
    batch_max_len = max(len(item) + 1 for item in batch)
    inputs_list, targets_list = [], []

    for item in batch:
        new_item = item.copy() + [pad_token_id]
        padded_seq = new_item + [pad_token_id] * (batch_max_len - len(new_item))
        targets = torch.tensor(padded_seq[1:])
        inputs = torch.tensor(padded_seq[:-1])

        # does element wise comparison and returns [True, False, ...]
        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            # also element wise
            targets[indices[1:]] = ignore_index

        if allowed_max_len is not None:
            inputs = inputs[:allowed_max_len]
            targets = targets[:allowed_max_len]

        inputs_list.append(inputs)
        targets_list.append(targets)

    inputs_tensor = torch.stack(inputs_list).to(device)
    targets_tensor = torch.stack(targets_list).to(device)
    return inputs_tensor, targets_tensor

def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    with torch.no_grad():
        output = get_completion_text(model, start_context, device, tokenizer=tokenizer)
        print(output.replace("\n", " "))
    model.train()

def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
    return loss

def calc_loss_loader(data_loader, model, device, num_batches):
    total_loss = 0.0
    if len(data_loader) == 0:
        return float("nan")
    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss/num_batches

def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss

def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                       eval_freq, eval_iter, start_context, tokenizer):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        generate_and_print_sample(
            model, tokenizer, device, start_context
        )

    return train_losses, val_losses, track_tokens_seen

def query_lm_studio(prompt):
    url = "http://localhost:1234/v1/completions"
    headers = {"Content-Type": "application/json"}
    payload = {
        "prompt": prompt,
        "max_tokens": 10,
        "temperature": 0.0,
    }

    response = requests.post(url, headers=headers, json=payload)
    response.raise_for_status()

    data = response.json()
    raw_text = data["choices"][0]["text"].strip()

    match = re.search(r"\b([0-9]{1,2}|100)\b", raw_text)
    if match:
        return int(match.group(0))
    else:
        raise ValueError(f"No integer found in model response: {raw_text}")


def generate_model_scores(json_data, json_key="model_response"):
    scores = []

    for entry in tqdm(json_data, desc="Scoring entries"):
        prompt = (
            f"Given the instruction `{entry['instruction']}` "
            f"and correct output `{entry['output']}`, "
            f"score the model response `{entry[json_key]}` "
            f"on a scale from 0 to 100, where 100 is the best score. "
            f"Respond with the integer number only and nothing else."
        )

        score_text = query_lm_studio(prompt)
        try:
            scores.append(int(score_text))
            print("\nAppending", score_text)
        except ValueError:
            print(f"\nCould not convert score: {score_text}")
            continue

    return scores