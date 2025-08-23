# GPT-2 Small Instruct

Replication of [Sebastian Raschka's implementation](https://github.com/rasbt/LLMs-from-scratch) with a cli chat that streams responses 

Instruction finetuned gpt2-large (774M) scored using Qwen3-4b-2507. Repo contains the original base weights which are picked by the training runs as well as the finetuned weights, hand to convert to fp16 to reduce the file size from 3.5GB to 1.76GB

## Running on local

Create and activate the venv:

```commandline
uv venv .venv
source .venv/bin/activate
```

Run `uv sync` to install the packages from `pyproject.toml`.

To start a chat session, execute the `chat.py` file. Selects the latest finetuned weights by default. Commands supported:
- `:q` to quit the session
- `:h` to view the available commands
- `:t <float>` to set the temperature. Range: (0, 5]. Default value: 1.0
- `:c` clears the screen

Start a finetuning run:
```commandline
python instruction_finetune_and_score.py
```

Logs from a finetuning run:

```commandline
(gpt2-base) koz@Kaustubhs-MacBook-Pro gpt2_instruct % python instruction_finetune_and_score.py
Initialising model...
Total parameter count: 774,080,337
Loading weights...
Ep 1 (Step 000000): Train loss 3.717, Val loss 3.641
Ep 1 (Step 000005): Train loss 2.446, Val loss 2.410
Ep 1 (Step 000010): Train loss 1.707, Val loss 1.785
...
Ep 1 (Step 000080): Train loss 0.741, Val loss 0.752
Ep 1 (Step 000085): Train loss 0.715, Val loss 0.744
Ep 1 (Step 000090): Train loss 0.721, Val loss 0.734
  ### Output: The chef cooks the meal every day.
Ep 2 (Step 000095): Train loss 0.679, Val loss 0.726
Ep 2 (Step 000100): Train loss 0.736, Val loss 0.726
Ep 2 (Step 000105): Train loss 0.641, Val loss 0.718
...
Ep 2 (Step 000175): Train loss 0.557, Val loss 0.668
Ep 2 (Step 000180): Train loss 0.580, Val loss 0.666
Ep 2 (Step 000185): Train loss 0.617, Val loss 0.663
  ### Output: The chef cooks the meals every day.
Training completed in 6.08 mins
Tokens seen: [620, 4240, 7670, 11440, 14900, 18340, 21850, 25600, 29210, 32670, 36160, 39770, 43110, 46420, 49990, 53670, 57540, 61090, 64660, 68040, 71190, 74780, 78190, 81740, 85330, 89420, 92770, 96340, 100010, 103820, 107160, 110580, 114080, 117270, 121070, 124640, 128300, 131830]
Saving weights at weights/774M/gpt2_large_2025-08-23_001_sft.pt

Generating and saving responses to test dataset:

100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 110/110 [02:13<00:00,  1.21s/it]
Scoring model using qwen3-4b-2507 via LMStudio:

Scoring entries:   0%|                                                                                                                                       | 0/110 [00:00<?, ?it/s]
Appending 30      
...
Scoring entries:  40%|███████████████████████████████████████████████████████████████████████████████████████████████▍    | 106/110 [00:25<00:00,  4.00it/s]
Appending 100
Scoring entries:  97%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████▌   | 107/110 [00:26<00:00,  3.89it/s]
Appending 30
Scoring entries:  98%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████▋  | 108/110 [00:26<00:00,  4.12it/s]
Appending 30
Scoring entries:  99%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████▊ | 109/110 [00:26<00:00,  4.29it/s]
Appending 60
Scoring entries: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 110/110 [00:26<00:00,  4.13it/s]
Number of questions scored: 110
Average score: 56.36
```