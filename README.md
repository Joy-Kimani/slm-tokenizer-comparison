# Does tokenizer choice matter for a small Gĩkũyũ language model?

Most tokenizers are built around English, so a language like Gĩkũyũ can end up with long token sequences and awkward handling of letters such as ĩ and ũ. This project asks a simple question: **if I train the same small language model on the same Gĩkũyũ text and change only the tokenizer, how much does the model's quality change?**

I compared a character-level tokenizer with byte-level BPE tokenizers at three vocabulary sizes (1k, 4k, 8k). It grew out of my [Gĩkũyũ small language model](https://github.com/Joy-Kimani/gikuyu-slm-results) project, where I used a 2k BPE tokenizer without testing the alternatives.

## Result

Every run used the same 50M-parameter GPT-style model, the same text, the same training recipe and the same seed. Quality is measured in **validation bits per byte**, which can be compared across tokenizers (lower is better).

| Tokenizer | Vocab | Bytes per token | Params (M) | Context (tokens) | Best step | Val bits/byte | Train time (min) | Peak memory (GB) |
|---|---|---|---|---|---|---|---|---|
| char | 165 | 1.12 | 44.7 | 458 | 1850 | **1.264** | 57.6 | 4.25 |
| BPE 1k | 1,000 | 3.21 | 45.1 | 160 | 1350 | 1.291 | 20.4 | 2.68 |
| BPE 4k | 4,000 | 4.42 | 46.9 | 116 | 1100 | 1.291 | 17.3 | 1.89 |
| BPE 8k | 8,000 | 4.90 | 49.5 | 104 | 1150 | 1.296 | 18.1 | 2.00 |

![Validation bits per byte](figures/figures/val_bpb.png)

What I take from it:

- **The character-level model scored best**, about 0.03 bits per byte better than the three BPE models. That gap is larger than the differences I saw between the BPE runs.
- **The three BPE sizes are effectively tied** (1.291, 1.291, 1.296), even though compression rises from 3.2 to 4.9 bytes per token. Better compression did not give a better model.
- **The best score costs more.** The character model took about 3x longer to train and used about 2x the memory of BPE 4k. Its sequences are about 3.9x longer than BPE 4k on the same text (281,671 vs 71,365 validation tokens), so it will also be slower at generation time.
- **A plausible reason** (a guess, not something I tested): with only about 11 MB of text, a character model can learn spelling patterns directly, while BPE spends capacity on rare multi-character tokens that have few examples.

![Compression vs score](figures/figures/compression_vs_bpb.png)
![Cost vs score](figures/figures/cost_vs_bpb.png)
![Learning curves](figures/figures/learning_curves.png)

## How the comparison was kept fair

- **Same model and recipe:** 9 layers, 10 heads, 640 wide, dropout 0.2, AdamW, peak learning rate 1e-3, cosine schedule, early stopping with patience 8 evaluations, seed 1337.
- **Same text:** every tokenizer was trained only on the training split, and every model saw the same training text. The held-out domain was excluded, and any text that also appears in validation was removed from training.
- **Same context in bytes:** the context window is about 512 bytes for every run, so it is 458 tokens for char, 160 for BPE 1k, 116 for BPE 4k and 104 for BPE 8k. Each optimizer step covers about the same amount of text.
- **A metric that works across tokenizers:** loss per token and perplexity cannot be compared when the tokens differ. I report bits per byte, using the same validation byte count for all four runs.
- **NFC-normalised text:** letters such as ĩ and ũ are stored in one consistent form for every tokenizer.

## Limitations

- **One seed per run.** I treat differences under about 0.01 bits per byte as ties. The 0.03 gap for the character model looks real, but I have not confirmed it with a second seed.
- **Small data.** About 11 MB of text from one source and one language. Results could change with more data, a bigger model or another language.
- **Early stopping lengths differ.** The character model improved for longer (best step 1850) than the BPE models (1100 to 1350), so it trained for more steps before stopping. Each run's best checkpoint was scored.
- **Parameter counts differ slightly** (44.7M to 49.5M) because the embedding table and position embeddings change with the tokenizer.
- **Validation only.** I did not score a test set or a spoken-text set for these runs.
- **Character `<unk>` tokens:** the character tokenizer maps unseen characters to `<unk>`. Unknown tokens in validation: **TODO: fill in from `01_tokenizers`**.

## Not done yet

- A Unigram tokenizer.
- Off-the-shelf tokenizers (GPT-2, tiktoken, multilingual models) as baselines, with measures such as fertility and byte-fallback rate.
- English and Swahili comparison text.
- A second seed for the character and BPE 4k runs.

## Repository layout

```
01_tokenizers.ipynb   build the character and BPE tokenizers, compare compression, write the .bin files
02_training.ipynb     train the 50M model with one tokenizer (change tok_name, run, repeat)
03_results.ipynb      join the tables and make the charts
figures/              charts used in this README
final_results.csv     the table above
```

## How to run

The notebooks are written for Google Colab with data on Google Drive.

1. Run `01_tokenizers.ipynb` once. It writes the tokenizers and token files to `tokenizer_comparison/`.
2. In `02_training.ipynb`, set `tok_name` to `char`, `bpe_1k`, `bpe_4k` or `bpe_8k`, run it, restart the runtime, and repeat. A run takes about 17 to 58 minutes on a free T4.
3. Run `03_results.ipynb` to rebuild the table and charts.

## Data

The training text is Gĩkũyũ transcripts from the [African Next Voices](https://huggingface.co/datasets/Anv-ke/kikuyu) dataset (Anv-ke/kikuyu). The data and the trained models are not included in this repository..
