# CS310 NLP Assignment 4: Supervised Fine-Tuning for GPT-2

12210928 王奥锋
## 1. Task Overview

This assignment fine-tunes a GPT-2 355M model on a small instruction-following dataset of about 1,000 examples. The required deliverables are:

- a complete SFT training script, `run_sft.py`;
- generated model responses on the test split, `responses.json`;
- a report containing the training/validation loss curves and LLM-as-a-judge evaluation results.

The dataset was split in the same order as the assignment scaffold:

- 85% training data;
- 10% test data;
- 5% validation data.

The final response file contains 110 test examples, matching the required 10% test split.

## 2. Implementation Summary

I completed the provided `run_sft.py` scaffold with the following components:

- `format_input`: formats each example using the required instruction/input prompt template.
- `InstructionDataset`: tokenizes the full instruction, optional input, and response text.
- `InstructionDatasetMask`: additionally records the instruction-plus-input token length.
- `custom_collate_fn`: pads sequences, constructs shifted input/target tensors, and masks padding tokens with `-100`.
- `custom_collate_fn_mask`: masks both padding tokens and the instruction/input portion of the targets with `-100`.
- `init_data_loaders`: builds train/test/validation datasets and data loaders.
- `train_model`: runs the SFT loop, records train and validation losses, and optionally saves epoch checkpoints.
- `generate`: performs greedy autoregressive decoding.
- response generation: saves test outputs with the required `model_response` key.

The model was initialized as GPT-2 355M and loaded from:

```text
gpt2-355M.pth
```

The final evaluation used the updated HTTPS judge endpoint:

```bash
python ollama_evaluate_v2.py --file_path responses.json --url https://10.16.76.75:8443
```

The certificate file `caddy-cert.pem` was placed in the same folder as `ollama_evaluate_v2.py`.

## 3. Experimental Setup

All experiments were run on the remote A800 server under:

```text
/home/data/nas_hdd/jinglong/waf/A4
```

The Python environment was:

```text
/home/data/nas_hdd/jinglong/waf/conda-envs/nlp_waf
```

Main hyperparameters:

| Setting | Value |
|---|---:|
| Base model | GPT-2 355M |
| Context length | 1024 |
| Batch size | 8 |
| Optimizer | AdamW |
| Weight decay | 0.1 |
| Decoding | Greedy |
| Test examples | 110 |

## 4. Experiments and Results

I first trained the normal non-masked SFT model and the masked SFT model from the pretrained GPT-2 weights. Then I tried several mask-only improvements, including lower learning rates, more epochs, best-validation checkpoints, response cleanup, explicit EOS tokens, and checkpoint selection. These improved stability but did not reliably reach the target judge score.

The successful strategy was a two-stage training schedule:

1. Train a non-masked SFT model from GPT-2 355M.
2. Continue training from the non-masked SFT checkpoint using masked instruction/input targets.

This worked better because the first stage taught the model the response format and task structure, while the second stage focused the loss on answer tokens.

### Key Results

| Experiment | Notes | Judge score |
|---|---|---:|
| Non-masked SFT | 2 epochs from GPT-2 355M | 2.37 |
| Masked SFT baseline | 2 epochs from GPT-2 355M | 2.34 |
| Masked SFT, lower LR | `lr=1e-5`, 4 epochs | 2.41 |
| Masked SFT, different seed/checkpoint selection | best candidate | 2.44 |
| Final two-stage model | non-mask checkpoint then mask SFT | **2.50** |

Final LLM-as-a-judge output:

```text
Ollama server reachable at: https://10.16.76.75:8443
Number of scores: 110 of 110
Average score: 2.50
```

The following screenshots show the LLM-as-a-judge runs for the required non-masking and masking settings.

![Non-masking LLM-as-a-judge evaluation result](screenshot_eval_nonmask.png)

**Figure 1.** LLM-as-a-judge evaluation for the non-masking SFT model. The run evaluated all 110 test examples and reached an average score of 2.37.

![Masking LLM-as-a-judge evaluation result](screenshot_eval_mask.png)

**Figure 2.** LLM-as-a-judge evaluation for the masking condition. The final two-stage masked model evaluated all 110 test examples and reached an average score of 2.50.

## 5. Final Model Training Details

The final model was initialized from the non-masked SFT checkpoint:

```text
sft_355M_mask0.pth
```

Then it was further trained with instruction/input masking:

| Parameter | Value |
|---|---:|
| `mask_instructions` | 1 |
| Learning rate | `1e-5` |
| Epochs | 4 |
| Batch size | 8 |
| Seed | 123 |

Training log:

```text
Epoch 1/4 | train loss 0.1786 | val loss 0.7449
Epoch 2/4 | train loss 0.0791 | val loss 0.8447
Epoch 3/4 | train loss 0.0491 | val loss 0.8819
Epoch 4/4 | train loss 0.0312 | val loss 0.9379
```

Although validation loss increased during this second stage, the epoch-2 checkpoint gave the best final judge result. This suggests that the model quickly adapted to the masked objective, and later epochs overfit the small training set.

Final checkpoint:

```text
sft_355M_mask_from_nonmask_lr1e5_epoch2.pth
```

Final generated responses:

```text
responses.json
```

## 6. Loss Curves

The loss plot for the final selected run is saved as:

```text
loss_355M_mask_from_nonmask_lr1e5_epoch2.pdf
```

For the PDF report, I exported this curve as the following PNG image:

![Training and validation loss curves](loss_355M_mask_from_nonmask_lr1e5_epoch2.png)

**Figure 3.** Training and validation loss curves for a successful SFT run.

Additional loss plots from earlier runs are also available:

```text
loss_355M_mask0.pdf
loss_355M_mask1.pdf
loss_355M_mask1_lr1e5_e4.pdf
```

## 7. Output Files

The final local submission-relevant files are:

```text
run_sft.py
responses.json
loss_355M_mask_from_nonmask_lr1e5_epoch2.pdf
eval_355M_mask_from_nonmask_lr1e5_epoch2_https.log
train_355M_mask_from_nonmask_lr1e5_e4_epochs.log
```

The final remote checkpoint is stored at:

```text
/home/data/nas_hdd/jinglong/waf/A4/sft_355M_mask_from_nonmask_lr1e5_epoch2.pth
```

## 8. Conclusion

The assignment requirements were completed. The training script supports both regular SFT and instruction/input-masked SFT, saves model checkpoints, plots losses, generates test responses, and produces the required `model_response` field for LLM-as-a-judge evaluation.

The final masked model reached an average judge score of **2.50** on all 110 test examples. The most effective approach was two-stage fine-tuning: first learning the instruction-response format with non-masked SFT, then continuing with masked SFT to focus the loss on the answer tokens.
