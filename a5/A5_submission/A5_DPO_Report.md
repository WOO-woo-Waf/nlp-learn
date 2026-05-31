# Assignment 5 Report: DPO for GPT-2 Human Alignment

## 1. Objective

The goal of this assignment is to apply Direct Preference Optimization (DPO) to a supervised fine-tuned GPT-2 Medium 355M model. The task is to improve the model's alignment behavior using a small preference dataset, then generate responses on AlpacaEval and evaluate the DPO model against the provided reference outputs.

The final evaluation compares:

```text
model_outputs.json
vs.
reference_outputs.json
```

The expected target is a win rate above 50%.

## 2. Models Used

The final submitted model output was generated from a DPO model initialized from the stronger SFT checkpoint uploaded by the teaching staff:

```text
Initial SFT model:
gpt2-355M-sft-instruction-mask1.pth

DPO model:
gpt2-medium355M-dpo-instruction-mask1.pth
```

During DPO training, two copies of the same SFT model are used:

- `policy_model`: the trainable model, denoted as pi_theta.
- `reference_model`: the frozen reference model, denoted as pi_ref.

The policy model is updated by gradient descent, while the reference model is kept fixed in evaluation mode.

## 3. Data

The DPO training data is:

```text
instruction-data-with-preference.json
```

It contains about 1.1k examples. Each example has one instruction and a pair of responses:

- `chosen`: the preferred response.
- `rejected`: the less preferred response.

The evaluation data is AlpacaEval with 805 instructions. The DPO model generates one response for each instruction, and the outputs are saved as:

```text
model_outputs.json
```

The baseline for evaluation is:

```text
reference_outputs.json
```

## 4. Input Formatting and Masking

Each training example is formatted into an instruction prompt:

```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
...

### Input:
...

### Response:
...
```

For each example, two token sequences are created:

```text
prompt + chosen response
prompt + rejected response
```

The collate function pads sequences in the batch and creates masks. The loss is computed only on response tokens. Prompt tokens and padding tokens are masked out. This is important because DPO should optimize the preference between answers, not the likelihood of the prompt itself.

## 5. DPO Objective

For a prompt `x`, the dataset provides a preferred response `y_w` and a rejected response `y_l`.

The policy model is:

```text
pi_theta(y | x)
```

The frozen reference model is:

```text
pi_ref(y | x)
```

DPO compares the log-ratio of the policy model with the log-ratio of the reference model:

```text
model_logratio = log pi_theta(y_w | x) - log pi_theta(y_l | x)

ref_logratio = log pi_ref(y_w | x) - log pi_ref(y_l | x)
```

The DPO loss is:

```text
L_DPO = - log sigmoid(beta * (model_logratio - ref_logratio))
```

This loss becomes small when the policy model prefers `chosen` over `rejected` more strongly than the frozen reference model does.

The reward used for tracking is:

```text
chosen_reward = beta * (log pi_theta(y_w | x) - log pi_ref(y_w | x))

rejected_reward = beta * (log pi_theta(y_l | x) - log pi_ref(y_l | x))

reward_margin = chosen_reward - rejected_reward
```

Therefore, successful DPO training should show decreasing loss and increasing reward margin.

## 6. Code-Level Mapping

The implementation follows the assignment requirements:

- `PreferenceDataset` constructs prompt, chosen, and rejected sequences.
- `custom_collate_fn` pads sequences and creates response masks.
- `compute_logprobs` computes masked average token log probabilities.
- `compute_dpo_loss` implements the DPO equation.
- `compute_dpo_loss_batch` runs both policy and reference models and computes the batch loss.
- `train_model_dpo_simple` is the main training loop.

The key implementation is:

```text
policy_logratio = policy_chosen_logps - policy_rejected_logps
reference_logratio = reference_chosen_logps - reference_rejected_logps
loss = -logsigmoid(beta * (policy_logratio - reference_logratio))
```

This directly corresponds to the DPO objective.

## 7. Training Details

The final DPO run used:

```text
Initial model: gpt2-355M-sft-instruction-mask1.pth
Dataset: instruction-data-with-preference.json
Epochs: 1
Device: CUDA
Training time: 3.12 minutes
```

The training log shows the expected behavior:

```text
Near the beginning:
Train loss 0.692, Val loss 0.693
Train margin 0.014, Val margin 0.004

Near the end:
Train loss 0.607, Val loss 0.617
Train margin 1.976, Val margin 1.768
```

Thus, the loss decreased and the reward margin increased during training.

## 8. Evaluation

Responses were generated on the 805 AlpacaEval instructions using the DPO-trained model. The resulting file is:

```text
model_outputs.json
```

Evaluation was performed with AlpacaEval and the provided Qwen judge configuration:

```bash
OPENAI_CLIENT_CONFIG_PATH=/path/to/openai_configs.yaml alpaca_eval evaluate \
  --model_outputs /path/to/model_outputs.json \
  --reference_outputs /path/to/reference_outputs.json \
  --annotators_config /full/path/to/qwen_judge
```

The judge compares the DPO output and the reference output for each instruction and selects the better response.

## 9. Results

The final DPO model achieved:

```text
Model: gpt2-medium355M-dpo-instruction-mask1
Win rate: 74.8270
Length-controlled win rate: 77.0688
Wins / baseline wins / draws / total: 602 / 197 / 6 / 805
Average length: 123
```

This is above the required 50% win rate.

## 10. Conclusion

The assignment was completed successfully. The DPO training script implements the required preference dataset, collate function, DPO loss functions, and training loop. The DPO model was trained from the teaching staff's SFT GPT-2 checkpoint, the loss decreased, the reward margin increased, and the final AlpacaEval win rate against `reference_outputs.json` was 74.8270%, satisfying the assignment requirement.
