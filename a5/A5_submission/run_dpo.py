"""
Direct Preference Optimization (DPO) training script.
Based on the dpo-from-scratch.ipynb notebook.
"""

import json
import os
import time
from functools import partial

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tiktoken
import torch
import torch.nn.functional as F
from utils import GPTModel
from torch.utils.data import DataLoader, Dataset

#####################################
# Dataset utilities
#####################################


def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text


def format_response(response):
    return f"### Response:\n{response}"


class PreferenceDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data

        # Pre-tokenize texts
        self.encoded_texts = []
        for entry in data:
            ### START YOUR CODE ###
            prompt = format_input(entry)
            chosen = format_response(entry["chosen"])
            rejected = format_response(entry["rejected"])
            ### END YOUR CODE ###

            chosen_full_text = prompt + "\n\n" + chosen
            rejected_full_text = prompt + "\n\n" + rejected

            ### START YOUR CODE ###
            prompt_tokens = tokenizer.encode(prompt)
            chosen_full_tokens = tokenizer.encode(chosen_full_text)
            rejected_full_tokens = tokenizer.encode(rejected_full_text)
            ### END YOUR CODE ###

            self.encoded_texts.append(
                {
                    "prompt": prompt_tokens,
                    "chosen": chosen_full_tokens,
                    "rejected": rejected_full_tokens,
                }
            )

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


def custom_collate_fn(
    batch,
    pad_token_id=50256,
    allowed_max_length=None,
    mask_prompt_tokens=True,
    device="cpu",
):
    batch_data = {
        "prompt": [],
        "chosen": [],
        "rejected": [],
        "rejected_mask": [],
        "chosen_mask": [],
    }

    max_length_common = 0
    if batch:
        for key in ["chosen", "rejected"]:
            current_max = max(len(item[key]) + 1 for item in batch)
            max_length_common = max(max_length_common, current_max)

    for item in batch:
        prompt = torch.tensor(item["prompt"])
        batch_data["prompt"].append(prompt)

        for key in ["chosen", "rejected"]:
            sequence = item[key]
            padded = sequence + [pad_token_id] * (max_length_common - len(sequence))
            mask = torch.ones(len(padded)).bool()
            mask[len(sequence) :] = False

            if mask_prompt_tokens:
                mask[: prompt.shape[0] + 2] = False

            batch_data[key].append(torch.tensor(padded))
            batch_data[f"{key}_mask"].append(mask)

    for key in ["chosen", "rejected", "chosen_mask", "rejected_mask"]:
        tensor_stack = torch.stack(batch_data[key])
        if allowed_max_length is not None:
            tensor_stack = tensor_stack[:, :allowed_max_length]
        batch_data[key] = tensor_stack.to(device)

    return batch_data


def init_data_loaders(data, tokenizer, batch_size, collate_fn):
    # Split data into train_data, test_data, val_data
    train_portion = int(len(data) * 0.85)  # 85% for training
    test_portion = int(len(data) * 0.1)  # 10% for testing
    val_portion = (
        len(data) - train_portion - test_portion
    )  # Remaining 5% for validation

    ### START YOUR CODE ###
    train_data = data[:train_portion]
    test_data = data[train_portion : train_portion + test_portion]
    val_data = data[train_portion + test_portion :]

    train_loader = DataLoader(
        PreferenceDataset(train_data, tokenizer),
        batch_size=batch_size,
        collate_fn=collate_fn,
        shuffle=True,
        drop_last=True,
    )
    test_loader = DataLoader(
        PreferenceDataset(test_data, tokenizer),
        batch_size=batch_size,
        collate_fn=collate_fn,
        shuffle=False,
        drop_last=False,
    )
    val_loader = DataLoader(
        PreferenceDataset(val_data, tokenizer),
        batch_size=batch_size,
        collate_fn=collate_fn,
        shuffle=False,
        drop_last=False,
    )
    ### END YOUR CODE ###

    return train_loader, test_loader, val_loader


#####################################
# DPO Loss
#####################################


def compute_dpo_loss(
    model_chosen_logprobs,
    model_rejected_logprobs,
    reference_chosen_logprobs,
    reference_rejected_logprobs,
    beta=0.1,
):
    model_logratios = model_chosen_logprobs - model_rejected_logprobs
    reference_logratios = reference_chosen_logprobs - reference_rejected_logprobs
    logits = model_logratios - reference_logratios

    losses = -F.logsigmoid(beta * logits)

    chosen_rewards = (model_chosen_logprobs - reference_chosen_logprobs).detach()
    rejected_rewards = (model_rejected_logprobs - reference_rejected_logprobs).detach()

    return losses.mean(), chosen_rewards.mean(), rejected_rewards.mean()


def compute_logprobs(logits, labels, selection_mask=None):
    labels = labels[:, 1:].clone()
    logits = logits[:, :-1, :]

    log_probs = F.log_softmax(logits, dim=-1)

    selected_log_probs = torch.gather(
        input=log_probs, dim=-1, index=labels.unsqueeze(-1)
    ).squeeze(-1)

    if selection_mask is not None:
        mask = selection_mask[:, 1:].clone()
        selected_log_probs = selected_log_probs * mask
        avg_log_prob = selected_log_probs.sum(-1) / mask.sum(-1).clamp(min=1)
        return avg_log_prob
    else:
        return selected_log_probs.mean(-1)


def compute_dpo_loss_batch(batch, policy_model, reference_model, beta):
    policy_chosen_log_probas = compute_logprobs(
        logits=policy_model(batch["chosen"]),
        labels=batch["chosen"],
        selection_mask=batch["chosen_mask"],
    )
    policy_rejected_log_probas = compute_logprobs(
        logits=policy_model(batch["rejected"]),
        labels=batch["rejected"],
        selection_mask=batch["rejected_mask"],
    )

    with torch.no_grad():
        ref_chosen_log_probas = compute_logprobs(
            logits=reference_model(batch["chosen"]),
            labels=batch["chosen"],
            selection_mask=batch["chosen_mask"],
        )
        ref_rejected_log_probas = compute_logprobs(
            logits=reference_model(batch["rejected"]),
            labels=batch["rejected"],
            selection_mask=batch["rejected_mask"],
        )

    loss, chosen_rewards, rejected_rewards = compute_dpo_loss(
        model_chosen_logprobs=policy_chosen_log_probas,
        model_rejected_logprobs=policy_rejected_log_probas,
        reference_chosen_logprobs=ref_chosen_log_probas,
        reference_rejected_logprobs=ref_rejected_log_probas,
        beta=beta,
    )
    return loss, chosen_rewards, rejected_rewards


#####################################
# Training
#####################################


def compute_dpo_loss_loader(
    data_loader, policy_model, reference_model, beta, num_batches=None
):
    if len(data_loader) == 0:
        return {
            "loss": float("nan"),
            "chosen_reward": float("nan"),
            "rejected_reward": float("nan"),
            "reward_margin": float("nan"),
        }

    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    total_loss = 0.0
    total_chosen_reward = 0.0
    total_rejected_reward = 0.0

    for i, batch in enumerate(data_loader):
        if i >= num_batches:
            break
        loss, chosen_rewards, rejected_rewards = compute_dpo_loss_batch(
            batch, policy_model, reference_model, beta
        )
        total_loss += loss.item()
        total_chosen_reward += chosen_rewards.item()
        total_rejected_reward += rejected_rewards.item()

    chosen_reward = total_chosen_reward / num_batches
    rejected_reward = total_rejected_reward / num_batches
    return {
        "loss": total_loss / num_batches,
        "chosen_reward": chosen_reward,
        "rejected_reward": rejected_reward,
        "reward_margin": chosen_reward - rejected_reward,
    }


def evaluate_dpo_loss_loader(
    policy_model, reference_model, train_loader, val_loader, beta, eval_iter
):
    policy_model.eval()
    reference_model.eval()
    with torch.no_grad():
        train_metrics = compute_dpo_loss_loader(
            train_loader, policy_model, reference_model, beta, num_batches=eval_iter
        )
        val_metrics = compute_dpo_loss_loader(
            val_loader, policy_model, reference_model, beta, num_batches=eval_iter
        )
    policy_model.train()
    return train_metrics, val_metrics


def train_model_dpo_simple(
    policy_model,
    reference_model,
    train_loader,
    val_loader,
    optimizer,
    num_epochs,
    beta,
    eval_freq,
    eval_iter,
    tokenizer,
):
    tracking = {
        "train_losses": [],
        "train_chosen_rewards": [],
        "train_rejected_rewards": [],
        "val_losses": [],
        "val_chosen_rewards": [],
        "val_rejected_rewards": [],
        "tokens_seen": [],
    }
    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        policy_model.train()
        reference_model.eval()

        for batch in train_loader:
            optimizer.zero_grad()
            loss, chosen_rewards, rejected_rewards = compute_dpo_loss_batch(
                batch=batch,
                policy_model=policy_model,
                reference_model=reference_model,
                beta=beta,
            )
            loss.backward()
            optimizer.step()

            tokens_seen += (
                batch["chosen_mask"].sum().item() + batch["rejected_mask"].sum().item()
            )
            global_step += 1

            if global_step % eval_freq == 0:
                train_metrics, val_metrics = evaluate_dpo_loss_loader(
                    policy_model=policy_model,
                    reference_model=reference_model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    beta=beta,
                    eval_iter=eval_iter,
                )

                tracking["train_losses"].append(train_metrics["loss"])
                tracking["train_chosen_rewards"].append(train_metrics["chosen_reward"])
                tracking["train_rejected_rewards"].append(
                    train_metrics["rejected_reward"]
                )
                tracking["val_losses"].append(val_metrics["loss"])
                tracking["val_chosen_rewards"].append(val_metrics["chosen_reward"])
                tracking["val_rejected_rewards"].append(val_metrics["rejected_reward"])
                tracking["tokens_seen"].append(tokens_seen)

                print(
                    f"Ep {epoch + 1} (Step {global_step:06d}): "
                    f"Train loss {train_metrics['loss']:.3f}, "
                    f"Val loss {val_metrics['loss']:.3f}, "
                    f"Train margin {train_metrics['reward_margin']:.3f}, "
                    f"Val margin {val_metrics['reward_margin']:.3f}"
                )

    return tracking


def plot_tracking_curves(tracking, train_key, val_key, ylabel, output_path):
    if not tracking["tokens_seen"]:
        print(f"Skipping {output_path}: no tracked values.")
        return

    epochs_seen = torch.linspace(0, 1, len(tracking["tokens_seen"])).tolist()
    plt.figure(figsize=(5, 3))
    plt.plot(epochs_seen, tracking[train_key], label=f"Training {ylabel}")
    plt.plot(
        epochs_seen, tracking[val_key], linestyle="-.", label=f"Validation {ylabel}"
    )
    plt.xlabel("Epochs")
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


#####################################
# Main
#####################################

if __name__ == "__main__":
    # Device setup
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print("Device:", device)

    # Load dataset
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, "instruction-data-with-preference.json")
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    print("Number of entries:", len(data))

    # Tokenizer and data loaders
    tokenizer = tiktoken.get_encoding("gpt2")

    customized_collate_fn = partial(
        custom_collate_fn,
        device=device,
        mask_prompt_tokens=True,
        allowed_max_length=1024,
    )
    batch_size = 8
    torch.manual_seed(123)

    # Initialize data loaders
    ### START YOUR CODE ###
    train_loader, test_loader, val_loader = init_data_loaders(
        data=data,
        tokenizer=tokenizer,
        batch_size=batch_size,
        collate_fn=customized_collate_fn,
    )
    ### END YOUR CODE ###

    # Configure the model
    BASE_CONFIG = {
        "vocab_size": 50257,  # Vocabulary size
        "context_length": 1024,  # Context length
        "drop_rate": 0.0,  # Dropout rate
        "qkv_bias": True,  # Query-key-value bias
    }
    model_configs = {
        "124M": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
        "355M": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    }
    BASE_CONFIG.update(model_configs["355M"])

    model = GPTModel(BASE_CONFIG)

    # Load policy and reference models
    ### START YOUR CODE ###
    model_path = os.environ.get(
        "DPO_MODEL_PATH", os.path.join(script_dir, "gpt2-355M-sft.pth")
    )
    checkpoint = torch.load(
        model_path,
        map_location=torch.device("cpu"),
        weights_only=True,
    )

    policy_model = model.to(device)
    policy_model.load_state_dict(checkpoint)
    policy_model.train()

    reference_model = GPTModel(BASE_CONFIG).to(device)
    reference_model.load_state_dict(checkpoint)
    reference_model.eval()
    for param in reference_model.parameters():
        param.requires_grad = False
    ### END YOUR CODE ###
    print("Pretrained model loaded.")

    # Training
    start_time = time.time()
    torch.manual_seed(123)

    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=5e-6, weight_decay=0.01)
    num_epochs = 1

    ### START YOUR CODE ###
    tracking = train_model_dpo_simple(
        policy_model=policy_model,
        reference_model=reference_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        num_epochs=num_epochs,
        beta=0.1,
        eval_freq=5,
        eval_iter=5,
        tokenizer=tokenizer,
    )
    ### END YOUR CODE ###

    end_time = time.time()
    execution_time_minutes = (end_time - start_time) / 60
    print(f"Training completed in {execution_time_minutes:.2f} minutes.")

    # Save the policy model
    ### START YOUR CODE ###
    output_model_path = os.environ.get(
        "DPO_OUTPUT_MODEL", os.path.join(script_dir, "gpt2-medium355M-dpo.pth")
    )
    torch.save(policy_model.state_dict(), output_model_path)
    ### END YOUR CODE ###
    print("Saved policy model to gpt2-medium355M-dpo.pth")

    # Plot the loss and reward margin curves
    ### START YOUR CODE HERE ###
    tracking["train_reward_margins"] = [
        chosen - rejected
        for chosen, rejected in zip(
            tracking["train_chosen_rewards"], tracking["train_rejected_rewards"]
        )
    ]
    tracking["val_reward_margins"] = [
        chosen - rejected
        for chosen, rejected in zip(
            tracking["val_chosen_rewards"], tracking["val_rejected_rewards"]
        )
    ]
    with open(
        os.environ.get(
            "DPO_METRICS_PATH", os.path.join(script_dir, "dpo_training_metrics.json")
        ),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(tracking, f, indent=2)
    plot_tracking_curves(
        tracking,
        train_key="train_losses",
        val_key="val_losses",
        ylabel="loss",
        output_path=os.environ.get(
            "DPO_LOSS_PLOT", os.path.join(script_dir, "dpo_loss_curve.pdf")
        ),
    )
    plot_tracking_curves(
        tracking,
        train_key="train_reward_margins",
        val_key="val_reward_margins",
        ylabel="reward margin",
        output_path=os.environ.get(
            "DPO_REWARD_PLOT",
            os.path.join(script_dir, "dpo_reward_margin_curve.pdf"),
        ),
    )
    ### END YOUR CODE HERE ###
