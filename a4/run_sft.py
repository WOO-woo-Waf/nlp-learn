import argparse
import json
import torch
from functools import partial
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import tiktoken
from utils import GPTModel


def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."

        ### START YOUR CODE ###
        # Format the instruction
        f"\n\n### Instruction:\n{entry['instruction']}"
        ### END YOUR CODE ###
    )

    ### START YOUR CODE ###
    # Format the input
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    ### END YOUR CODE ###

    return instruction_text + input_text


def init_data_loaders(data, tokenizer, batch_size, dataset_class, collate_fn, seed=123, train_on_val=0):
    # Split data into train_data, test_data, val_data
    train_portion = int(len(data) * 0.85)  # 85% for training
    test_portion = int(len(data) * 0.1)    # 10% for testing
    val_portion = len(data) - train_portion - test_portion  # Remaining 5% for validation

    train_data = data[:train_portion]
    test_data = data[train_portion:train_portion + test_portion]
    val_data = data[train_portion + test_portion:]
    if train_on_val == 1:
        train_data = train_data + val_data

    train_dataset = dataset_class(train_data, tokenizer)
    test_dataset = dataset_class(test_data, tokenizer)
    val_dataset = dataset_class(val_data, tokenizer)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=collate_fn,
        generator=generator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=collate_fn,
    )

    return train_loader, test_loader, val_loader


# InstructionDataset class, without masking the instruction_plus_input positions.
class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data

        # Pre-tokenize texts
        self.encoded_texts = []
        for entry in data:
            # Format the instruction and input, by calling `format_input()`
            instruction_plus_input = format_input(entry)

            # Format the response
            response_text = f"\n\n### Response:\n{entry['output']}"

            # Concatenate the above two strings
            full_text = instruction_plus_input + response_text

            # Tokenize the full text, append EOS, and collect it.
            self.encoded_texts.append(tokenizer.encode(full_text) + [50256])

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


# InstructionDatasetMask class, with masking the instruction_plus_input positions.
class InstructionDatasetMask(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data

        # New: Separate list for instruction lengths
        self.instruction_lengths = []
        self.encoded_texts = []

        for entry in data:
            # Format the instruction and input, by calling `format_input()`
            instruction_plus_input = format_input(entry)

            # Format the response
            response_text = f"\n\n### Response:\n{entry['output']}"

            # Concatenate the above two strings
            full_text = instruction_plus_input + response_text

            # Tokenize the full text, append EOS, and collect it.
            self.encoded_texts.append(tokenizer.encode(full_text) + [50256])

            # New: collect instruction lengths, and append to self.instruction_lengths
            instruction_length = len(tokenizer.encode(instruction_plus_input))
            self.instruction_lengths.append(instruction_length)

    def __getitem__(self, index):
        # New: return both instruction lengths and texts separately
        return self.instruction_lengths[index], self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


# Custom collate function without masking
def custom_collate_fn(
    batch,
    pad_token_id=50256,
    ignore_index=-100,
    allowed_max_length=None,
    device="cpu"
    ):
    # Find the longest sequence in the batch
    batch_max_length = max(len(item)+1 for item in batch)

    # Pad and prepare inputs and targets
    inputs_list, targets_list = [], []

    for item in batch:
        # Pad sequence to batch_max_length
        padded = item + [pad_token_id] * (batch_max_length - len(item))

        # Truncate the last token for inputs
        # Shift +1 to the right for targets
        inputs = torch.tensor(padded[:-1])
        targets = torch.tensor(padded[1:])

        # Replace all but the first padding tokens in targets with ignore_index
        mask_indices = targets == pad_token_id
        if torch.any(mask_indices):
            first_pad_idx = torch.nonzero(mask_indices, as_tuple=False)[0].item()
            targets[first_pad_idx + 1:] = ignore_index

        # Optionally truncate to maximum sequence length
        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_list.append(inputs)
        targets_list.append(targets)

    # Convert list of inputs and targets to tensors and transfer to target device
    # Hint: call torch.stack()
    inputs_tensor = torch.stack(inputs_list).to(device)
    targets_tensor = torch.stack(targets_list).to(device)

    return inputs_tensor, targets_tensor


def custom_collate_fn_mask(
    batch,
    pad_token_id=50256,
    ignore_index=-100,
    allowed_max_length=None,
    device="cpu"
    ):
    instruction_lengths = [item[0] for item in batch]
    encoded_texts = [item[1] for item in batch]
    batch_max_length = max(len(item) + 1 for item in encoded_texts)

    inputs_list, targets_list = [], []
    for instruction_length, item in zip(instruction_lengths, encoded_texts):
        padded = item + [pad_token_id] * (batch_max_length - len(item))
        inputs = torch.tensor(padded[:-1])
        targets = torch.tensor(padded[1:])

        mask_indices = targets == pad_token_id
        if torch.any(mask_indices):
            first_pad_idx = torch.nonzero(mask_indices, as_tuple=False)[0].item()
            targets[first_pad_idx + 1:] = ignore_index

        targets[:max(instruction_length - 1, 0)] = ignore_index

        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_list.append(inputs)
        targets_list.append(targets)

    inputs_tensor = torch.stack(inputs_list).to(device)
    targets_tensor = torch.stack(targets_list).to(device)
    return inputs_tensor, targets_tensor


custom_collcate_fn_mask = custom_collate_fn_mask


def calc_loss_batch(input_batch, target_batch, model):
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1),
        target_batch.flatten(),
        ignore_index=-100,
    )
    return loss


def calc_loss_loader(data_loader, model, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for input_batch, target_batch in data_loader:
            input_batch = input_batch.to(device)
            target_batch = target_batch.to(device)
            total_loss += calc_loss_batch(input_batch, target_batch, model).item()
    model.train()
    return total_loss / len(data_loader)


def train_model(
    model,
    optimizer,
    device,
    n_epochs,
    batch_size,
    train_loader,
    val_loader,
    best_save_path=None,
    epoch_save_prefix="",
):
    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    for epoch in range(n_epochs):
        model.train()
        total_train_loss = 0.0
        for input_batch, target_batch in train_loader:
            input_batch = input_batch.to(device)
            target_batch = target_batch.to(device)

            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        train_loss = total_train_loss / len(train_loader)
        val_loss = calc_loss_loader(val_loader, model, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        if best_save_path and val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_save_path)
            print(f"Best checkpoint saved to {best_save_path}.", flush=True)
        if epoch_save_prefix:
            epoch_path = f"{epoch_save_prefix}_epoch{epoch + 1}.pth"
            torch.save(model.state_dict(), epoch_path)
            print(f"Epoch checkpoint saved to {epoch_path}.", flush=True)
        print(
            f"Epoch {epoch + 1}/{n_epochs} | "
            f"train loss {train_loss:.4f} | val loss {val_loss:.4f}",
            flush=True,
        )
    return train_losses, val_losses


def generate(model, input_ids, max_new_tokens:int=256):
    model.eval()
    idx = input_ids
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -1024:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)
        if idx_next.item() == 50256:
            break
    return idx[:, input_ids.shape[1]:]


def plot_losses(train_losses, val_losses, output_path):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, train_losses, label="Training loss")
    plt.plot(epochs, val_losses, label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.xticks(list(epochs))
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main(args):
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    allowed_max_length = 1024
    tokenizer = tiktoken.get_encoding("gpt2")

    if args.mask_instructions == 1:
        CustomDataset = InstructionDatasetMask
        customized_collate_fn = partial(custom_collate_fn_mask, allowed_max_length=allowed_max_length, device=device)
    elif args.mask_instructions == 0:
        CustomDataset = InstructionDataset
        customized_collate_fn = partial(custom_collate_fn, allowed_max_length=allowed_max_length, device=device)
    
    # Load the data
    with open(args.data, "r", encoding="utf-8") as file:
        data = json.load(file)
    train_loader, test_loader, val_loader = init_data_loaders(
        data, tokenizer, args.batch_size, CustomDataset, customized_collate_fn,
        seed=args.seed, train_on_val=args.train_on_val
    )
    print("Data loaded.")
    
    # Configure the model
    BASE_CONFIG = {
            "vocab_size": 50257,     # Vocabulary size
            "context_length": 1024,  # Context length
            "drop_rate": 0.0,        # Dropout rate
            "qkv_bias": True         # Query-key-value bias
    }
    model_configs = {
        "124M": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
        "355M": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    }
    BASE_CONFIG.update(model_configs[args.model_config])

    # Load the pretrained model
    model = GPTModel(BASE_CONFIG)
    state_dict = torch.load(args.model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    print("Pretrained model loaded.")

    # Training hyperparameters
    num_epochs = args.num_epochs
    batch_size = args.batch_size
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    # Run SFT 
    # Main training loop
    train_losses, val_losses = train_model(
        model, optimizer, device, num_epochs, batch_size, train_loader, val_loader,
        best_save_path=args.best_save_path,
        epoch_save_prefix=args.epoch_save_prefix,
    )

    # Save the model
    torch.save(model.state_dict(), args.save_path)
    print(f"Model saved to {args.save_path}.")

    if args.use_best_checkpoint == 1 and args.best_save_path:
        model.load_state_dict(torch.load(args.best_save_path, map_location=device, weights_only=True))
        print(f"Loaded best checkpoint from {args.best_save_path} for response generation.")

    # Plot the training and validation losses
    plot_losses(train_losses, val_losses, args.loss_plot_path)
    print(f"Loss plot saved to {args.loss_plot_path}.")

    if args.generate_responses == 1:
        responses = []
        response_prompt = "\n\n### Response:\n"
        for entry in test_loader.dataset.data:
            prompt = format_input(entry) + response_prompt
            input_ids = torch.tensor(tokenizer.encode(prompt), device=device).unsqueeze(0)
            output_ids = generate(model, input_ids, max_new_tokens=args.max_new_tokens)
            model_response = tokenizer.decode(output_ids.squeeze(0).tolist())
            model_response = model_response.split("<|endoftext|>")[0]
            model_response = model_response.split("\n\n###")[0].strip()
            response_entry = dict(entry)
            response_entry["model_response"] = model_response
            responses.append(response_entry)

        with open(args.responses_path, "w", encoding="utf-8") as file:
            json.dump(responses, file, indent=4, ensure_ascii=False)
        print(f"Responses saved to {args.responses_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="instruction-data.json")
    parser.add_argument("--model_config", type=str, choices=["124M", "355M"], default="355M")
    parser.add_argument("--model_path", type=str, default="gpt2-355M.pth")
    parser.add_argument("--num_epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--train_on_val", type=int, choices=[0, 1], default=0)
    parser.add_argument("--learning_rate", type=float, default=0.00005)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--save_path", type=str, default="sft_model.pth")
    parser.add_argument("--best_save_path", type=str, default="")
    parser.add_argument("--epoch_save_prefix", type=str, default="")
    parser.add_argument("--use_best_checkpoint", type=int, choices=[0, 1], default=0)
    parser.add_argument("--loss_plot_path", type=str, default="loss.pdf")
    parser.add_argument("--responses_path", type=str, default="responses.json")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--mask_instructions", type=int, choices=[0, 1], default=0)
    parser.add_argument("--generate_responses", type=int, choices=[0, 1], default=0)
    args = parser.parse_args()
    main(args)
