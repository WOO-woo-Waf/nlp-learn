

CS310 Natural Language Processing
Assignment 3: Pretraining a GPT-2 model
Total points: 30
Goal: Pretraining a GPT-2 model (124M parameters) on a Chinese Wikipedia text dataset.
• Extract and preprocess the text data.
• Train a new BPE tokenizer on the text data.
• Pretrain a GPT-2 model on the text data, and report the performance.
Submit:
• The completed pretraining script run_pretrain.py.
• The saved new BPE tokenizer file, e.g., wikizh_tokenizer.json
• The final saved model weights, e.g., model.pth.
• Write up a PDF report to include the results for Requirements 1 to 4 (highlighted below).
Requirements:
1) (5 points) Write your own script to extract and preprocess the text data from the zip file .
Original data source: CLUECorpus2020 (The Chinese Wikipedia subset)
Pay attention to the following details:
a) Each line in a text file is a JSON object, whose “title” and “text” fields contain the text
data. It is recommended that you concatenate the two fields.
b) You can extract the texts from all files and save the concatenated text into a single file,
e.g., wikizh.txt (this is more convenient for training the tokenizer). Or, you can save
them as separate files (this is more memory efficient during training). The statistics are
as follows:
Subfolder AA AB AC AD AE AF AG AH AI AJ AK AL AM Total
File count 100 100 100 100 100 100 100 100 100 100 100 100 74 1274
The estimated token count is about 17.8 million words (using Unix wc command).
1) (5 points) Use the provided script to train a BPE tokenizer from scratch.
a) Run train_tokenizer.py on the extracted text data.
Training takes about ~10 minutes. The output tokenizer is saved to a JSON file.
The WhiteSpace pre-tokenizer is used as default for the convenience of quick visual
check, but you may switch to ByteLevel, which is more common in practice.
You are allowed to use a different vocabulary size.
b) Report the screenshot of outputs from running compare_tokenizers.py.
From its output you can see that the newly trained tokenizer can handle Chinese input
more correctly than the original GPT-2 tokenizer.
c) Report the total number of tokens in the text data using your trained tokenizer.
1) (10 points) Complete the pretraining script. Feel free to make changes to the code in
run_pretrian.py and utils.py. They are supposed to help you but not to limit you.
a) Some code template is provided in run_pretrain.py.
You can find some argparse arguments, for instance,
--data_file, --data: File or directory containing the training text data.
If you load the entire training data into the memory at once, it will take too long and
consume too much memory. It is recommended to use a smaller fraction of data and use
iterator
--tokenizer: Path to the tokenizer you have trained in the previous step.
You should change the corresponding part in utils.py to make it support a
HuggingFace tokenizer instead of a tiktoken one.
--eval_freq: Frequency of evaluations during training
--save_ckpt_freq: Frequency of saving model checkpoints during training
In order to work with these two arguments, you need to have a counter variable
global_step that increments by 1 each time one batch data is processed.
When global_step reaches args.eval_freq, call the evaluation code and record
the training loss, validation loss, and number of tokens seen so far.
When global_step reaches args.save_ckpt_freq, use
`torch.save(model.state_dict(), …)` to save the current model parameters as
a checkpoint file.
--lr: The default learning rate is 0.0001. Training can be facilitated by techniques such
as learning rate warmup and cosine decay, which you can check in this tutorial from
Building a LLM from Scratch.
--batch_size: The batch size value depends on the size of available memory.
--debug: Uses a very small model for debugging purposes.
The config for this very small model is initialized in the main function.
b) Report the final model hyperparameters.
You are only allowed to change the vocabulary size, which should match the value used
for training the tokenizer. Do not change other hyperparameters.
1) (10 points) Pretrain the model from scratch and gather the results.
Run pretraining for at least XX iterations (counted by global_step)
(This number will be released later enough feedback is obtained)
a) Report your training parameters, including batch size, epochs (iterations if <1 epoch),
train-val split ratio, initial learning rate.
b) Report the loss curve.
Use the script from the lab.
c) The perplexity on a held-out test dataset will be computed for grading.
