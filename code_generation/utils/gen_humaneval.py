import argparse
import torch
import sys
import os
import json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "peft", "src"))
from peft import PeftModel
from transformers import GenerationConfig, AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset, concatenate_datasets
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument('--base_model', type=str, help="")
parser.add_argument('--lora_weights', type=str, help="")
parser.add_argument('--output_file', type=str, default="human_eval.json", help="")
parser.add_argument("--data", type=str, default="openai_humaneval")
parser.add_argument("--batch_size", type=int, default=4, help="")
parser.add_argument('--temperature', type=float, default=0.1, help="")
parser.add_argument('--top_p', type=float, default=1, help="")
limit = parser.add_mutually_exclusive_group()
limit.add_argument('--max_new_tokens', type=int, help='Maximum newly generated tokens (paper setting).')
parser.add_argument('--precision', choices=['bf16', 'fp16', 'fp32'], default='bf16')
parser.add_argument('--cpu', action='store_true')
limit.add_argument('--max_tokens', type=int, default=1024, help="")
args = parser.parse_args()

# stop_tokens = ["Question:", "Question", "USER:", "USER", "ASSISTANT:", "ASSISTANT", "Instruction:", "Instruction", "Response:", "Response"]
stop_tokens = ["### Instruction:", "### Response:", "### Input:", "</s>"]

generation_config = GenerationConfig(
    temperature=args.temperature,
    top_p=args.top_p,
    **({"max_new_tokens": args.max_new_tokens} if args.max_new_tokens is not None else {"max_length": args.max_tokens}),
    do_sample=False,
    # do_sample=True,
    stop_strings=stop_tokens
)
model = AutoModelForCausalLM.from_pretrained(
    args.base_model,
    torch_dtype=getattr(torch, {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[args.precision]),
    # torch_dtype=torch.float16,
    device_map={"": "cpu"} if args.cpu else "auto",
    trust_remote_code=True,
)

tokenizer = AutoTokenizer.from_pretrained(args.base_model)
# tokenizer = AutoTokenizer.from_pretrained(args.lora_weights)
tokenizer.pad_token_id=tokenizer.eos_token_id
tokenizer.padding_side = "left"

if args.lora_weights:
    model = PeftModel.from_pretrained(
        model,
        args.lora_weights,
        torch_dtype=getattr(torch, {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[args.precision]),
        # torch_dtype=torch.float16,
        # device_map={"":0}
        device_map={"": "cpu"} if args.cpu else "auto",
    )
model.eval()

def batch_data(data_list, batch_size=1):
    n = len(data_list) // batch_size
    batch_data = []
    for i in range(n-1):
        start = i * batch_size
        end = (i+1)*batch_size
        batch_data.append(data_list[start:end])

    last_start = (n-1) * batch_size
    last_end = sys.maxsize
    batch_data.append(data_list[last_start:last_end])
    return batch_data

# dataset = load_dataset(args.data)['test']
# batch_dataset_query = batch_data(dataset["prompt"], batch_size=args.batch_size)
# batch_dataset_answer = batch_data(dataset["test"], batch_size=args.batch_size)

# all_test_dataset = []
dataset = load_dataset(args.data, split="test")

batch_dataset_query = batch_data(dataset["instruction"], batch_size=args.batch_size)
batch_dataset_answer = batch_data(dataset["output"], batch_size=args.batch_size)
batch_dataset_task = batch_data(dataset["type"], batch_size=args.batch_size)

os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
# Each run replaces its previous responses only after generation completes.
from tempfile import NamedTemporaryFile
response_tmp = NamedTemporaryFile(mode="w", encoding="utf-8", delete=False, dir=os.path.dirname(os.path.abspath(args.output_file)))
response_tmp.close()
test_cases = []
candidates = []

# for idx, (batch_query, batch_answer) in enumerate(tqdm(zip(batch_dataset_query, batch_dataset_answer), total=len(batch_dataset_query))):
for idx, (batch_query, batch_answer, batch_task) in enumerate(tqdm(zip(batch_dataset_query, batch_dataset_answer, batch_dataset_task), total=len(batch_dataset_query))):
    inputs = tokenizer(batch_query, return_tensors="pt", padding=True, return_token_type_ids=False)
    for key in inputs:
        inputs[key]=inputs[key].to(model.get_input_embeddings().weight.device)

    output = model.generate(
        **inputs,
        tokenizer=tokenizer,
        pad_token_id=tokenizer.eos_token_id,
        generation_config=generation_config,
        return_dict_in_generate=True,
        output_scores=True
    )

    completions = tokenizer.batch_decode(output.sequences, skip_special_tokens=True)
    completions = [c.split("### Response:")[1].strip() if "### Response:" in c else c for c in completions]
    # completions = [c.split("### Instruction:")[0].strip() for c in completions]  # 截断后续内容

    # test_cases.extend(batch_answer)
    # candidates.extend([[o] for o in completions])

    # for query, completion, answer in zip(batch_query, completions, batch_answer):
    for query, completion, answer, task in zip(batch_query, completions, batch_answer, batch_task):
        # save_path = args.lora_weights if args.lora_weights else args.base_model
        with open(response_tmp.name, 'a', encoding='utf-8') as f:
            json.dump({'type': task, 'query': query, 'output': completion, 'answer': answer}, f)
            f.write('\n')

os.replace(response_tmp.name, args.output_file)
