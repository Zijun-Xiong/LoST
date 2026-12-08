"""A tiny local LLaMA checkpoint for exercising the original reasoning scripts."""
import io
from pathlib import Path

import sentencepiece as spm
import torch
from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizer


def make_tiny_llama(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    corpus = ["Below is an instruction that describes a task. Write a response.",
              "### Instruction: Give the answer. ### Response: The answer is true.",
              "### Input: one two three four. false 4 answer1 solution1 ending1 option1"]
    buffer = io.BytesIO()
    spm.SentencePieceTrainer.train(sentence_iterator=iter(corpus), model_writer=buffer,
                                   vocab_size=64, hard_vocab_limit=False, minloglevel=2)
    vocab = directory / "tokenizer.model"
    vocab.write_bytes(buffer.getvalue())
    tok = LlamaTokenizer(vocab_file=str(vocab))
    tok.save_pretrained(directory)
    config = LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                         num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                         max_position_embeddings=512, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        LlamaForCausalLM(config).save_pretrained(directory)
    return directory
