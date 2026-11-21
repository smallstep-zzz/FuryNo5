"""Build a BF16 greedy CPU reference from the same local snapshot as the Opt engine."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPTS = (
    "Reply with the sum of 7 and 5. /no_think",
    "Extract the order number only: Order F-028 has shipped. /no_think",
)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.snapshot, dtype=torch.bfloat16, local_files_only=True, attn_implementation="eager"
    ).eval()
    rows = []
    for prompt in PROMPTS:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True,
            enable_thinking=False, tokenize=True, return_dict=False,
        )
        inputs = torch.tensor([ids], dtype=torch.long)
        start = perf_counter()
        output = model.generate(
            input_ids=inputs, attention_mask=torch.ones_like(inputs), do_sample=False,
            max_new_tokens=20, pad_token_id=tokenizer.eos_token_id,
        )
        new_ids = output[0, len(ids):].tolist()
        rows.append({"prompt": prompt, "input_ids": ids, "output_ids": new_ids,
                     "text": tokenizer.decode(new_ids, skip_special_tokens=True),
                     "seconds": perf_counter() - start})
    report = {"torch": torch.__version__, "dtype": str(model.dtype), "rows": rows}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print([(row["text"], row["output_ids"]) for row in rows])


if __name__ == "__main__":
    main()
