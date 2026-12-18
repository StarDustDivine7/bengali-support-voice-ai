# import json
# import torch
# # pyrefly: ignore[missing-import]
# from datasets import Dataset
# # pyrefly: ignore[missing-import]
# from peft import LoraConfig, get_peft_model
# from transformers import (
#     AutoModelForCausalLM,
#     AutoTokenizer,
#     TrainingArguments,
# )
# # pyrefly: ignore[missing-import]
# from trl import SFTConfig, SFTTrainer


# # 1. Load and format data
# with open("amazon_india_customer_support_policy_kb_50mb_plus.json", "r", encoding="utf-8") as f:
#   data = json.load(f)

# formatted_data = []
# lang_map = {
#     "en": "text_en",
#     "hi": "text_hi",
#     "mr": "text_mr",
#     "gu": "text_gu",
#     "hinglish": "text_hi",
#     "marathilish": "text_mr",
# }

# for item in data:
#   queries = item.get("sample_user_queries", {})
#   for lang, query_text in queries.items():
#     ans_key = lang_map.get(lang, "text_en")
#     answer_text = item.get(ans_key, "")

#     if query_text and answer_text:
#       formatted_data.append({
#           "instruction": query_text,
#           "input": "",
#           "output": answer_text,
#       })

# dataset = Dataset.from_list(formatted_data)
# dataset = dataset.shuffle(seed=42).select(range(4000))
# print("Data loaded!")


# # 2. Load base model and tokenizer
# model_id = "Qwen/Qwen2.5-0.5B-Instruct"  
# tokenizer = AutoTokenizer.from_pretrained(model_id)

# model = AutoModelForCausalLM.from_pretrained(
#     model_id,
#     torch_dtype=torch.float16,
#     device_map="auto",
#     # load_in_4bit=True,  # For QLoRA
# )

# # 3. LoRA configuration
# lora_config = LoraConfig(
#     r=8,
#     lora_alpha=32,
#     target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
#     lora_dropout=0.05,
#     bias="none",
#     task_type="CAUSAL_LM",
# )

# model = get_peft_model(model, lora_config)


# # 4. Formatting function
# def formatting_prompts_func(examples):
#   texts = []
#   for instr, out in zip(examples["instruction"], examples["output"]):
#     text = f"### Instruction:\n{instr}\n\n### Response:\n{out}<|endoftext|>"
#     texts.append(text)
#   return {"text": texts}


# dataset = dataset.map(formatting_prompts_func, batched=True)

# # 5. Training settings and start trainer
# training_args = SFTConfig(
#     output_dir="./outputs",
#     per_device_train_batch_size=2,
#     gradient_accumulation_steps=4,
#     learning_rate=2e-4,
#     # num_train_epochs=3,
#     num_train_epochs=1,
#     save_strategy="epoch",
#     logging_steps=10,
#     dataset_text_field="text",
#     # max_length=512,
#     max_length=256,
# )

# trainer = SFTTrainer(
#     model=model,
#     train_dataset=dataset,
#     processing_class=tokenizer,
#     args=training_args,
# )

# trainer.train()