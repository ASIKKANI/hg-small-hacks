import os
import modal

# 1. Define the Modal App
app = modal.App("minicpm-liminal-finetune")

# 2. Build the Cloud Environment (Docker Image)
image = (
    modal.Image.debian_slim()
    .pip_install(
        "torch",
        "transformers==4.46.0",
        "peft",
        "trl",
        "accelerate",
        "bitsandbytes",
        "datasets",
        "hf_transfer"
    )
    .add_local_file("./dataset.jsonl", remote_path="/root/dataset.jsonl")
)

# 3. Define the Training Function to Run on the GPU
@app.function(
    image=image,
    gpu="A10G",
    timeout=1800, # 30 minutes max
    secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})]
)
def train():
    import torch
    from datasets import load_dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import SFTConfig, SFTTrainer

    print("--- STEP 1: Loading Dataset ---")
    dataset = load_dataset("json", data_files="/root/dataset.jsonl", split="train")
    print(f"Loaded {len(dataset)} training examples.")

    model_id = "openbmb/MiniCPM-2B-sft-bf16"

    print("--- STEP 2: Loading Base Model in 4-bit (QLoRA) ---")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    )

    model = prepare_model_for_kbit_training(model)

    print("--- STEP 3: Setting Up LoRA Configuration ---")
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    print("--- STEP 4: Setting Up Trainer & Arguments ---")
    # Hyperparameters for training using SFTConfig
    training_args = SFTConfig(
        output_dir="./results",
        max_seq_length=512,                 # Sequence length limit (configured in SFTConfig)
        num_train_epochs=3,                 # Go through the dataset 3 times
        per_device_train_batch_size=4,      # Batch size
        gradient_accumulation_steps=4,      # Accumulate gradients to simulate batch size of 16
        optim="paged_adamw_8bit",           # 8-bit Adam optimizer saves VRAM
        logging_steps=5,                    # Log progress every 5 steps
        learning_rate=2e-4,                 # Fine-tuning learning rate
        bf16=True,                          # Use bfloat16 precision
        max_grad_norm=0.3,
        warmup_ratio=0.03,
        lr_scheduler_type="constant",
        save_strategy="no"                  # Don't save intermediate checkpoints to save time
    )

    # Hugging Face SFTTrainer handles the training loop
    # In recent TRL releases, the 'tokenizer' argument is deprecated and replaced by 'processing_class'.
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,         # We use processing_class to satisfy modern TRL versions
        args=training_args,
    )

    print("--- STEP 5: Launching Fine-Tuning ---")
    trainer.train()
    print("Fine-tuning completed successfully!")

    print("--- STEP 6: Merging LoRA Weights and Uploading ---")
    # Save adapter locally inside the container
    adapter_path = "./temp_adapter"
    trainer.model.save_pretrained(adapter_path)
    
    # Free memory before loading base model for merge
    del model
    del trainer
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    # Reload base model in standard bfloat16 (no quantization)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cpu", # load to CPU first for merge
        trust_remote_code=True
    )

    # Load the adapter on top of the base model
    from peft import PeftModel
    peft_model = PeftModel.from_pretrained(base_model, adapter_path)
    
    # Merge the weights
    print("Merging adapter with base model...")
    merged_model = peft_model.merge_and_unload()

    # Push the final merged model and tokenizer to your Hugging Face space
    hf_username = "skyfallonme"
    hf_repo_id = f"{hf_username}/minicpm-2b-radio-liminal"
    
    print(f"Uploading merged model to Hugging Face Hub: {hf_repo_id}...")
    merged_model.push_to_hub(hf_repo_id, private=False)
    tokenizer.push_to_hub(hf_repo_id, private=False)
    
    print("\n" + "="*50)
    print(f"SUCCESS! Your fine-tuned model is live at: https://huggingface.co/{hf_repo_id}")
    print("="*50)

if __name__ == "__main__":
    with modal.enable_output():
        app.run()
