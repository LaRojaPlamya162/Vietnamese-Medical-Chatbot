from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)
import torch
from transformers import BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, PeftModel
import os
from tqdm.auto import tqdm


class TQDMCallback(TrainerCallback):
    """Simple TrainerCallback that shows a tqdm over training steps."""

    def __init__(self, desc: str = "Training steps"):
        self.pbar = None
        self.desc = desc

    def on_train_begin(self, args, state, control, **kwargs):
        total = state.max_steps if state.max_steps and state.max_steps > 0 else None
        if total:
            self.pbar = tqdm(total=total, desc=self.desc)

    def on_step_end(self, args, state, control, **kwargs):
        if self.pbar:
            self.pbar.update(1)

    def on_train_end(self, args, state, control, **kwargs):
        if self.pbar:
            self.pbar.close()
            self.pbar = None


class MedicalChatbotModel:
    def __init__(self, device_map="auto"):
        # device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # quantization / bitsandbytes config
        self.bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )

        # LoRA configs (one config reused for seq2seq translations)
        self.peft_config_translation = LoraConfig(
            r=64,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=["q", "v"],
            task_type="SEQ_2_SEQ_LM",
        )
        self.peft_config_medical = LoraConfig(
            r=64,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        )

        # datasets
        self.en_vi_dataset = load_dataset("ncduy/mt-en-vi")
        self.medical_dataset = load_dataset("ruslanmv/ai-medical-chatbot")

        # translation models / tokenizers
        # en->vi
        self.en2vi_tokenizer = AutoTokenizer.from_pretrained("VietAI/envit5-translation")
        self.en2vi_model = AutoModelForSeq2SeqLM.from_pretrained(
            "VietAI/envit5-translation",
            quantization_config=self.bnb_config,
            device_map=device_map,
        )
        self.en2vi_peft_model = get_peft_model(self.en2vi_model, self.peft_config_translation)

        # vi->en
        self.vi2en_tokenizer = AutoTokenizer.from_pretrained("VietAI/envit5-translation")
        self.vi2en_model = AutoModelForSeq2SeqLM.from_pretrained(
            "VietAI/envit5-translation",
            quantization_config=self.bnb_config,
            device_map=device_map,
        )
        self.vi2en_peft_model = get_peft_model(self.vi2en_model, self.peft_config_translation)

        # medical (english causal)
        self.medical_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", use_fast=False)
        self.medical_model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-0.5B",
            quantization_config=self.bnb_config,
            device_map=device_map,
        )
        self.medical_peft_model = get_peft_model(self.medical_model, self.peft_config_medical)

    def _preprocess_fn(self, examples, tokenizer, col_in, col_out):
        inputs = examples[col_in]
        targets = examples[col_out]
        model_inputs = tokenizer(
            inputs,
            max_length=512,
            truncation=True,
            padding="max_length",
        )
        labels = tokenizer(
            targets,
            max_length=512,
            truncation=True,
            padding="max_length",
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    def tokenize_function(self, mode):
        if mode == "en2vi":
            return self.en_vi_dataset.map(
                self._preprocess_fn,
                fn_kwargs={"tokenizer": self.en2vi_tokenizer, "col_in": "en", "col_out": "vi"},
                batched=True,
            )
        elif mode == "vi2en":
            return self.en_vi_dataset.map(
                self._preprocess_fn,
                fn_kwargs={"tokenizer": self.vi2en_tokenizer, "col_in": "vi", "col_out": "en"},
                batched=True,
            )
        elif mode == "medical":
            return self.medical_dataset.map(
                self._preprocess_fn,
                fn_kwargs={"tokenizer": self.medical_tokenizer, "col_in": "question", "col_out": "answer"},
                batched=True,
            )
        else:
            raise ValueError("Unsupported mode for tokenize_function")

    def train_model(self, mode, num_epochs=3):
        if mode == "en2vi":
            model = get_peft_model(self.en2vi_model, self.peft_config_translation)
            tokenizer = self.en2vi_tokenizer
            out_dir = "./results_en2vi"
            tokenized = self.tokenize_function("en2vi")
        elif mode == "vi2en":
            model = get_peft_model(self.vi2en_model, self.peft_config_translation)
            tokenizer = self.vi2en_tokenizer
            out_dir = "./results_vi2en"
            tokenized = self.tokenize_function("vi2en")
        elif mode == "medical":
            model = get_peft_model(self.medical_model, self.peft_config_medical)
            tokenizer = self.medical_tokenizer
            out_dir = "./results_medical"
            tokenized = self.tokenize_function("medical")
        else:
            raise ValueError("Unsupported mode for train_model")

        training_args = TrainingArguments(
            output_dir=out_dir,
            eval_strategy="epoch",
            learning_rate=2e-5,
            per_device_train_batch_size=4,
            per_device_eval_batch_size=4,
            num_train_epochs=num_epochs,
            weight_decay=0.01,
            save_total_limit=3,
            fp16=torch.cuda.is_available(),
            disable_tqdm=True,
        )

        train_dataset = tokenized.get("train")
        eval_dataset = tokenized.get("validation")

        if train_dataset is None:
            raise ValueError(f"{mode} dataset has no 'train' split")

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            callbacks=[TQDMCallback()],
        )
        trainer.train()
        model.save_pretrained(out_dir + "_lora")
        
    def _move_inputs_to_model_device(self, inputs: dict, model):
        # move only tensor values to model's first parameter device
        try:
            model_device = next(model.parameters()).device
        except StopIteration:
            model_device = self.device
        return {k: (v.to(model_device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
    
    def train_all_models(self, num_epochs=3):
        self.train_model("vi2en", num_epochs=num_epochs)
        self.train_model("medical", num_epochs=num_epochs)
        self.train_model("en2vi", num_epochs=num_epochs)

    def pipeline(
        self,
        vi_text: str,
        max_new_tokens=128,
        vi2en_lora_path: str = None,
        medical_lora_path: str = None,
        en2vi_lora_path: str = None,
    ):
        # Optionally load saved LoRA adapters (PEFT) into the already-initialized base models.
        # If a path is provided, load the adapter weights and replace the runtime peft model.
        if vi2en_lora_path and os.path.isdir(vi2en_lora_path):
            try:
                self.vi2en_peft_model = PeftModel.from_pretrained(self.vi2en_model, vi2en_lora_path)
            except Exception as e:
                print("Could not load vi2en LoRA:", e)

        if medical_lora_path:
            try:
                self.medical_peft_model = PeftModel.from_pretrained(self.medical_model, medical_lora_path)
            except Exception as e:
                print("Could not load medical LoRA:", e)
            
        if en2vi_lora_path:
            try:
                self.en2vi_peft_model = PeftModel.from_pretrained(self.en2vi_model, en2vi_lora_path)
            except Exception as e:
                print("Could not load en2vi LoRA:", e)

        # Ensure models are on the expected device
        try:
            self.vi2en_peft_model = self.vi2en_peft_model.to(self.device)
        except Exception:
            pass
        try:
            self.medical_peft_model = self.medical_peft_model.to(self.device)
        except Exception:
            pass
        try:
            self.en2vi_peft_model = self.en2vi_peft_model.to(self.device)
        except Exception:
            pass

        # 1) Vietnamese -> English
        vi_inputs = self.vi2en_tokenizer(vi_text, return_tensors="pt", truncation=True, padding=True)
        vi_inputs = self._move_inputs_to_model_device(vi_inputs, self.vi2en_peft_model)
        en_ids = self.vi2en_peft_model.generate(**vi_inputs, max_new_tokens=max_new_tokens)
        en_text = self.vi2en_tokenizer.decode(en_ids[0], skip_special_tokens=True)

        # 2) Medical model (English)
        med_inputs = self.medical_tokenizer(en_text, return_tensors="pt", truncation=True, padding=True)
        med_inputs = self._move_inputs_to_model_device(med_inputs, self.medical_peft_model)
        med_ids = self.medical_peft_model.generate(**med_inputs, max_new_tokens=max_new_tokens)
        med_text = self.medical_tokenizer.decode(med_ids[0], skip_special_tokens=True)

        # 3) English -> Vietnamese (answer)
        back_inputs = self.en2vi_tokenizer(med_text, return_tensors="pt", truncation=True, padding=True)
        back_inputs = self._move_inputs_to_model_device(back_inputs, self.en2vi_peft_model)
        vi_ids = self.en2vi_peft_model.generate(**back_inputs, max_new_tokens=max_new_tokens)
        vi_answer = self.en2vi_tokenizer.decode(vi_ids[0], skip_special_tokens=True)

        return vi_answer

if __name__ == "__main__":
    model = MedicalChatbotModel()
    # Example: train all models for 1 epoch each
    model.train_all_models(num_epochs=1)

    # Example: run pipeline with optional LoRA adapter paths
    vi_question = "Tôi bị đau đầu và sốt cao, tôi nên làm gì?"
    answer = model.pipeline(
        vi_text=vi_question,
        max_new_tokens=128,
        vi2en_lora_path="./results_vi2en_lora",
        medical_lora_path="./results_medical_lora",
        en2vi_lora_path="./results_en2vi_lora",
    )
    print("Câu trả lời:", answer)