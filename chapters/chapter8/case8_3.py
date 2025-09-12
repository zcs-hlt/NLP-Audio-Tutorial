# Complete Whisper Training System for SLUE-VoxCeleb
import os
import torch
import torch.nn as nn
import pandas as pd
from pathlib import Path
from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq
import numpy as np
from tqdm import tqdm

# Import modules from previous sections
from case8_1 import WhisperDataPreprocessor
from case8_2 import WhisperFinetuningConfig, WhisperModel, WhisperLoRAModel
# Import WER evaluation from Chapter 7
from case7_3_1 import WEREvaluator

class SLUEVoxCelebDataManager:
    """SLUE-VoxCeleb dataset manager for complete training"""
    
    def __init__(self, data_root="../data/slue-voxceleb"):
        self.data_root = Path(data_root)
        self.audio_root = self.data_root / "slue-voxceleb-sa" / "fine-tune-wav"
    
    def load_tsv_data(self, split="fine-tune"):
        """Load data from TSV files"""
        tsv_file = self.data_root / f"slue-voxceleb_{split}.tsv"
        df = pd.read_csv(tsv_file, sep='\t')
        
        # Filter data based on split
        if split == "fine-tune":
            df = df[df['split'] == 'fine-tune']
        elif split == "dev":
            df = df[df['split'] == 'dev']
        elif split == "test":
            df = df[df['split'] == 'test']
        
        print(f"Loaded {len(df)} samples for {split} split")
        return df
    
    def prepare_training_data(self):
        """Prepare complete training dataset"""
        print("Preparing training data...")
        
        # Load training data
        train_df = self.load_tsv_data("fine-tune")
        dev_df = self.load_tsv_data("dev")
        test_df = self.load_tsv_data("test")
        
        # Prepare data lists
        train_data = []
        dev_data = []
        test_data = []
        
        # Process training data
        for _, row in tqdm(train_df.iterrows(), total=len(train_df), desc="Processing train data"):
            audio_id = row['id']
            text = row['normalized_text']
            audio_file = self.audio_root / f"{audio_id}.wav"
            
            if audio_file.exists():
                train_data.append({
                    'audio_path': str(audio_file),
                    'text': text,
                    'id': audio_id
                })
        
        # Process dev data
        for _, row in tqdm(dev_df.iterrows(), total=len(dev_df), desc="Processing dev data"):
            audio_id = row['id']
            text = row['normalized_text']
            audio_file = self.audio_root / f"{audio_id}.wav"
            
            if audio_file.exists():
                dev_data.append({
                    'audio_path': str(audio_file),
                    'text': text,
                    'id': audio_id
                })
        
        # Process test data
        for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Processing test data"):
            audio_id = row['id']
            text = row['normalized_text']
            audio_file = self.audio_root / f"{audio_id}.wav"
            
            if audio_file.exists():
                test_data.append({
                    'audio_path': str(audio_file),
                    'text': text,
                    'id': audio_id
                })
        
        print(f"Prepared {len(train_data)} train, {len(dev_data)} dev, {len(test_data)} test samples")
        
        return train_data, dev_data, test_data

class WhisperTrainer(Trainer):
    """Custom Whisper trainer with WER evaluation for SLUE-VoxCeleb"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.wer_evaluator = WEREvaluator(use_external_package=False)
    
    def compute_loss(self, model, inputs, return_outputs=False):
        """Compute loss"""
        input_features = inputs["input_features"]
        labels = inputs["labels"]
        
        outputs = model(input_features=input_features, labels=labels)
        loss = outputs.loss
        return (loss, outputs) if return_outputs else loss
    
    def compute_metrics(self, eval_pred):
        """Compute evaluation metrics using Chapter 7 WER evaluator"""
        pred_ids = eval_pred.predictions
        label_ids = eval_pred.label_ids
        
        # Replace -100 with pad_token_id
        label_ids[label_ids == -100] = self.tokenizer.pad_token_id
        
        # Decode predictions and labels
        pred_str = self.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = self.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        
        # Compute WER using Chapter 7 evaluator
        wers = []
        for pred, label in zip(pred_str, label_str):
            wer = self.wer_evaluator.compute_wer(pred, label)
            wers.append(wer)
        
        return {"wer": np.mean(wers)}

class WhisperFinetuner:
    """Whisper full fine-tuning for SLUE-VoxCeleb dataset"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize model and processor
        self.model = WhisperModel(config)
        self.processor = self.model.processor
        
        # Initialize WER evaluator
        self.wer_evaluator = WEREvaluator(use_external_package=False)
    
    def prepare_datasets(self, train_data, dev_data):
        """Prepare datasets for training"""
        print("Preparing datasets for training...")
        
        # Create preprocessor
        preprocessor = WhisperDataPreprocessor(self.config.model_name)
        
        # Prepare datasets
        train_dataset = preprocessor.prepare_dataset(train_data, language=self.config.language)
        eval_dataset = preprocessor.prepare_dataset(dev_data, language=self.config.language)
        
        print(f"Prepared {len(train_dataset)} training samples and {len(eval_dataset)} evaluation samples")
        
        return train_dataset, eval_dataset
    
    def train(self, train_data, dev_data):
        """Train Whisper model with complete dataset"""
        print("Starting Whisper full fine-tuning...")
        
        # Prepare datasets
        train_dataset, eval_dataset = self.prepare_datasets(train_data, dev_data)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_train_epochs,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            per_device_eval_batch_size=self.config.per_device_eval_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            warmup_steps=self.config.warmup_steps,
            max_steps=self.config.max_steps,
            fp16=self.config.fp16,
            evaluation_strategy=self.config.evaluation_strategy,
            eval_steps=self.config.eval_steps,
            save_steps=self.config.save_steps,
            logging_steps=self.config.logging_steps,
            save_total_limit=self.config.save_total_limit,
            remove_unused_columns=self.config.remove_unused_columns,
            group_by_length=self.config.group_by_length,
            dataloader_pin_memory=self.config.dataloader_pin_memory,
            load_best_model_at_end=True,
            metric_for_best_model="wer",
            greater_is_better=False,
            push_to_hub=False,
            report_to=None
        )
        
        # Data collator
        data_collator = DataCollatorForSeq2Seq(
            tokenizer=self.processor.tokenizer,
            model=self.model.model,
            padding=True
        )
        
        # Initialize trainer
        trainer = WhisperTrainer(
            model=self.model.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            tokenizer=self.processor.tokenizer
        )
        
        # Train
        print("Starting training...")
        trainer.train()
        
        # Save model
        trainer.save_model()
        self.processor.save_pretrained(self.config.output_dir)
        
        print(f"Model saved to {self.config.output_dir}")
        return trainer
    
    def evaluate(self, test_data):
        """Evaluate model"""
        print("Evaluating Whisper model...")
        
        # Prepare test dataset
        preprocessor = WhisperDataPreprocessor(self.config.model_name)
        test_dataset = preprocessor.prepare_dataset(test_data, language=self.config.language)
        
        # Training arguments for evaluation
        eval_args = TrainingArguments(
            output_dir="./eval_output",
            per_device_eval_batch_size=self.config.per_device_eval_batch_size,
            remove_unused_columns=False,
            dataloader_pin_memory=False
        )
        
        # Data collator
        data_collator = DataCollatorForSeq2Seq(
            tokenizer=self.processor.tokenizer,
            model=self.model.model,
            padding=True
        )
        
        # Initialize trainer for evaluation
        trainer = WhisperTrainer(
            model=self.model.model,
            args=eval_args,
            eval_dataset=test_dataset,
            data_collator=data_collator,
            tokenizer=self.processor.tokenizer
        )
        
        # Evaluate
        eval_results = trainer.evaluate()
        
        print(f"Evaluation results: {eval_results}")
        return eval_results

class WhisperLoRAFinetuner:
    """Whisper LoRA fine-tuning for SLUE-VoxCeleb dataset"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize LoRA model and processor
        self.model = WhisperLoRAModel(config)
        self.processor = self.model.processor
        
        # Initialize WER evaluator
        self.wer_evaluator = WEREvaluator(use_external_package=False)
    
    def prepare_datasets(self, train_data, dev_data):
        """Prepare datasets for training"""
        print("Preparing datasets for LoRA training...")
        
        # Create preprocessor
        preprocessor = WhisperDataPreprocessor(self.config.model_name)
        
        # Prepare datasets
        train_dataset = preprocessor.prepare_dataset(train_data, language=self.config.language)
        eval_dataset = preprocessor.prepare_dataset(dev_data, language=self.config.language)
        
        print(f"Prepared {len(train_dataset)} training samples and {len(eval_dataset)} evaluation samples")
        
        return train_dataset, eval_dataset
    
    def train(self, train_data, dev_data):
        """Train Whisper LoRA model with complete dataset"""
        print("Starting Whisper LoRA fine-tuning...")
        
        # Prepare datasets
        train_dataset, eval_dataset = self.prepare_datasets(train_data, dev_data)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=f"{self.config.output_dir}_lora",
            num_train_epochs=self.config.num_train_epochs,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            per_device_eval_batch_size=self.config.per_device_eval_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate * 2,  # Higher LR for LoRA
            warmup_steps=self.config.warmup_steps,
            max_steps=self.config.max_steps,
            fp16=self.config.fp16,
            evaluation_strategy=self.config.evaluation_strategy,
            eval_steps=self.config.eval_steps,
            save_steps=self.config.save_steps,
            logging_steps=self.config.logging_steps,
            save_total_limit=self.config.save_total_limit,
            remove_unused_columns=self.config.remove_unused_columns,
            group_by_length=self.config.group_by_length,
            dataloader_pin_memory=self.config.dataloader_pin_memory,
            load_best_model_at_end=True,
            metric_for_best_model="wer",
            greater_is_better=False,
            push_to_hub=False,
            report_to=None
        )
        
        # Data collator
        data_collator = DataCollatorForSeq2Seq(
            tokenizer=self.processor.tokenizer,
            model=self.model.model,
            padding=True
        )
        
        # Initialize trainer
        trainer = WhisperTrainer(
            model=self.model.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            tokenizer=self.processor.tokenizer
        )
        
        # Train
        print("Starting LoRA training...")
        trainer.train()
        
        # Save model
        trainer.save_model()
        self.processor.save_pretrained(f"{self.config.output_dir}_lora")
        
        print(f"LoRA model saved to {self.config.output_dir}_lora")
        return trainer
    
    def evaluate(self, test_data):
        """Evaluate LoRA model"""
        print("Evaluating Whisper LoRA model...")
        
        # Prepare test dataset
        preprocessor = WhisperDataPreprocessor(self.config.model_name)
        test_dataset = preprocessor.prepare_dataset(test_data, language=self.config.language)
        
        # Training arguments for evaluation
        eval_args = TrainingArguments(
            output_dir="./eval_output_lora",
            per_device_eval_batch_size=self.config.per_device_eval_batch_size,
            remove_unused_columns=False,
            dataloader_pin_memory=False
        )
        
        # Data collator
        data_collator = DataCollatorForSeq2Seq(
            tokenizer=self.processor.tokenizer,
            model=self.model.model,
            padding=True
        )
        
        # Initialize trainer for evaluation
        trainer = WhisperTrainer(
            model=self.model.model,
            args=eval_args,
            eval_dataset=test_dataset,
            data_collator=data_collator,
            tokenizer=self.processor.tokenizer
        )
        
        # Evaluate
        eval_results = trainer.evaluate()
        
        print(f"LoRA evaluation results: {eval_results}")
        return eval_results

class CompleteWhisperTrainingSystem:
    """Complete Whisper training system for SLUE-VoxCeleb"""
    
    def __init__(self, config):
        self.config = config
        self.data_manager = SLUEVoxCelebDataManager()
        self.full_finetuner = WhisperFinetuner(config)
        self.lora_finetuner = WhisperLoRAFinetuner(config)
    
    def run_full_training(self):
        """Run complete full fine-tuning"""
        print("=== Starting Complete Full Fine-tuning ===")
        
        # Prepare data
        train_data, dev_data, test_data = self.data_manager.prepare_training_data()
        
        # Train model
        trainer = self.full_finetuner.train(train_data, dev_data)
        
        # Evaluate on test set
        print("Evaluating on test set...")
        test_results = self.full_finetuner.evaluate(test_data)
        
        print("Full fine-tuning completed!")
        return trainer, test_results
    
    def run_lora_training(self):
        """Run complete LoRA fine-tuning"""
        print("=== Starting Complete LoRA Fine-tuning ===")
        
        # Prepare data
        train_data, dev_data, test_data = self.data_manager.prepare_training_data()
        
        # Train LoRA model
        trainer = self.lora_finetuner.train(train_data, dev_data)
        
        # Evaluate on test set
        print("Evaluating LoRA model on test set...")
        test_results = self.lora_finetuner.evaluate(test_data)
        
        print("LoRA fine-tuning completed!")
        return trainer, test_results
    
    def run_both_training(self):
        """Run both full and LoRA training"""
        print("=== Starting Both Full and LoRA Training ===")
        
        # Prepare data once
        train_data, dev_data, test_data = self.data_manager.prepare_training_data()
        
        # Full fine-tuning
        print("\n--- Full Fine-tuning ---")
        full_trainer = self.full_finetuner.train(train_data, dev_data)
        full_results = self.full_finetuner.evaluate(test_data)
        
        # LoRA fine-tuning
        print("\n--- LoRA Fine-tuning ---")
        lora_trainer = self.lora_finetuner.train(train_data, dev_data)
        lora_results = self.lora_finetuner.evaluate(test_data)
        
        # Compare results
        print("\n=== Training Results Comparison ===")
        print(f"Full Fine-tuning WER: {full_results.get('wer', 'N/A')}")
        print(f"LoRA Fine-tuning WER: {lora_results.get('wer', 'N/A')}")
        
        return {
            'full_trainer': full_trainer,
            'lora_trainer': lora_trainer,
            'full_results': full_results,
            'lora_results': lora_results
        }

if __name__ == '__main__':
    # Initialize configuration
    config = WhisperFinetuningConfig()
    
    # Create complete training system
    training_system = CompleteWhisperTrainingSystem(config)
    
    # Run full training
    print("Starting full fine-tuning...")
    full_trainer, full_results = training_system.run_full_training()
    print(f"Full training completed with WER: {full_results.get('wer', 'N/A')}")
    
    # Run LoRA training
    print("\nStarting LoRA fine-tuning...")
    lora_trainer, lora_results = training_system.run_lora_training()
    print(f"LoRA training completed with WER: {lora_results.get('wer', 'N/A')}")
    
    # Final comparison
    print("\n=== Final Results ===")
    print(f"Full Fine-tuning WER: {full_results.get('wer', 'N/A')}")
    print(f"LoRA Fine-tuning WER: {lora_results.get('wer', 'N/A')}")
    
    print("\nTraining completed successfully!")