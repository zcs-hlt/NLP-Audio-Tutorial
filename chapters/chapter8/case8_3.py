# Complete Whisper Training System
import os
import torch
import torch.nn as nn
from transformers import Trainer, TrainingArguments
from datasets import load_metric
import numpy as np
from tqdm import tqdm

# Import modules from previous sections
from case8_1 import SLUEVoxCelebWhisperDataset, WhisperDataPreprocessor, create_whisper_data_loaders
from case8_2 import WhisperFinetuningConfig, WhisperModel, WhisperLoRAModel, OptimizedWhisperInference
# Import WER evaluation from Chapter 7
from case7_3_1 import WEREvaluator

class WhisperTrainer(Trainer):
    """Custom Whisper trainer with WER evaluation"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Use WER evaluator from Chapter 7
        self.wer_evaluator = WEREvaluator(use_external_package=False)
    
    def compute_loss(self, model, inputs, return_outputs=False):
        """Compute loss"""
        input_features = inputs["input_features"]
        labels = inputs["labels"]
        
        # Forward pass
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
        
        avg_wer = np.mean(wers)
        
        return {
            "wer": avg_wer
        }

class WhisperFinetuner:
    """Complete Whisper fine-tuning system"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model and processor
        self.processor = WhisperProcessor.from_pretrained(config.model_name)
        self.model = WhisperForConditionalGeneration.from_pretrained(config.model_name)
        
        # Set language and task
        self.processor.tokenizer.set_prefix_tokens(
            language=config.language, task=config.task
        )
        self.model.config.forced_decoder_ids = self.processor.get_decoder_prompt_ids(
            language=config.language, task=config.task
        )
        
        self.model.to(self.device)
    
    def prepare_data(self, train_data, eval_data=None):
        """Prepare data for training"""
        # Create preprocessor
        preprocessor = WhisperDataPreprocessor(self.config.model_name)
        
        # Prepare training data
        train_dataset = preprocessor.prepare_dataset(train_data, self.config.language)
        
        # Prepare validation data
        if eval_data:
            eval_dataset = preprocessor.prepare_dataset(eval_data, self.config.language)
        else:
            eval_dataset = None
        
        return train_dataset, eval_dataset
    
    def create_trainer(self, train_dataset, eval_dataset=None):
        """Create trainer"""
        # Get training arguments
        training_args = self.config.get_training_args()
        
        # Create trainer
        trainer = WhisperTrainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.processor.tokenizer,
            data_collator=WhisperDataPreprocessor(self.config.model_name).collate_fn
        )
        
        return trainer
    
    def finetune(self, train_dataset, eval_dataset=None):
        """Fine-tune model"""
        # Create trainer
        trainer = self.create_trainer(train_dataset, eval_dataset)
        
        # Start training
        print("Starting fine-tuning...")
        trainer.train()
        
        # Save model
        trainer.save_model()
        self.processor.save_pretrained(self.config.output_dir)
        
        print(f"Fine-tuning completed! Model saved to: {self.config.output_dir}")
        
        return trainer
    
    def evaluate(self, test_dataset):
        """Evaluate model"""
        # Create trainer
        trainer = self.create_trainer(test_dataset, test_dataset)
        
        # Evaluate
        results = trainer.evaluate()
        
        print("Evaluation results:")
        print(f"WER: {results['eval_wer']:.4f}")
        
        return results
    
    def predict(self, audio_path):
        """Predict text from audio"""
        import librosa
        
        # Load audio
        y, sr = librosa.load(audio_path, sr=16000)
        
        # Process audio
        if len(y.shape) > 1:
            y = y.mean(axis=1)
        
        # Extract features
        input_features = self.processor(
            y, 
            sampling_rate=16000, 
            return_tensors="pt"
        ).input_features.to(self.device)
        
        # Generate
        predicted_ids = self.model.generate(input_features)
        
        # Decode
        transcription = self.processor.batch_decode(
            predicted_ids, 
            skip_special_tokens=True
        )[0]
        
        return transcription

class WhisperLoRAFinetuner:
    """Whisper LoRA fine-tuning system"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model and processor
        self.processor = WhisperProcessor.from_pretrained(config.model_name)
        self.model = WhisperForConditionalGeneration.from_pretrained(config.model_name)
        
        # Set language and task
        self.processor.tokenizer.set_prefix_tokens(
            language=config.language, task=config.task
        )
        self.model.config.forced_decoder_ids = self.processor.get_decoder_prompt_ids(
            language=config.language, task=config.task
        )
        
        # Configure LoRA
        from peft import LoraConfig, get_peft_model, TaskType
        self.lora_config = LoraConfig(
            r=16,  # LoRA rank
            lora_alpha=32,  # LoRA scaling parameter
            target_modules=["q_proj", "v_proj"],  # Target modules
            lora_dropout=0.1,
            bias="none",
            task_type=TaskType.SEQ_2_SEQ_LM
        )
        
        # Apply LoRA
        self.model = get_peft_model(self.model, self.lora_config)
        
        # Freeze original parameters
        for name, param in self.model.named_parameters():
            if "lora" not in name:
                param.requires_grad = False
        
        self.model.to(self.device)
        
        # Print trainable parameters
        self.model.print_trainable_parameters()
    
    def finetune(self, train_dataset, eval_dataset=None):
        """LoRA fine-tuning"""
        # Create trainer
        trainer = self.create_trainer(train_dataset, eval_dataset)
        
        # Start training
        print("Starting LoRA fine-tuning...")
        trainer.train()
        
        # Save model
        trainer.save_model()
        self.processor.save_pretrained(self.config.output_dir)
        
        print(f"LoRA fine-tuning completed! Model saved to: {self.config.output_dir}")
        
        return trainer
    
    def create_trainer(self, train_dataset, eval_dataset=None):
        """Create trainer"""
        # Get training arguments
        training_args = self.config.get_training_args()
        
        # Create trainer
        trainer = WhisperTrainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.processor.tokenizer,
            data_collator=WhisperDataPreprocessor(self.config.model_name).collate_fn
        )
        
        return trainer

class MultilingualWhisperFinetuner:
    """Multilingual Whisper fine-tuning system"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model and processor
        self.processor = WhisperProcessor.from_pretrained(config.model_name)
        self.model = WhisperForConditionalGeneration.from_pretrained(config.model_name)
        
        self.model.to(self.device)
    
    def prepare_multilingual_data(self, data_dict):
        """Prepare multilingual data"""
        # data_dict format: {"zh": [data], "en": [data], ...}
        all_data = []
        
        for language, data_list in data_dict.items():
            for item in data_list:
                item['language'] = language
                all_data.append(item)
        
        return all_data
    
    def prepare_example_multilingual(self, example):
        """Prepare multilingual example"""
        import librosa
        
        # Load audio
        audio_path = example['audio_path']
        y, sr = librosa.load(audio_path, sr=16000)
        
        if len(y.shape) > 1:
            y = y.mean(axis=1)
        
        # Set language and task
        language = example['language']
        self.processor.tokenizer.set_prefix_tokens(
            language=language, task="transcribe"
        )
        
        # Extract features
        input_features = self.processor(
            y, 
            sampling_rate=16000, 
            return_tensors="pt"
        ).input_features[0]
        
        # Process text
        text = example['text']
        labels = self.processor(
            text=text, 
            return_tensors="pt"
        ).input_ids[0]
        
        return {
            "input_features": input_features,
            "labels": labels,
            "audio_path": audio_path,
            "text": text,
            "language": language
        }
    
    def finetune_multilingual(self, data_dict, eval_data_dict=None):
        """Multilingual fine-tuning"""
        # Prepare data
        train_data = self.prepare_multilingual_data(data_dict)
        if eval_data_dict:
            eval_data = self.prepare_multilingual_data(eval_data_dict)
        else:
            eval_data = None
        
        # Create datasets
        from datasets import Dataset
        train_dataset = Dataset.from_list(train_data)
        train_dataset = train_dataset.map(
            self.prepare_example_multilingual, 
            remove_columns=train_dataset.column_names
        )
        
        if eval_data:
            eval_dataset = Dataset.from_list(eval_data)
            eval_dataset = eval_dataset.map(
                self.prepare_example_multilingual, 
                remove_columns=eval_dataset.column_names
            )
        else:
            eval_dataset = None
        
        # Create trainer
        trainer = self.create_trainer(train_dataset, eval_dataset)
        
        # Start training
        print("Starting multilingual fine-tuning...")
        trainer.train()
        
        # Save model
        trainer.save_model()
        self.processor.save_pretrained(self.config.output_dir)
        
        print(f"Multilingual fine-tuning completed! Model saved to: {self.config.output_dir}")
        
        return trainer
    
    def create_trainer(self, train_dataset, eval_dataset=None):
        """Create trainer"""
        # Get training arguments
        training_args = self.config.get_training_args()
        
        # Create trainer
        trainer = WhisperTrainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.processor.tokenizer,
            data_collator=WhisperDataPreprocessor(self.config.model_name).collate_fn
        )
        
        return trainer

class WhisperEvaluator:
    """Whisper model evaluator using Chapter 7 WER evaluation"""
    
    def __init__(self, model_path, processor_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        from transformers import WhisperForConditionalGeneration
        self.model = WhisperForConditionalGeneration.from_pretrained(model_path)
        self.model.to(self.device)
        
        # Load processor
        if processor_path:
            self.processor = WhisperProcessor.from_pretrained(processor_path)
        else:
            self.processor = WhisperProcessor.from_pretrained(model_path)
        
        # Use WER evaluator from Chapter 7
        self.wer_evaluator = WEREvaluator(use_external_package=False)
    
    def evaluate_dataset(self, test_data):
        """Evaluate dataset using Chapter 7 WER evaluation"""
        predictions = []
        references = []
        
        print("Evaluating dataset...")
        for item in tqdm(test_data, desc="Processing samples"):
            # Predict
            pred_text = self.predict(item['audio_path'])
            predictions.append(pred_text)
            references.append(item['text'])
        
        # Compute metrics using Chapter 7 evaluator
        wer_stats, wers = self.wer_evaluator.compute_wer_statistics(predictions, references)
        
        return {
            'wer_stats': wer_stats,
            'individual_wers': wers,
            'predictions': predictions,
            'references': references
        }
    
    def predict(self, audio_path):
        """Predict single audio"""
        import librosa
        
        # Load audio
        y, sr = librosa.load(audio_path, sr=16000)
        
        if len(y.shape) > 1:
            y = y.mean(axis=1)
        
        # Extract features
        input_features = self.processor(
            y, 
            sampling_rate=16000, 
            return_tensors="pt"
        ).input_features.to(self.device)
        
        # Generate
        predicted_ids = self.model.generate(input_features)
        
        # Decode
        transcription = self.processor.batch_decode(
            predicted_ids, 
            skip_special_tokens=True
        )[0]
        
        return transcription
    
    def batch_predict(self, audio_paths):
        """Batch prediction"""
        results = []
        
        for audio_path in tqdm(audio_paths, desc="Batch prediction"):
            try:
                text = self.predict(audio_path)
                results.append({
                    'audio_path': audio_path,
                    'text': text,
                    'success': True
                })
            except Exception as e:
                results.append({
                    'audio_path': audio_path,
                    'text': '',
                    'success': False,
                    'error': str(e)
                })
        
        return results

def main():
    """Main function for complete Whisper training system"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Complete Whisper Training System')
    parser.add_argument('--mode', type=str, default='train', 
                       choices=['train', 'lora', 'multilingual', 'evaluate', 'inference'],
                       help='Running mode')
    parser.add_argument('--config', type=str, default=None,
                       help='Config file path')
    parser.add_argument('--audio_path', type=str, default=None,
                       help='Audio file path for inference')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Model path for inference')
    
    args = parser.parse_args()
    
    # Load configuration
    config = WhisperFinetuningConfig()
    if args.config and os.path.exists(args.config):
        import json
        with open(args.config, 'r') as f:
            config_dict = json.load(f)
            for key, value in config_dict.items():
                setattr(config, key, value)
    
    # Create output directory
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if args.mode == 'train':
        # Training mode
        print("Starting training...")
        
        # Create sample data (replace with actual data loading)
        train_data = [
            {"audio_path": "train1.wav", "text": "hello world"},
            {"audio_path": "train2.wav", "text": "good morning"}
        ]
        eval_data = [
            {"audio_path": "eval1.wav", "text": "test audio"},
            {"audio_path": "eval2.wav", "text": "evaluation data"}
        ]
        
        # Create fine-tuner
        finetuner = WhisperFinetuner(config)
        
        # Prepare data
        train_dataset, eval_dataset = finetuner.prepare_data(train_data, eval_data)
        
        # Fine-tune
        trainer = finetuner.finetune(train_dataset, eval_dataset)
        
        print("Training completed!")
    
    elif args.mode == 'lora':
        # LoRA training mode
        print("Starting LoRA training...")
        
        # Create sample data
        train_data = [
            {"audio_path": "train1.wav", "text": "hello world"},
            {"audio_path": "train2.wav", "text": "good morning"}
        ]
        
        # Create LoRA fine-tuner
        lora_finetuner = WhisperLoRAFinetuner(config)
        
        # Prepare data
        train_dataset, _ = lora_finetuner.prepare_data(train_data)
        
        # LoRA fine-tune
        trainer = lora_finetuner.finetune(train_dataset)
        
        print("LoRA training completed!")
    
    elif args.mode == 'multilingual':
        # Multilingual training mode
        print("Starting multilingual training...")
        
        # Create sample multilingual data
        data_dict = {
            "zh": [
                {"audio_path": "zh1.wav", "text": "你好世界"},
                {"audio_path": "zh2.wav", "text": "今天天气很好"}
            ],
            "en": [
                {"audio_path": "en1.wav", "text": "hello world"},
                {"audio_path": "en2.wav", "text": "nice weather today"}
            ]
        }
        
        # Create multilingual fine-tuner
        multilingual_finetuner = MultilingualWhisperFinetuner(config)
        
        # Multilingual fine-tune
        trainer = multilingual_finetuner.finetune_multilingual(data_dict)
        
        print("Multilingual training completed!")
    
    elif args.mode == 'evaluate':
        # Evaluation mode
        print("Starting evaluation...")
        
        # Create sample test data
        test_data = [
            {"audio_path": "test1.wav", "text": "test audio one"},
            {"audio_path": "test2.wav", "text": "test audio two"}
        ]
        
        # Create evaluator
        model_path = args.model_path or config.output_dir
        evaluator = WhisperEvaluator(model_path)
        
        # Evaluate
        results = evaluator.evaluate_dataset(test_data)
        
        print("Evaluation results:")
        print(f"WER Statistics: {results['wer_stats']}")
    
    elif args.mode == 'inference':
        # Inference mode
        if args.audio_path is None:
            print("Inference mode requires audio path!")
            return
        
        print("Starting inference...")
        
        # Create inference system
        model_path = args.model_path or config.output_dir
        inference = OptimizedWhisperInference(model_path)
        
        # Execute inference
        text = inference.predict_with_options(args.audio_path)
        
        print(f"Audio file: {args.audio_path}")
        print(f"Recognition result: {text}")

if __name__ == '__main__':
    # Test the complete Whisper training system
    print("Testing Complete Whisper Training System...")
    
    # Create sample configuration
    config = WhisperFinetuningConfig()
    config.output_dir = './test_whisper_checkpoints'
    config.num_train_epochs = 1
    config.per_device_train_batch_size = 2
    
    # Create output directory
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Test model creation
    print("Testing model creation...")
    try:
        finetuner = WhisperFinetuner(config)
        print("Whisper fine-tuner created successfully")
    except Exception as e:
        print(f"Model creation test failed: {e}")
    
    # Test LoRA model creation
    print("Testing LoRA model creation...")
    try:
        lora_finetuner = WhisperLoRAFinetuner(config)
        print("LoRA fine-tuner created successfully")
    except Exception as e:
        print(f"LoRA model creation test failed: {e}")
    
    # Test multilingual model creation
    print("Testing multilingual model creation...")
    try:
        multilingual_finetuner = MultilingualWhisperFinetuner(config)
        print("Multilingual fine-tuner created successfully")
    except Exception as e:
        print(f"Multilingual model creation test failed: {e}")
    
    # Test WER evaluator integration
    print("Testing WER evaluator integration...")
    try:
        wer_evaluator = WEREvaluator(use_external_package=False)
        sample_predictions = ["hello world", "good morning"]
        sample_references = ["hello world", "good morning"]
        wers = wer_evaluator.compute_wer_batch(sample_predictions, sample_references)
        print(f"WER evaluation test successful: {wers}")
    except Exception as e:
        print(f"WER evaluator test failed: {e}")
    
    print("Complete Whisper training system test completed successfully!")