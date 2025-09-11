# Whisper Model Implementation
import torch
import torch.nn as nn
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from peft import LoraConfig, get_peft_model, TaskType

class WhisperFinetuningConfig:
    """Whisper fine-tuning configuration"""
    
    def __init__(self):
        # Model configuration
        self.model_name = "openai/whisper-base"
        self.language = "zh"
        self.task = "transcribe"
        
        # Training configuration
        self.output_dir = "./whisper_finetuned"
        self.num_train_epochs = 3
        self.per_device_train_batch_size = 8
        self.per_device_eval_batch_size = 8
        self.gradient_accumulation_steps = 1
        self.learning_rate = 1e-5
        self.warmup_steps = 500
        self.max_steps = 4000
        self.fp16 = True
        self.evaluation_strategy = "steps"
        self.eval_steps = 1000
        self.save_steps = 1000
        self.logging_steps = 100
        self.save_total_limit = 3
        
        # Data configuration
        self.max_input_length = 30.0  # seconds
        self.max_label_length = 448
        
        # Optimizer configuration
        self.weight_decay = 0.01
        self.optim = "adamw_torch"
        self.lr_scheduler_type = "linear"
        
        # Other configuration
        self.remove_unused_columns = False
        self.group_by_length = True
        self.dataloader_pin_memory = False
    
    def get_training_args(self):
        """Get training arguments"""
        from transformers import TrainingArguments
        return TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=self.num_train_epochs,
            per_device_train_batch_size=self.per_device_train_batch_size,
            per_device_eval_batch_size=self.per_device_eval_batch_size,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            learning_rate=self.learning_rate,
            warmup_steps=self.warmup_steps,
            max_steps=self.max_steps,
            fp16=self.fp16,
            evaluation_strategy=self.evaluation_strategy,
            eval_steps=self.eval_steps,
            save_steps=self.save_steps,
            logging_steps=self.logging_steps,
            save_total_limit=self.save_total_limit,
            weight_decay=self.weight_decay,
            optim=self.optim,
            lr_scheduler_type=self.lr_scheduler_type,
            remove_unused_columns=self.remove_unused_columns,
            group_by_length=self.group_by_length,
            dataloader_pin_memory=self.dataloader_pin_memory,
            load_best_model_at_end=True,
            metric_for_best_model="wer",
            greater_is_better=False,
            push_to_hub=False,
            report_to=None
        )

class WhisperModel:
    """Whisper model wrapper"""
    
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
    
    def get_model_info(self):
        """Get model information"""
        info = {
            "model_name": self.config.model_name,
            "language": self.config.language,
            "task": self.config.task,
            "parameters": self.model.num_parameters(),
            "device": str(self.device)
        }
        return info
    
    def forward(self, input_features, labels=None):
        """Forward pass"""
        if labels is not None:
            outputs = self.model(input_features=input_features, labels=labels)
            return outputs
        else:
            outputs = self.model(input_features=input_features)
            return outputs
    
    def generate(self, input_features, **generation_kwargs):
        """Generate text from audio features"""
        with torch.no_grad():
            predicted_ids = self.model.generate(
                input_features, 
                **generation_kwargs
            )
        return predicted_ids
    
    def decode(self, predicted_ids, skip_special_tokens=True):
        """Decode predicted IDs to text"""
        transcription = self.processor.batch_decode(
            predicted_ids, 
            skip_special_tokens=skip_special_tokens
        )
        return transcription

class WhisperLoRAModel:
    """Whisper model with LoRA fine-tuning"""
    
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
    
    def get_model_info(self):
        """Get model information"""
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        
        info = {
            "model_name": self.config.model_name,
            "language": self.config.language,
            "task": self.config.task,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "trainable_ratio": trainable_params / total_params,
            "device": str(self.device)
        }
        return info
    
    def forward(self, input_features, labels=None):
        """Forward pass"""
        if labels is not None:
            outputs = self.model(input_features=input_features, labels=labels)
            return outputs
        else:
            outputs = self.model(input_features=input_features)
            return outputs
    
    def generate(self, input_features, **generation_kwargs):
        """Generate text from audio features"""
        with torch.no_grad():
            predicted_ids = self.model.generate(
                input_features, 
                **generation_kwargs
            )
        return predicted_ids
    
    def decode(self, predicted_ids, skip_special_tokens=True):
        """Decode predicted IDs to text"""
        transcription = self.processor.batch_decode(
            predicted_ids, 
            skip_special_tokens=skip_special_tokens
        )
        return transcription

class OptimizedWhisperInference:
    """Optimized Whisper inference model"""
    
    def __init__(self, model_path, processor_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.model = WhisperForConditionalGeneration.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        # Load processor
        if processor_path:
            self.processor = WhisperProcessor.from_pretrained(processor_path)
        else:
            self.processor = WhisperProcessor.from_pretrained(model_path)
        
        # Optimization settings
        self.model.config.use_cache = True
        self.model.config.forced_decoder_ids = None
    
    def predict_with_options(self, audio_path, **kwargs):
        """Prediction with options"""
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
        
        # Generation options
        generation_kwargs = {
            "max_length": kwargs.get("max_length", 448),
            "num_beams": kwargs.get("num_beams", 1),
            "do_sample": kwargs.get("do_sample", False),
            "temperature": kwargs.get("temperature", 1.0),
            "top_k": kwargs.get("top_k", 50),
            "top_p": kwargs.get("top_p", 1.0),
            "repetition_penalty": kwargs.get("repetition_penalty", 1.0),
            "length_penalty": kwargs.get("length_penalty", 1.0),
            "early_stopping": kwargs.get("early_stopping", True)
        }
        
        # Generate
        with torch.no_grad():
            predicted_ids = self.model.generate(
                input_features, 
                **generation_kwargs
            )
        
        # Decode
        transcription = self.processor.batch_decode(
            predicted_ids, 
            skip_special_tokens=True
        )[0]
        
        return transcription
    
    def predict_with_language(self, audio_path, language="zh"):
        """Prediction with specified language"""
        # Set language
        self.processor.tokenizer.set_prefix_tokens(
            language=language, task="transcribe"
        )
        self.model.config.forced_decoder_ids = self.processor.get_decoder_prompt_ids(
            language=language, task="transcribe"
        )
        
        return self.predict_with_options(audio_path)
    
    def predict_with_timestamps(self, audio_path):
        """Prediction with timestamps"""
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
        
        # Generate with timestamps
        with torch.no_grad():
            predicted_ids = self.model.generate(
                input_features,
                return_timestamps=True
            )
        
        # Decode
        transcription = self.processor.batch_decode(
            predicted_ids, 
            skip_special_tokens=True
        )[0]
        
        return transcription

if __name__ == '__main__':
    # Test Whisper model implementation
    print("Testing Whisper model implementation...")
    
    # Test configuration
    print("\n=== Testing Configuration ===")
    config = WhisperFinetuningConfig()
    print(f"Model name: {config.model_name}")
    print(f"Language: {config.language}")
    print(f"Task: {config.task}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Batch size: {config.per_device_train_batch_size}")
    
    # Test basic model
    print("\n=== Testing Basic Model ===")
    try:
        model = WhisperModel(config)
        model_info = model.get_model_info()
        print(f"Model info: {model_info}")
        
        # Test forward pass with dummy data
        dummy_input = torch.randn(1, 80, 3000)  # Standard Whisper input shape
        with torch.no_grad():
            outputs = model.forward(dummy_input)
            print(f"Forward pass output shape: {outputs.logits.shape}")
        
    except Exception as e:
        print(f"Basic model test failed: {e}")
    
    # Test LoRA model
    print("\n=== Testing LoRA Model ===")
    try:
        lora_model = WhisperLoRAModel(config)
        lora_info = lora_model.get_model_info()
        print(f"LoRA model info: {lora_info}")
        
        # Test forward pass with dummy data
        dummy_input = torch.randn(1, 80, 3000)
        with torch.no_grad():
            outputs = lora_model.forward(dummy_input)
            print(f"LoRA forward pass output shape: {outputs.logits.shape}")
        
    except Exception as e:
        print(f"LoRA model test failed: {e}")
    
    # Test generation
    print("\n=== Testing Generation ===")
    try:
        dummy_input = torch.randn(1, 80, 3000)
        with torch.no_grad():
            generated_ids = model.generate(dummy_input, max_length=50)
            print(f"Generated IDs shape: {generated_ids.shape}")
            
            # Decode
            transcription = model.decode(generated_ids)
            print(f"Generated text: {transcription}")
        
    except Exception as e:
        print(f"Generation test failed: {e}")
    
    print("\nWhisper model implementation test completed successfully!")