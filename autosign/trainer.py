"""
FIXED AutoSign Trainer - Progressive Unfreezing Strategy

CRITICAL FIX: This trainer implements progressive unfreezing to prevent mode collapse:
- Phase 1 (Epochs 0-4): Freeze GPT entirely, train visual encoder only
- Phase 2 (Epochs 5-14): Unfreeze last 2 GPT layers + visual encoder
- Phase 3 (Epochs 15+): Unfreeze last 4 GPT layers + visual encoder

This prevents the GPT decoder from ignoring visual features.
"""

import torch
import torch.nn as nn
from tqdm import tqdm
from jiwer import wer
import os

class AutoSignTrainer:
    def __init__(self, model, tokenizer, train_loader, dev_loader,
                 optimizer, scheduler, device, work_dir,
                 warmup_epochs=5, gradient_accumulation_steps=2):
        """
        Args:
            warmup_epochs: Number of epochs to freeze GPT and train visual encoder only (default: 5)
        """
        self.model = model
        self.tokenizer = tokenizer
        self.train_loader = train_loader
        self.dev_loader = dev_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.work_dir = work_dir
        self.warmup_epochs = warmup_epochs
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.current_epoch = 0
        os.makedirs(work_dir, exist_ok=True)

    def _setup_training_strategy(self, epoch):
        """
        FIX 8: PROGRESSIVE UNFREEZING STRATEGY

        This is the MAIN FIX for mode collapse. Previously, the entire GPT model
        was frozen permanently, which meant it could never learn to attend to
        the visual features. This progressive unfreezing strategy allows:

        1. Visual encoder to learn good pose representations first
        2. GPT layers to gradually learn to use those representations
        3. Prevents catastrophic forgetting of language knowledge
        """
        self.current_epoch = epoch

        if epoch < self.warmup_epochs:
            # Phase 1 (Epochs 0-4): Freeze GPT, train visual encoder only
            print(f"❄️  PHASE 1 (Warmup {epoch+1}/{self.warmup_epochs}): Freezing GPT, training visual encoder")
            for param in self.model.gpt_model.parameters():
                param.requires_grad = False
            for param in self.model.pose_encoder.parameters():
                param.requires_grad = True
            for param in self.model.pose_proj.parameters():
                param.requires_grad = True
            self.model.visual_scale.requires_grad = True

        elif epoch < self.warmup_epochs + 10:
            # Phase 2 (Epochs 5-14): Unfreeze last 2 GPT layers + visual encoder
            print(f"🔥 PHASE 2 (Fine-tune): Unfreezing last 2 GPT layers + visual encoder")
            for param in self.model.gpt_model.parameters():
                param.requires_grad = False

            # Unfreeze last 2 transformer blocks
            for param in self.model.gpt_model.transformer.h[-2:].parameters():
                param.requires_grad = True
            for param in self.model.gpt_model.lm_head.parameters():
                param.requires_grad = True

            # Keep visual layers trainable
            for param in self.model.pose_encoder.parameters():
                param.requires_grad = True
            for param in self.model.pose_proj.parameters():
                param.requires_grad = True
            self.model.visual_scale.requires_grad = True
        else:
            # Phase 3 (Epochs 15+): Unfreeze last 4 GPT layers
            print(f"🔥🔥 PHASE 3 (Full fine-tune): Unfreezing last 4 GPT layers + visual encoder")
            for param in self.model.gpt_model.parameters():
                param.requires_grad = False

            for param in self.model.gpt_model.transformer.h[-4:].parameters():
                param.requires_grad = True
            for param in self.model.gpt_model.lm_head.parameters():
                param.requires_grad = True

            for param in self.model.pose_encoder.parameters():
                param.requires_grad = True
            for param in self.model.pose_proj.parameters():
                param.requires_grad = True
            self.model.visual_scale.requires_grad = True

    def train_epoch(self, epoch):
        self._setup_training_strategy(epoch)
        self.model.train()
        total_loss = 0.0

        pbar = tqdm(self.train_loader, desc=f"Training E{epoch+1}")
        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(pbar):
            pose = batch['pose'].to(self.device)
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            actual_pose_lengths = batch['actual_pose_len'].to(self.device)

            # FIX 9: Improved label masking
            # Don't mask the BOS token - the model needs to learn to predict
            # the first real token given the BOS token and visual features
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100
            # REMOVED: labels[:, 0] = -100  (don't mask BOS token)

            outputs = self.model(
                pose_input=pose,
                text_input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                actual_pose_lengths=actual_pose_lengths
            )

            loss = outputs.loss / self.gradient_accumulation_steps
            loss.backward()

            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                if self.scheduler:
                    self.scheduler.step()
                self.optimizer.zero_grad()

            total_loss += loss.item() * self.gradient_accumulation_steps
            pbar.set_postfix({'loss': f'{loss.item() * self.gradient_accumulation_steps:.4f}'})

        return total_loss / len(self.train_loader)

    def evaluate(self, num_debug=5):
        self.model.eval()
        predictions, references = [], []

        print(f"\n🔍 Debugging Generation (First {num_debug} Samples):")

        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(self.dev_loader, desc="Evaluating")):
                pose = batch['pose'].to(self.device)
                glosses = batch['gloss']
                actual_pose_lengths = batch['actual_pose_len'].to(self.device)

                # FIX 10: Better generation parameters to prevent mode collapse
                generated_ids = self.model.generate(
                    pose_input=pose,
                    actual_pose_lengths=actual_pose_lengths,
                    max_new_tokens=50,              # Sufficient for most glosses
                    num_beams=5,                     # Beam search for better quality
                    no_repeat_ngram_size=3,         # Prevent "انا انا انا" loops
                    repetition_penalty=1.5,          # Strongly discourage repetition
                    length_penalty=1.0,              # Natural sequence lengths
                    early_stopping=True,             # Stop at EOS token
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    bos_token_id=self.tokenizer.bos_token_id
                )

                pred_texts = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

                if batch_idx == 0:
                    for j in range(min(num_debug, len(glosses))):
                        print(f"  GT:   {glosses[j]}")
                        print(f"  Pred: {pred_texts[j]}")
                        print("-" * 40)

                predictions.extend(pred_texts)
                references.extend(glosses)

        try:
            valid_pairs = [(r, p) for r, p in zip(references, predictions) if r.strip()]
            if not valid_pairs:
                wer_score = 100.0
            else:
                refs, preds = zip(*valid_pairs)
                preds = [p if p.strip() else " " for p in preds]
                wer_score = wer(list(refs), list(preds)) * 100
        except:
            wer_score = 100.0

        return wer_score, predictions, references

    def save_checkpoint(self, epoch, wer_score, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'wer': wer_score
        }
        torch.save(checkpoint, f"{self.work_dir}/checkpoint_epoch_{epoch}.pt")
        if is_best:
            torch.save(checkpoint, f"{self.work_dir}/best_model.pt")
            print(f"✓ Saved best model (WER: {wer_score:.2f}%)")


print("✓ FIXED AutoSign Trainer loaded (progressive unfreezing strategy)")
