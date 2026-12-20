"""
FIXED Training Loop - Updated Hyperparameters

This training loop should be used with the fixed model and trainer.
Copy this code into your notebook cell (Step 12).

Key Changes:
- WARMUP_EPOCHS = 5 (visual-only training)
- LEARNING_RATE = 5e-5 (lower for stability)
- PATIENCE = 15 (more patience for progressive unfreezing)
- Progressive unfreezing strategy implemented in trainer
"""

from transformers import get_linear_schedule_with_warmup
from utils.trainer import AutoSignTrainer
import torch

# FIX 11: Updated hyperparameters for better convergence
NUM_EPOCHS = 50
WARMUP_EPOCHS = 5          # Visual-only training for first 5 epochs
LEARNING_RATE = 5e-5       # Lower LR for better convergence (was 3e-4)
WEIGHT_DECAY = 0.01
PATIENCE = 15              # Increased patience (was 10)
GRADIENT_ACCUMULATION = 2
WORK_DIR = './work_dir/autosign_progressive'

# Create work directory
import os
os.makedirs(WORK_DIR, exist_ok=True)

# FIX 12: Optimizer for ALL trainable params
# The trainer will dynamically freeze/unfreeze layers during training
optimizer = torch.optim.AdamW(
    model.parameters(),  # Pass ALL params (trainer controls freezing)
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    betas=(0.9, 0.999)
)

# Learning rate scheduler
total_steps = (len(train_loader) // GRADIENT_ACCUMULATION) * NUM_EPOCHS
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(total_steps * 0.1),
    num_training_steps=total_steps
)

# Initialize trainer with warmup_epochs parameter
trainer = AutoSignTrainer(
    model=model,
    tokenizer=tokenizer,
    train_loader=train_loader,
    dev_loader=dev_loader,
    optimizer=optimizer,
    scheduler=scheduler,
    device=device,
    work_dir=WORK_DIR,
    warmup_epochs=WARMUP_EPOCHS,  # IMPORTANT: Controls progressive unfreezing
    gradient_accumulation_steps=GRADIENT_ACCUMULATION
)

print("="*60)
print("🚀 Starting AutoSign Training (PROGRESSIVE UNFREEZING)")
print("="*60)
print("   Strategy:")
print("   - Phase 1 (Epochs 0-4):   Freeze GPT, train visual encoder")
print("   - Phase 2 (Epochs 5-14):  Unfreeze last 2 GPT layers")
print("   - Phase 3 (Epochs 15+):   Unfreeze last 4 GPT layers")
print(f"\n   Learning Rate: {LEARNING_RATE}")
print(f"   Warmup Epochs: {WARMUP_EPOCHS}")
print(f"   Patience: {PATIENCE}")
print("="*60)

# Training loop
best_wer = float('inf')
best_epoch = 0
patience_counter = 0

for epoch in range(NUM_EPOCHS):
    print(f"\n{'='*60}")
    print(f"Epoch [{epoch + 1}/{NUM_EPOCHS}]")
    print('='*60)

    # Train for one epoch
    train_loss = trainer.train_epoch(epoch)

    # Evaluate on dev set
    dev_wer, predictions, references = trainer.evaluate()

    # Check if best model
    is_best = dev_wer < best_wer
    if is_best:
        best_wer = dev_wer
        best_epoch = epoch + 1
        patience_counter = 0
        trainer.save_checkpoint(epoch + 1, dev_wer, is_best=True)
    else:
        patience_counter += 1

    # Print epoch summary
    print(f"\n📊 Epoch {epoch+1} Summary:")
    print(f"   Train Loss: {train_loss:.4f}")
    print(f"   Dev WER:    {dev_wer:.2f}%")
    print(f"   Best WER:   {best_wer:.2f}% (Epoch {best_epoch})")
    print(f"   Patience:   {patience_counter}/{PATIENCE}")

    # Log to file
    with open(f"{WORK_DIR}/training_log.txt", 'a') as f:
        f.write(f"Epoch {epoch+1}: Loss={train_loss:.4f}, WER={dev_wer:.2f}%, Best={best_wer:.2f}%\n")

    # Early stopping
    if patience_counter >= PATIENCE:
        print(f"\n⚠️  Early stopping triggered at epoch {epoch + 1}")
        print(f"   No improvement for {PATIENCE} epochs")
        break

# Training complete
print(f"\n{'='*60}")
print(f"✅ TRAINING COMPLETE!")
print(f"{'='*60}")
print(f"   Best Dev WER:  {best_wer:.2f}% (Epoch {best_epoch})")
print(f"   Paper Target:  6.7% (Dev), 20.5% (Test)")
print(f"   Model saved:   {WORK_DIR}/best_model.pt")
print(f"{'='*60}")

# Expected behavior after fixes:
print("\n📈 Expected Behavior:")
print("   Epoch 1-5:    Model learns pose encoding (WER should vary, not stuck at 92%)")
print("   Epoch 6-15:   GPT learns to attend to visual features (WER < 50%)")
print("   Epoch 15+:    Full fine-tuning (WER should approach 10-20%)")
print("\n⚠️  If WER is still >80% after Epoch 10:")
print("   - Check pose data quality and normalization")
print("   - Verify annotation alignment")
print("   - Inspect training samples for data issues")
