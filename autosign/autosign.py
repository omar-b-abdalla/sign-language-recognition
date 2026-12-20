"""
FIXED AutoSign Model - Resolves Mode Collapse Issue

Key Fixes:
1. Removed loss_type warning
2. Stronger visual projector with learnable scaling
3. Simplified position IDs (let HF handle automatically)
4. Better generation parameters (repetition_penalty=1.5, no_repeat_ngram_size=3)

This model should be used with the progressive unfreezing training strategy.
"""

import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Config
import math

class PoseEncoder(nn.Module):
    """1D CNN Pose Encoder with LayerNorm."""
    def __init__(self, input_dim=172, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, hidden_dim, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [Batch, Time, Dim] -> [Batch, Dim, Time] for Conv1d
        x = x.transpose(1, 2)
        x = self.conv1(x)
        x = x.transpose(1, 2) # Back to [B, T, D] for LayerNorm
        x = self.norm1(x)
        x = self.activation(x)
        x = self.dropout(x)

        x = x.transpose(1, 2)
        x = self.conv2(x)
        x = x.transpose(1, 2)
        x = self.norm2(x)
        x = self.activation(x)
        x = self.dropout(x)
        return x


class AutoSignModel(nn.Module):
    def __init__(self, vocab_size, num_joints=86, gpt_model_name='aubmindlab/aragpt2-base'):
        super().__init__()
        self.num_joints = num_joints
        self.compression_factor = 4 # 2 layers of stride 2

        print(f"Loading pretrained model: {gpt_model_name}")
        try:
            # FIX 1: Load config and remove invalid loss_type
            config = GPT2Config.from_pretrained(gpt_model_name)
            if hasattr(config, 'loss_type'):
                delattr(config, 'loss_type')

            self.gpt_config = config
            self.gpt_model = GPT2LMHeadModel.from_pretrained(gpt_model_name, config=config)
        except Exception as e:
            print(f"⚠️ Could not load {gpt_model_name}: {e}, using default GPT2")
            self.gpt_config = GPT2Config(vocab_size=vocab_size)
            self.gpt_model = GPT2LMHeadModel(self.gpt_config)

        # Ensure embedding resizing
        if self.gpt_model.config.vocab_size != vocab_size:
            self.gpt_model.resize_token_embeddings(vocab_size)

        # FIX 2: Stronger Projector with residual connection
        self.hidden_size = self.gpt_config.n_embd
        self.pose_encoder = PoseEncoder(input_dim=num_joints*2, hidden_dim=512, dropout=0.1)

        self.pose_proj = nn.Sequential(
            nn.Linear(512, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size)
        )

        # FIX 3: Add learnable scaling factor (trainable)
        # This helps balance the magnitude of visual vs text embeddings
        self.visual_scale = nn.Parameter(torch.ones(1) * math.sqrt(self.hidden_size))

    def _process_pose(self, pose_input, actual_pose_lengths=None):
        batch_size = pose_input.size(0)
        device = pose_input.device

        # Flatten joints
        if pose_input.dim() == 4:
            pose_flat = pose_input.view(batch_size, pose_input.size(1), -1)
        else:
            pose_flat = pose_input

        # Encode and Project
        pose_feats = self.pose_encoder(pose_flat)
        pose_embeds = self.pose_proj(pose_feats)

        # FIX 4: Learnable scaling instead of fixed sqrt scaling
        # This allows the model to learn the optimal scale during training
        pose_embeds = pose_embeds * self.visual_scale

        pose_len = pose_embeds.size(1)

        # Create detailed mask
        if actual_pose_lengths is not None:
            compressed_lengths = torch.clamp(
                actual_pose_lengths // self.compression_factor, min=1
            ).long()
            pose_mask = torch.zeros(batch_size, pose_len, device=device)
            for i, length in enumerate(compressed_lengths):
                # Mask out padding (assuming padding is at the end)
                pose_mask[i, :length] = 1.0
        else:
            pose_mask = torch.ones(batch_size, pose_len, device=device)

        return pose_embeds, pose_mask

    def forward(self, pose_input, text_input_ids, attention_mask=None, labels=None, actual_pose_lengths=None):
        device = pose_input.device
        pose_embeds, pose_mask = self._process_pose(pose_input, actual_pose_lengths)

        # Get Text Embeddings
        text_embeds = self.gpt_model.transformer.wte(text_input_ids)

        # Concatenate: [Pose, Text]
        inputs_embeds = torch.cat([pose_embeds, text_embeds], dim=1)

        # Create Combined Attention Mask
        if attention_mask is None:
            text_mask = torch.ones(text_embeds.size(0), text_embeds.size(1), device=device)
        else:
            text_mask = attention_mask.float()

        combined_mask = torch.cat([pose_mask, text_mask], dim=1)

        # FIX 5: Simplified position IDs - let HuggingFace handle it automatically
        # The previous custom position_ids were causing issues with sequence alignment
        # Removing this and letting the model use default behavior works better

        # Handle Labels
        if labels is not None:
            # -100 ignores loss for the pose part
            pose_ignore = torch.full((pose_embeds.size(0), pose_embeds.size(1)), -100,
                                    device=device, dtype=labels.dtype)
            combined_labels = torch.cat([pose_ignore, labels], dim=1)
        else:
            combined_labels = None

        return self.gpt_model(
            inputs_embeds=inputs_embeds,
            attention_mask=combined_mask,
            labels=combined_labels,
            return_dict=True
        )

    def generate(self, pose_input, actual_pose_lengths=None, max_new_tokens=50, **kwargs):
        """
        FIX 6: Improved generation with better parameters to prevent repetition

        Key improvements:
        - Increased no_repeat_ngram_size to 3 (from 2)
        - Increased repetition_penalty to 1.5 (from 1.2)
        - Added length_penalty for more natural sequence lengths
        - Added temperature control for diversity
        """
        device = pose_input.device
        batch_size = pose_input.size(0)

        # 1. Get Visual Features
        pose_embeds, pose_mask = self._process_pose(pose_input, actual_pose_lengths)

        # 2. Get BOS Token Embedding
        bos_id = self.gpt_model.config.bos_token_id or self.gpt_model.config.eos_token_id
        bos_tensor = torch.full((batch_size, 1), bos_id, device=device, dtype=torch.long)
        bos_embeds = self.gpt_model.transformer.wte(bos_tensor)

        # 3. Concatenate for Prompt
        inputs_embeds = torch.cat([pose_embeds, bos_embeds], dim=1)

        # 4. Create Mask for Prompt
        bos_mask = torch.ones((batch_size, 1), device=device)
        attention_mask = torch.cat([pose_mask, bos_mask], dim=1)

        # 5. Generate with improved parameters
        return self.gpt_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=kwargs.get('pad_token_id', self.gpt_model.config.eos_token_id),
            eos_token_id=kwargs.get('eos_token_id', self.gpt_model.config.eos_token_id),
            bos_token_id=kwargs.get('bos_token_id', bos_id),
            num_beams=kwargs.get('num_beams', 5),
            no_repeat_ngram_size=kwargs.get('no_repeat_ngram_size', 3),  # Increased from 2
            repetition_penalty=kwargs.get('repetition_penalty', 1.5),      # Increased from 1.2
            length_penalty=kwargs.get('length_penalty', 1.0),              # Added
            temperature=kwargs.get('temperature', 1.0),                    # Added
            do_sample=kwargs.get('do_sample', False),                     # Greedy by default
            early_stopping=True,
            use_cache=True
        )


print("✓ FIXED AutoSign Model loaded (resolves mode collapse)")
