import torch
from torch import nn
from typing import Optional, Tuple, List
from torch.nn import CrossEntropyLoss
import math
from SigLip import SigLipConfig, SigLipVisionModel

class KVCache():
    def __init__(self):
        self.key_cache = []
        self.value_cache = []
    def num_items(self):
        return self.key_cache[0].shape[-2]
    def update(self, key,value,layer_idx):
        if len(self.key_cache) <= layer_idx:
            self.key_cache.append(key)
            self.value_cache.append(value)
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value], dim=-2)

        return self.key_cache[layer_idx], self.value_cache[layer_idx]

class PaliGemmaConfig():
    def __init__(self, vision_config, text_config, ignore_index, image_token_index, vocab_size, projection_dim, hidden_size, pad_token_id, **kwargs):
        super().__init__()
        self.ignore_index = ignore_index
        self.image_token_index = image_token_index
        self.vocab_size = vocab_size
        self.projection_dim = projection_dim
        self.hidden_size = hidden_size
        self.vision_config = vision_config
        self.is_encoder_decoder = False
        self.pad_token_id = pad_token_id

        self.vision_config = SigLipConfig(**vision_config)
        self.text_config = text_config

        self.text_config = GemmaConfig(**text_config, pad_token_id=pad_token_id)
        self.vocab_size = self.text_config.vocab_size

        self.text_config.num_image_tokens = (self.vision_config.image_size // self.vision_config.patch_size) ** 2
        self.vision_config.projection_dim = projection_dim
        
class GemmaRMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeroes(dim))
        
    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+self.eps)
    def forward(self, x):
        output=self.norm(x.float())
        output=output*(1.0+self.weight.float())
        return output.type_as(x)

class GemmaDecoderLayer(nn.Module):
    def __init__(self, config,layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = GemmaAttention(config,layer_idx)
        self.mlp = GemmaMLP(config)
        self.inputnorm = GemmaRMSNorm(config.hidden_size,config.rms_norm_eps)
        self.postnorm = GemmaRMSNorm(config.hidden_size,config.rms_norm_eps)
    def forward(self, hidden_states, attn_mask,position_ids,kv_cache):
        residual = hidden_states
        # [Batch_Size, Seq_Len, Hidden_Size]
        hidden_states = self.inputnorm(hidden_states)

        # [Batch_Size, Seq_Len, Hidden_Size]
        hidden_states, _, = self.self_attn(hidden_states,attn_mask,position_ids,kv_cache)
        # [Batch_Size, Seq_Len, Hidden_Size]
        hidden_states = residual + hidden_states
        # [Batch_Size, Seq_Len, Hidden_Size]
        residual = hidden_states
        # [Batch_Size, Seq_Len, Hidden_Size]
        hidden_states = self.postnorm(hidden_states)
        # [Batch_Size, Seq_Len, Hidden_Size]
        hidden_states = self.mlp(hidden_states)
        # [Batch_Size, Seq_Len, Hidden_Size]
        hidden_states = residual + hidden_states

        return hidden_states
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class GemmaRotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embedding=2048, base=10000, device=None):
        super().__init__()
         
        self.dim = dim
        self.max_position_embeddings = max_position_embedding
        self.base = base
        
        inv_freq = 1.0/(self.base ** (torch.arange(0,self.dim,2,dtype=torch.float64).float()/self.dim))
        self.register_buffer("inv_freq",tensor=inv_freq, persistant=False)
        
    @torch.no_grad()
    def forward(self, x, position_ids, seq_len=None):
        # x: [bs, num_attention_heads, seq_len, head_size]
        self.inv_freq.to(x.device)
        # Copy the inv_freq tensor for batch in the sequence
        # inv_freq_expanded: [Batch_Size, Head_Dim // 2, 1]
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        # position_ids_expanded: [Batch_Size, 1, Seq_Len]
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            # Multiply each theta by the position (which is the argument of the sin and cos functions)
            # freqs: [Batch_Size, Head_Dim // 2, 1] @ [Batch_Size, 1, Seq_Len] --> [Batch_Size, Seq_Len, Head_Dim // 2]
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            # emb: [Batch_Size, Seq_Len, Head_Dim]
            emb = torch.cat((freqs, freqs), dim=-1)
            # cos, sin: [Batch_Size, Seq_Len, Head_Dim]
            cos = emb.cos()
            sin = emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

def rotate_half(x):
    # Build the [-x2, x1, -x4, x3, ...] tensor for the sin part of the positional encoding.
    x1 = x[..., : x.shape[-1] // 2] # Takes the first half of the last dimension
    x2 = x[..., x.shape[-1] // 2 :] # Takes the second half of the last dimension
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim) # Add the head dimension
    sin = sin.unsqueeze(unsqueeze_dim) # Add the head dimension
    # Apply the formula (34) of the Rotary Positional Encoding paper.
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

class GemmaAttention(nn.Module):

    def __init__(self, config: GemmaConfig, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)
        self.rotary_emb = GemmaRotaryEmbedding(self.head_dim,max_position_embeddings=self.max_position_embeddings,base=self.rope_theta)

    def forward(self,hidden_states, attn_mask, position_ids, kv_cache):
        batch_size, seq_len, embed_dim = hidden_states.size()
        
        
        query_matrix = self.q_proj(hidden_states)
        key_matrix = self.q_proj(hidden_states)
        val_matrix = self.q_proj(hidden_states)
        
        query_tensor = query_matrix.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1,2)
        key_tensor = key_matrix.view(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(1,2)
        value_tensor = val_matrix.view(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(1,2)
        
        #apply RoPE:
        cos, sin = self.rotary_emb(value_tensor, position_ids, seq_len=None)
        query_tensor, key_tensor = apply_rope(query_tensor, key_tensor, cos, sin)
        
        if kv_cache is not None:
            key_tensor, value_tensor = kv_cache.update(key_tensor, value_tensor, self.layer_idx)
            
        
        key_tensor = repeat_kv(key_tensor, self.num_key_value_groups)
        value_tensor = repeat_kv(value_tensor, self.num_key_value_groups)
        
        attn_weights = torch.matmul(query_tensor, key_tensor.transpose(2,3)) / math.sqrt(self.head_dim)
        
        attn_weights = attn_weights + attn_mask
        
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype = torch.float32).to(query_tensor.dtype)
        attn_weights = nn.functional.dropout(attn_weights, dim=-1, dtype = torch.float32).to(query_tensor.dtype)
        
        attn_output = torch.matmul(attn_weights,value_tensor)
        
        attn_output.transpose(1,2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, -1)
        return attn_output, attn_weights
       
class GemmaMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def forward(self, x):
        
        
        return self.down_proj(nn.functional.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))
class GemmaModel(nn.Module):
    
    def __init__(self, config: GemmaConfig):
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [GemmaDecoderLayer(config, idx) for idx in range(config.num_hidden_layers)]
        )
        self.norm = GemmaRMSNorm(config.hidden_size, eps = config.rms_norm_eps)
        
    def forward(self, attn_mask, position_ids, input_embeds, kv_cache):
        hidden = input_embeds
        normalizer = torch.tensor(self.config.hidden_size**0.5, dtype = hidden.dtype)
        
        for layer in self.layers:
            hidden = layer(hidden, attn_mask, position_ids, kv_cache)
            
        hidden = self.norm(hidden)
        return hidden
 
class GemmaForCausualLM(nn.Module):
    def __init__(self, config):
         super().__init__()
         self.config = config
         self.model = GemmaModel(config)
         self.vocab_size = config.vocab_size
         self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias = False)
         
    def get_input_embeddings(self):
        return self.model.embed_tokens
    def tie_weights(self):
        self.lm_head.weight = self.model.embed_tokens.weight
        
    def forward(self, attn_mask, positon_ids, text_embeddings,kv_cache):
        modelout = self.model(attn_mask=attn_mask, positon_ids=positon_ids, text_embeddings=text_embeddings, kv_cache=kv_cache)
        
        logits = self.lm_head(modelout)
        return {"logits": logits.float()}
            
 
        
class PaliGemmaMultiModalProjector(nn.Module):
    def __init__(self, config: PaliGemmaConfig):
        super().__init__()
        self.config = config
        self.mmp = nn.Linear(config.vision_config.hidden_size, config.projection_dim)
        
    def forward(self, vitrep):
        return self.mmp(vitrep)
        
        
class PaliGemmaForConditionalGeneration(nn.Module):
    def __init__(self, config: PaliGemmaConfig):
        super().__init__()
        self.config = config
        self.vision_model = SigLipVisionModel(config.vision_config)
        self.multimodal_projector = PaliGemmaMultiModalProjector(config)
        self.vocab_size = config.vocab_size
        
        language_model = GemmaForCausualLM(config.text_config)
        self.language_model = language_model
        
        self.pad_token_id = self.config.pad_token_id if self.config.pad_token_id is not None else -1
        
    def tie_weights(self):
        return self.language_model.tie_weights()
    
    def merge(projected_vision_features, text_embeddings, input_ids, attn_mask, kv_cache):
        
        batch_size, num_patches, embed_dim = projected_vision_features.shape
        batch_size, seq_len = input_ids.shape
        dtype, device = text_embeddings.dtype, text_embeddings.device
        
        scaled_vision_features = projected_vision_features / (self.config.hidden_size**0.5)
        
        #combines image and text embeddings and mask out padding
        final_embedding = torch.zeroes(batch_size, seq_len, embed_dim, dtype=dtype, device = device)


        final_embedding = torch.zeros(batch_size, seq_len, embed_dim, dtype=dtype, device=device)
        # Shape: [Batch_Size, Seq_Len]. True for text tokens
        text_mask = (input_ids != self.config.image_token_index) & (input_ids != self.pad_token_id)
        # Shape: [Batch_Size, Seq_Len]. True for image tokens
        image_mask = input_ids == self.config.image_token_index
        # Shape: [Batch_Size, Seq_Len]. True for padding tokens
        pad_mask = input_ids == self.pad_token_id
        
        #expand for batch size dimension:
        text_mask_expand = text_mask.unsqueeze(-1).expand(-1,-1,embed_dim)   
        image_mask_expand = image_mask.unsqueeze(-1).expand(-1,-1,embed_dim) 
        pad_mask_expand = pad_mask.unsqueeze(-1).expand(-1,-1,embed_dim) 
        
        # add text embeddings
        final_embedding = torch.where(text_mask_expand, text_embeddings, final_embedding)
        # insert image tokens
        final_embedding = final_embedding.masked_scatter(image_mask_expand,scaled_vision_features)
        #remove padding tokens
        final_embedding = torch.where(pad_mask_expand, torch.zeros_like(final_embedding), final_embedding)
            
        
        # attention mask:
        min_dtype = torch.finfo(dtype).min
        q_len = text_embeddings.shape[1]
        
        if kv_cache is None or kv_cache.num_items() == 0:
            # no masking:
            causal_mask = torch.full((batch_size, q_len, q_len), fill_value=0, dtype=dtype, device=device)
            
        else:
            assert q_len == 1
            kv_len = kv_cache.num_items()+q_len
            causal_mask = torch.full((batch_size, q_len, kv_len), fill_value=0, dtype=dtype, device=device)
            
        causal_mask = causal_mask.unsqueeze(1)

        if kv_cache is not None and kv_cache.num_items() > 0:
            position_ids = attn_mask.cumsum(-1)[:, -1]
            if position_ids.dim() == 1:
                position_ids = position_ids.unsqueeze(0)
        else:
            position_ids = (attn_mask.cumsum(-1)).masked_fill_((attn_mask == 0), 1).to(device)        
        
        return final_embedding, causal_mask, position_ids
    
    def forward(self, input_ids, image, attn_mask, kv_cache):
        
        # get text embeddings:
        text_embeddings = self.language_model.get_embeddings()(input_ids)
        
        # get vision features from vision encoder:
        vision_features = self.vision_model(image.to(text_embeddings.dtype))
        
        # pass through projector (batch_size, num_patches, embed_dim) -> (batch_size, num_patches, hidden_size):
        projected_vision_features = self.multimodal_projector(vision_features)
        
        # merge text features and image features:
        input_embeddings, attn_mask, position_ids = self.merge(projected_vision_features, text_embeddings, input_ids, attn_mask, kv_cache)
        
        # call Gemma LM:
        
        final_output = self.language_model(attn_mask = attn_mask, position_ids = position_ids, input_embeddings = input_embeddings, kv_cache = kv_cache)
        
        return final_output