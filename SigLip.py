import torch
import torch.nn as nn


class SigLipConfig(nn.Module):
    def __init__(self, hidden_size=768, intermediate_size=3072, num_hidden_layers=12, num_attn_heads = 12, num_channels=3,img_size = 224,patch_size=16,layer_norm_eps=1e-6,attn_dropout=0.0,num_image_tokens: int=None, **kwargs):
        
        super().__init__()
        self.hidden_size = hidden_size # Size of hidden layers
        self.intermediate_size = intermediate_size # Size of linear layers in ffns
        self.num_hidden_layers = num_hidden_layers # Number of hidden layers in ViT
        self.num_attn_heads = num_attn_heads # number of attention heads in each attention layer
        self.num_channels = num_channels # number of channels in image(RGB = 3)
        self.img_size = img_size # Size of input image
        self.patch_size = patch_size # size of each patch(each part of image)
        self.layer_norm_eps = layer_norm_eps 
        self.attn_dropout = attn_dropout
        self.num_image_tokens = num_image_tokens # number of output embeddings from ViT
        
        self.vision_transformer = SigLipVisionTransformer(self)
    
class ViTEmbeddings(nn.Module):
    def __init__(self,config:SigLipConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_channels = config.num_channels
        self.img_size = config.img_size
        self.patch_size = config.patch_size
        
        # Use convolution layers to create the patch embeddings where the kernal size and stride will be patch_size.
        self.patch_embedding = nn.Conv2d(in_channels=self.num_channels, out_channels = self.embed_dim,kernel_size = self.patch_size,stride=self.patch_size, padding="valid")
        
        self.num_patches = (self.img_size//self.patch_size) ** 2 # we need to square since image is 2d.
        
        self.positional_embeddings = nn.Embedding(self.num_patches, self.embed_dim) # learned positional embeddings for each patch, we can store it in a nn.Embedding layer.
        
        self.register_buffer("position_ids", torch.arange(self.num_patches).expand((1, -1))) # create position ids for each patch and register it as a buffer so it will be saved with the model but not trained.
        
    def forward(self,image):
        bs, channels, height, width = image.shape
        
        #apply patch embeddings to image:
        patch_embeddings = self.patch_embedding(image) # (batch_size, embed_dim, num_patches, num_patches)
        
        #flatten patch embeddings to (batch_size, embed_dim,num_patches)
        patch_embeddings = patch_embeddings.flatten(2)
        
        # reshape to get (batch_size, num_patches, embed_dim), so we can add with positional embeddings
        patch_embeddings=patch_embeddings.transpose(1,2)
        #add embeddings
        embeddings = patch_embeddings + self.positional_embeddings(self.position_ids)
        return embeddings
        
        
class SingleViTLayer(nn.Module):
        def __init__(self,config:SigLipConfig):
            self.config = config
            self.attn = MultiHeadAttentionLayer(config)
            self.embed_dim = config.hidden_size
            self.layernorm1 = nn.LayerNorm(self.embed_dim,eps=config.layer_norm_eps)
            self.mlp = MLP(config)
            self.layernorm2 = nn.LayerNorm(self.embed_dim,eps=config.layer_norm_eps)
        def forward(self, embedding):
            original_embedding = embedding
            normalized_embedding = self.layernorm1(original_embedding)
            attention_rep, _= self.attn(normalized_embedding)
            # calculate skip connection
            firstpart = attention_rep + original_embedding
            normalized_rep = self.layernorm2(firstpart)
            mlprep = self.mlp(normalized_rep)
            secondpart = normalized_rep + mlprep
            return secondpart
        
class ViTlayers(nn.Module):
    def __init__(self, config: SigLipConfig):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([SingleViTLayer(config) for i in range(config.num_hidden_layers)])
    def forward(self, input_embeds):
        hidden_rep = input_embeds
        for layer in self.layers:
            hidden_rep = layer(hidden_rep)
        return hidden_rep
              

class MLP(nn.Module):
    def __init__(self, config: SigLipConfig):
        self.config = config
        self.linear1 = nn.Linear(config.hidden_size,config.intermediate_size)
        self.linear2 = nn.Linear(config.intermediate_size, config.hidden_size)
    def forward(self, firstpart):
        hidden_rep = self.linear1(firstpart)
        hidden_activate = nn.functional.gelu(hidden_rep, approximate="tanh")
        final_rep = self.linear2(hidden_activate)
        return final_rep
    
class MultiHeadAttentionLayer(nn.Module):
    def __init__(self,config:SigLipConfig):
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attn_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.attndenominator = self.head_dim**-0.5
        self.dropout = config.attn_dropout
        
        self.k = nn.Linear(self.embed_dim, self.embed_dim)
        self.q = nn.Linear(self.embed_dim, self.embed_dim)
        self.v = nn.Linear(self.embed_dim, self.embed_dim)
        self.output = nn.Linear(self.embed_dim, self.embed_dim)
        
    def forward(self, hidden_rep):
        bs, seq_len, embed_dim = hidden_rep
        #(batch_size, num_patches, embed_dim) -> (batch_size, num_patches, embed_dim)
        key_matrix = self.k(hidden_rep)
        query_matrix = self.q(hidden_rep)
        value_matrix = self.v(hidden_rep)
        
        
        #reshape these matrices to add a head dimension -> (batch_size, num_heads, num_patches, embed_dim)
        query_tensor = query_matrix.view(bs,seq_len,self.num_heads, self.head_dim).transpose(1,2)
        key_tensor = key_matrix.view(bs,seq_len,self.num_heads, self.head_dim).transpose(1,2)
        value_tensor = value_matrix.view(bs,seq_len,self.num_heads, self.head_dim).transpose(1,2)
        
        #(batch_size, num_heads, num_patches, num_patches)
        attn_weights = (torch.matmul(query_tensor, key_tensor.transpose(2,3)) ( self.attndenominator))
        #apply softmax
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_matrix.dtype)
        
        #multiply the value tensor now
        attn_output = torch.matmul(attn_weights, value_tensor).transpose(1,2).contiguous()
        
        # (batch_size, num_patches, num_heads, head_dim) -> (batch_size, num_patches, embed_dim)
        attn_output = attn_output.reshape(bs, seq_len, self.embed_dim)
        
        attn_output = self.output(attn_output)
        
        return attn_output, attn_weights
        
        
        
        
        
        
        
        



class SigLipVisionTransformer(nn.Module):
    def __init__(self, config:SigLipConfig):
        super().__init__()
        self.config = config
        embed_dim =config.hidden_size
        
        self.embeddings = ViTEmbeddings(config)# vision embeddings
        self.vit = ViTlayers(config)# list of layers in the ViT
        self.layernorm = nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)
        
    def forward(self,image):
        # image: (batch_size, num_channels, img_size, img_size) -> (batch_size,num_patches, embed_dim)
        embedding_output = self.embeddings(image)
        encoder_output = self.vit(embedding_output)
        postlayernorm_output = self.layernorm(encoder_output)
        return postlayernorm_output
        
class SigLipVisionModel(nn.Module):
    def __init__(self, config:SigLipConfig):
        super().__init__()
        self.config = config
        self.vision_model = SigLipVisionTransformer(config)
        
        
         
        
    
        