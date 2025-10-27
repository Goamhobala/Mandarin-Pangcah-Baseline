from fairseq.models.transformer import TransformerModel, base_architecture, TransformerConfig
from fairseq.models import register_model, register_model_architecture

@register_model_architecture("transformer", "zheng_baseline")
def zheng_baseline_architecture(args):
     # Encoder/Decoder layers
    args.encoder_layers = getattr(args, 'encoder_layers', 6)
    args.decoder_layers = getattr(args, 'decoder_layers', 6)
    
    # Attention heads
    args.encoder_attention_heads = getattr(args, 'encoder_attention_heads', 4)
    args.decoder_attention_heads = getattr(args, 'decoder_attention_heads', 4)
    
    # Hidden dimension
    args.encoder_embed_dim = getattr(args, 'encoder_embed_dim', 512)
    args.decoder_embed_dim = getattr(args, 'decoder_embed_dim', 512)
    
    # Feedforward size
    args.encoder_ffn_embed_dim = getattr(args, 'encoder_ffn_embed_dim', 1024)
    args.decoder_ffn_embed_dim = getattr(args, 'decoder_ffn_embed_dim', 1024)
    
    # Dropout
    args.dropout = getattr(args, 'dropout', 0.3)
    args.attention_dropout = getattr(args, 'attention_dropout', 0.3)
    args.activation_dropout = getattr(args, 'activation_dropout', 0.3)
    base_architecture(args)

