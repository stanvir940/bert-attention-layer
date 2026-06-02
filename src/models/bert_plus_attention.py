from transformers import BertModel, BertTokenizer
import torch
import torch.nn as nn
from .attention_module import AdditiveAttention

class BERTPlusAttentionClassifier(nn.Module):
    def __init__(self, model_name="bert-base-multilingual-cased", num_classes=9):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        self.tokenizer = BertTokenizer.from_pretrained(model_name)

        hidden_dim = self.bert.config.hidden_size  # 768
        self.attention = AdditiveAttention(hidden_dim)

        # Fusion: sum of [CLS] and attention embedding
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, input_ids, attention_mask=None, labels=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        last_hidden = outputs.last_hidden_state  # [batch, seq_len, 768]
        cls_emb = outputs.pooler_output          # [batch, 768]

        # Additive attention over token embeddings
        attn_emb, attn_weights = self.attention(last_hidden, attention_mask)  # [batch, 768]

        # Fuse: simple sum
        fused = cls_emb + attn_emb

        logits = self.classifier(fused)  # [batch, num_classes]

        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
            return {"loss": loss, "logits": logits}
        else:
            return {"logits": logits}