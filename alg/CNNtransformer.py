import torch.nn as nn


class CNNTransformerModel(nn.Module):
    def __init__(self, num_classes,input_channels,input_height, cnn_out_channels=64, kernel_size=3, 
                 num_heads=8, num_layers=4, hidden_dim=256, dropout=0.1):
        super(CNNTransformerModel, self).__init__()
        
        # CNN层：提取局部特征
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=input_channels, out_channels=cnn_out_channels, kernel_size=kernel_size, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(in_channels=cnn_out_channels, out_channels=cnn_out_channels, kernel_size=kernel_size, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )
        
        # Transformer的输入维度：根据CNN输出计算
        self.transformer_input_dim = cnn_out_channels
        
        # Transformer Encoder
        self.embedding = nn.Linear(self.transformer_input_dim, hidden_dim)
        self.transformer_encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dropout=dropout,batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            self.transformer_encoder_layer, num_layers=num_layers
        )
        
        # 分类层
        self.fc = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x):
        # 输入 x 的形状: [batch_size, seq_len, input_dim]
        x = x.squeeze(1)
        # CNN 层：改变形状为 [batch_size, input_dim, seq_len]，适配 1D 卷积
        x = x.permute(0, 2, 1)  # [batch_size, input_dim, seq_len]
        x = self.cnn(x)         # [batch_size, cnn_out_channels, new_seq_len]
        x = x.permute(0, 2, 1)  # [batch_size, new_seq_len, cnn_out_channels]
        
        # Transformer 层
        x = self.embedding(x)   # [batch_size, new_seq_len, hidden_dim]
        x = x.permute(1, 0, 2)  # [new_seq_len, batch_size, hidden_dim]
        x = self.transformer_encoder(x)
        
        # 使用最后一个时间步的输出进行分类
        x = x[-1, :, :]         # [batch_size, hidden_dim]
        
        # 分类层
        out = self.fc(x)        # [batch_size, num_classes]
        return out
