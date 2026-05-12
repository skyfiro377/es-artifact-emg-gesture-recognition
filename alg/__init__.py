from .CNN import CNN1D,CNN2D
from .CNNLSTM import CNNLSTM
from .LSTM import LSTM
from .MLP import MLP
from .CNNtransformer import CNNTransformerModel
from .CNN4M import *
from .transformerfix import TransformerModelfix
model_dict = {
    'CNN1D': CNN1D,
    'CNN2D': CNN2D,
    'CNNLSTM': CNNLSTM,
    'LSTM': LSTM,
    'MLP':MLP,
    'CNNTransformer':CNNTransformerModel,
    'CNN4M':CNN4M,
    'Transformer':TransformerModelfix,
}