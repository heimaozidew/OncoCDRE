import torch
from overrides import overrides

from allennlp.modules.matrix_attention.matrix_attention import MatrixAttention


@MatrixAttention.register("ele_multiply")
class ElementWiseMatrixAttention(MatrixAttention):

    def __init__(self) -> None:
        super(ElementWiseMatrixAttention, self).__init__()

    @overrides
    def forward(self, tensor_1: torch.Tensor, tensor_2: torch.Tensor) -> torch.Tensor:
        result = torch.einsum('iaj,ibj->ijab', [tensor_1, tensor_2])
        return result
