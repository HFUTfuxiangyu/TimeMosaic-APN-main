"""
Adaptive Patch Mean Decoupling (APMD) 模块

该模块是 Patch Mean Decoupling (PMD) 的升级版，专门为 TimeMosaic 模型设计。
TimeMosaic 将时间序列切分为长度不一的非均匀 Patch，APMD 能够适应这种非均匀性，
通过在局部 Patch 维度上进行均值解耦，分离形态（Shape）和趋势（Trend）信息。

作者：TimeMosaic 项目
日期：2026
"""

import torch
import torch.nn as nn


class AdaptivePatchMeanDecoupling(nn.Module):
    """
    自适应 Patch 均值解耦模块

    该模块用于在非均匀 Patch 维度上进行均值解耦，支持任意长度的 Patch。
    通过在局部片段维度计算均值并去除，模型可以专注于学习纯形态特征，
    同时保留趋势信息用于后续还原。

    核心思想：
        - Normalize：计算局部 Patch 的均值并去除，得到纯形态张量
        - Denormalize：将预测的趋势加回，完成最终预测的还原

    适用场景：
        - TimeMosaic 等使用非均匀 Patch 的模型
        - 需要分离形态和趋势的时间序列预测任务
    """

    def __init__(self):
        """
        初始化 APMD 模块

        该模块不需要任何参数，因为均值计算是基于输入张量动态进行的。
        """
        super(AdaptivePatchMeanDecoupling, self).__init__()

    def normalize(self, x):
        """
        对输入 Patch 进行均值归一化（去均值操作）

        该方法在 Patch 的最后一个维度（通常是 Patch_Length）上计算均值，
        然后从原始张量中减去该均值，得到去均值后的纯形态张量。

        参数:
            x (torch.Tensor): 输入张量，形状为 [Batch, Variates, Patch_Length]
                             表示切分好的单个 Patch 数据

        返回:
            tuple: (shape_tensor, means)
                - shape_tensor (torch.Tensor): 去均值后的纯形态张量，形状与 x 相同
                - means (torch.Tensor): 计算出的均值，形状为 [Batch, Variates, 1]
                                         使用 keepdim=True 保证后续广播机制的正确性

        示例:
            >>> apmd = AdaptivePatchMeanDecoupling()
            >>> x = torch.randn(32, 7, 16)  # [Batch=32, Variates=7, Patch_Length=16]
            >>> shape_tensor, means = apmd.normalize(x)
            >>> print(shape_tensor.shape)  # torch.Size([32, 7, 16])
            >>> print(means.shape)         # torch.Size([32, 7, 1])
        """
        # 在最后一个维度（Patch_Length）上计算均值
        # keepdim=True 确保均值张量的形状为 [Batch, Variates, 1]
        # 这样后续通过广播机制可以正确地减去均值
        means = x.mean(dim=-1, keepdim=True)

        # 去均值操作：从原始 Patch 中减去均值
        # 得到的 shape_tensor 只包含局部形态特征，去除了整体偏移（趋势）
        shape_tensor = x - means

        return shape_tensor, means

    def denormalize(self, x, means):
        """
        对去均值后的形态张量进行趋势还原（加均值操作）

        该方法将之前计算并预测的均值加回到形态张量上，
        完成从形态空间到原始空间的转换。

        参数:
            x (torch.Tensor): 预测的形态张量，形状为 [Batch, Variates, Patch_Length]
                             通常是由模型在形态空间进行预测得到的结果
            means (torch.Tensor): 预测的均值，形状为 [Batch, Variates, 1]
                                 可以是原始计算的均值或模型预测的均值

        返回:
            torch.Tensor: 还原后的张量，形状为 [Batch, Variates, Patch_Length]
                         包含完整的形态和趋势信息

        注意:
            - means 必须使用 keepdim=True 计算，保证形状为 [Batch, Variates, 1]
            - 广播机制会自动将均值加到 Patch 的所有时间步上
            - 该操作是 normalize 的逆操作，但不完全对称（因为 means 可能被模型修改）

        示例:
            >>> apmd = AdaptivePatchMeanDecoupling()
            >>> shape_tensor = torch.randn(32, 7, 16)
            >>> means = torch.randn(32, 7, 1)
            >>> restored = apmd.denormalize(shape_tensor, means)
            >>> print(restored.shape)  # torch.Size([32, 7, 16])
        """
        # 将预测的均值加回到形态张量上
        # 广播机制自动将 [Batch, Variates, 1] 扩展到 [Batch, Variates, Patch_Length]
        # 避免使用 clone() 以节省显存，直接进行原地运算
        restored = x + means

        return restored

    def forward(self, x, mode='normalize', means=None):
        """
        APMD 的前向传播接口

        提供统一的接口支持 normalize 和 denormalize 操作，
        方便在模型的前向传播中调用。

        参数:
            x (torch.Tensor): 输入张量
            mode (str): 操作模式，'normalize' 或 'denormalize'，默认为 'normalize'
            means (torch.Tensor, optional): denormalize 模式下需要提供的均值张量

        返回:
            根据模式返回相应的结果：
            - 'normalize': (shape_tensor, means)
            - 'denormalize': restored tensor
        """
        if mode == 'normalize':
            return self.normalize(x)
        elif mode == 'denormalize':
            if means is None:
                raise ValueError("denormalize 模式需要提供 means 参数")
            return self.denormalize(x, means)
        else:
            raise ValueError(f"未知的模式: {mode}，必须是 'normalize' 或 'denormalize'")


# 为了保持向后兼容性，提供别名
APMD = AdaptivePatchMeanDecoupling
