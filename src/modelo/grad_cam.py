"""Grad-CAM sobre la última capa convolucional de la ResNet18."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, modelo, capa=None):
        self.modelo = modelo
        self.capa = capa if capa is not None else modelo.layer4[-1]
        self.activaciones = None
        self.gradientes = None
        self._hooks = [
            self.capa.register_forward_hook(self._guardar_activacion),
            self.capa.register_full_backward_hook(self._guardar_gradiente),
        ]

    def _guardar_activacion(self, _modulo, _entrada, salida):
        self.activaciones = salida

    def _guardar_gradiente(self, _modulo, _grad_entrada, grad_salida):
        self.gradientes = grad_salida[0]

    def __call__(self, entrada: torch.Tensor) -> np.ndarray:
        self.modelo.zero_grad(set_to_none=True)
        with torch.enable_grad():
            salida = self.modelo(entrada)
            salida[0, 0].backward()
        pesos = self.gradientes.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((pesos * self.activaciones).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=entrada.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy()

    def cerrar(self):
        for hook in self._hooks:
            hook.remove()
