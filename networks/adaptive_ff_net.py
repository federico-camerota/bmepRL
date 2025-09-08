import torch.nn as nn
import torch.nn.functional as F

from networks.ff_net import FFNet


class AdaptiveFFNet(FFNet):
    def __init__(self, in_features, out_features, device, layers=None):
        super().__init__(in_features, out_features, device, layers)
        self._eas_layer1 = nn.Linear(layers[-1], layers[-1], bias=True)
        self._eas_layer2 = nn.Linear(layers[-1], layers[-1], bias=True)
        self._eas_layer2.weight.data.fill_(0)
        self._eas_layer2.bias.data.fill_(0)

        self.to(self.device)

        for l_i in self.layers:
            l_i.requires_grad_(False)

    def forward(self, x):
        x = self.emb_layer(x)
        for l_i in self.layers:
            x = x.detach() + F.leaky_relu(l_i(x))

        x = x.detach() + self._eas_layer2(F.relu(self._eas_layer1(x)))
        x = self.out_layer(x)
        return x

    def last_layer(self):
        return self.layers[-1]

    def reset_eas(self):
        self._eas_layer1.reset_parameters()
        self._eas_layer2.weight.data.fill_(0)
        self._eas_layer2.bias.data.fill_(0)

    def eas_params(self):
        params = []
        params.extend(self._eas_layer1.parameters())
        params.extend(self._eas_layer2.parameters())
        return params
