from tinygrad import Tensor
from tinygrad.nn import Linear

class KeyQueryModel:
    def __init__(self, input_dim=1536, proj_dim=256, hidden_dim=512):
        # Query projection (KEEP SHALLOW)
        self.query_proj = Linear(input_dim, proj_dim, bias=False)

        # Key projection (DEEPER)
        self.key_fc1 = Linear(input_dim, hidden_dim)
        self.key_fc2 = Linear(hidden_dim, proj_dim)

    def parameters(self):
        """Return all trainable parameters for optimizer."""
        params = [self.query_proj.weight]
        params.append(self.key_fc1.weight)
        if self.key_fc1.bias is not None:
            params.append(self.key_fc1.bias)
        params.append(self.key_fc2.weight)
        if self.key_fc2.bias is not None:
            params.append(self.key_fc2.bias)
        return params

    def encode_query(self, x):
        q = self.query_proj(x)
        # L2 normalization: q / sqrt(sum(q^2))
        q_norm = (q.pow(2).sum(axis=-1, keepdim=True) + 1e-8).sqrt()
        q = q / q_norm
        return q

    def encode_key(self, x):
        k = self.key_fc1(x)
        k = k.relu()
        k = self.key_fc2(k)
        # L2 normalization: k / sqrt(sum(k^2))
        k_norm = (k.pow(2).sum(axis=-1, keepdim=True) + 1e-8).sqrt()
        k = k / k_norm
        return k

    def score(self, q, k):
        return (q * k).sum(axis=-1)
