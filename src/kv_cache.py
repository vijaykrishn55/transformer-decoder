import torch


class KVCache:
    """
    Stores Key and Value tensors during autoregressive generation.

    Expected tensor shape:

        [batch, kv_heads, sequence_length, head_dim]
    """

    def __init__(self):
        self.key_cache = None
        self.value_cache = None

    def update(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
    ):
        """
        Append new Key/Value states to the cache.

        Returns:
            Full accumulated key and value tensors.
        """

        if key.ndim != 4 or value.ndim != 4:
            raise ValueError(
                "Key and Value must have shape "
                "[B, H, T, D]."
            )

        if key.shape != value.shape:
            raise ValueError(
                "Key and Value must have the same shape."
            )

        if self.key_cache is None:
            self.key_cache = key
            self.value_cache = value

        else:
            if key.shape[0] != self.key_cache.shape[0]:
                raise ValueError(
                    "Batch size cannot change between "
                    "cache updates."
                )

            if key.shape[1] != self.key_cache.shape[1]:
                raise ValueError(
                    "Number of KV heads cannot change "
                    "between cache updates."
                )

            if key.shape[3] != self.key_cache.shape[3]:
                raise ValueError(
                    "Head dimension cannot change "
                    "between cache updates."
                )

            self.key_cache = torch.cat(
                [self.key_cache, key],
                dim=2,
            )

            self.value_cache = torch.cat(
                [self.value_cache, value],
                dim=2,
            )

        return self.key_cache, self.value_cache

    def get(self):
        """
        Return the current cache.
        """

        return self.key_cache, self.value_cache

    def clear(self):
        """
        Remove everything from the cache.
        """

        self.key_cache = None
        self.value_cache = None