import importlib
import numpy as np
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import copy

from libcity.data.list_dataset import ListDataset
from libcity.data.batch import Batch


def get_dataset(config):
    try:
        return getattr(importlib.import_module('libcity.data.dataset'),
                       config['dataset_class'])(config)
    except AttributeError:
        raise AttributeError('dataset_class is not found')


def generate_dataloader(train_data, eval_data, test_data, feature_name,
                        batch_size, num_workers, pad_item=None,
                        pad_max_len=None, shuffle=True,
                        pad_with_last_sample=False, distributed=False):
    def pad_with_last(data, size):
        """Repeat the final sample until the split is a whole number of batches.

        Kept as a list of (x, y) tuples rather than letting numpy stack them:
        x and y need not share a channel count (lag-anchor inputs add channels
        to x only), and stacking raises on the inhomogeneous shape.
        """
        num_padding = (size - (len(data) % size)) % size
        if num_padding == 0:
            return data
        return list(data) + [data[-1]] * num_padding

    if pad_with_last_sample:
        train_data = pad_with_last(train_data, batch_size)
        eval_data = pad_with_last(eval_data, batch_size)
        test_data = pad_with_last(test_data, batch_size)
    train_dataset = ListDataset(train_data)
    eval_dataset = ListDataset(eval_data)
    test_dataset = ListDataset(test_data)
    train_sampler = None
    eval_sampler = None
    if distributed:
        train_sampler = DistributedSampler(train_dataset)
        eval_sampler = DistributedSampler(eval_dataset)

    def collator(indices):
        batch = Batch(feature_name, pad_item, pad_max_len)
        for item in indices:
            batch.append(copy.deepcopy(item))
        batch.padding()
        return batch
    train_dataloader = DataLoader(dataset=train_dataset, batch_size=batch_size,
                                  num_workers=num_workers, collate_fn=collator,
                                  shuffle=shuffle and train_sampler is None, sampler=train_sampler)
    eval_dataloader = DataLoader(dataset=eval_dataset, batch_size=batch_size,
                                 num_workers=num_workers, collate_fn=collator,
                                 shuffle=shuffle and eval_sampler is None, sampler=eval_sampler)
    test_dataloader = DataLoader(dataset=test_dataset, batch_size=batch_size,
                                 num_workers=num_workers, collate_fn=collator,
                                 shuffle=False)
    return train_dataloader, eval_dataloader, test_dataloader
