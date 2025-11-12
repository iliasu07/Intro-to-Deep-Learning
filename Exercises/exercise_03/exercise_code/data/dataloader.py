"""Definition of Dataloader"""

import numpy as np


class DataLoader:
    """
    Dataloader Class
    Defines an iterable batch-sampler over a given dataset
    """
    def __init__(self, dataset, batch_size=1, shuffle=False, drop_last=False):
        """
        :param dataset: dataset from which to load the data
        :param batch_size: how many samples per batch to load
        :param shuffle: set to True to have the data reshuffled at every epoch
        :param drop_last: set to True to drop the last incomplete batch,
            if the dataset size is not divisible by the batch size.
            If False and the size of dataset is not divisible by the batch
            size, then the last batch will be smaller.
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __iter__(self):
        ########################################################################
        # TODO:                                                                #
        # Define an iterable function that samples batches from the dataset.   #
        # Each batch should be a dict containing numpy arrays of length        #
        # batch_size (except for the last batch if drop_last=True)             #
        # Hints:                                                               #
        #   - np.random.permutation(n) can be used to get a list of all        #
        #     numbers from 0 to n-1 in a random order                          #
        #   - To load data efficiently, you should try to load only those      #
        #     samples from the dataset that are needed for the current batch.  #
        #     An easy way to do this is to build a generator with the yield    #
        #     keyword, see https://wiki.python.org/moin/Generators             #
        #   - Have a look at the "DataLoader" notebook first. This function is #
        #     supposed to combine the functions:                               #
        #       - combine_batch_dicts                                          #
        #       - batch_to_numpy                                               #
        #       - build_batch_iterator                                         #
        #     in section 1 of the notebook.                                    #
        ########################################################################
        from collections import defaultdict

        # 1. Create indices
        if self.shuffle:
            indices = np.random.permutation(len(self.dataset))
        else:
            indices = range(len(self.dataset))

        # 2. Batch the indices
        batch_indices = []
        for idx in indices:
            batch_indices.append(idx)
            if len(batch_indices) == self.batch_size:
                # 3. Load data for this batch of indices
                batch = [self.dataset[i] for i in batch_indices]

                # 4. Combine individual dicts into batch dict
                combined_batch = defaultdict(list)
                for data_dict in batch:
                    for key, value in data_dict.items():
                        combined_batch[key].append(value)

                # 5. Convert lists to numpy arrays (AFTER building complete lists)
                numpy_batch = {}
                for key, values in combined_batch.items():
                    numpy_batch[key] = np.array(values)

                yield numpy_batch
                batch_indices = []  #

        # 6. Handle last batch if not drop_last
        if batch_indices and not self.drop_last:
            batch = [self.dataset[i] for i in batch_indices]
            combined_batch = defaultdict(list)
            for data_dict in batch:
                for key, value in data_dict.items():
                    combined_batch[key].append(value)

            numpy_batch = {}
            for key, values in combined_batch.items():
                numpy_batch[key] = np.array(values)

            yield numpy_batch
        
       

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################

    def __len__(self):
        length = None
        ########################################################################
        # TODO:                                                                #
        # Return the length of the dataloader                                  #
        # Hint: this is the number of batches you can sample from the dataset. #
        # Don't forget to check for drop last (self.drop_last)!                #
        ########################################################################

        if self.drop_last:
            length = len(self.dataset) // self.batch_size 
        else:
            full_batch = len(self.dataset) // self.batch_size
            remainder = len(self.dataset) % self.batch_size
            length = full_batch + (1 if remainder > 0 else 0)

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################
        return length
