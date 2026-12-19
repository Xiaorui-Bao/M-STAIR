from data_provider.data_loader import (
    TDBRAINLoader,
    RestingEEGLoader,
    DS007526Loader,
)
from data_provider.uea import collate_fn
from torch.utils.data import DataLoader

data_dict = {
    "TDBRAIN": TDBRAINLoader,  # dataset TDBRAIN
    "ds004584": RestingEEGLoader,  # resting-state EEG, PD/HC
    "ds007526": DS007526Loader,  # resting-state EEG, PD/HC
}


def data_provider(args, flag):
    Data = data_dict[args.data]

    if flag == "test":
        shuffle_flag = False
    else:
        shuffle_flag = True
    batch_size = args.batch_size
    drop_last = False
    data_set = Data(
            root_path=args.root_path,
            args=args,
            flag=flag,
        )

    data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
            collate_fn=lambda x: collate_fn(
                x, max_len=args.seq_len
            ),  # only called when yeilding batches
        )
    return data_set, data_loader
