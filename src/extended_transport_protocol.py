"""Official archive adapters for extending the multivariate panel."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pandas as pd
from gluonts.dataset.multivariate_grouper import MultivariateGrouper
from gluonts.dataset.repository import get_dataset
from gluonts.dataset.repository._gp_copula_2019 import datasets_info

from curve_clock import ROOT, SPEC, load_data
from unified_curve_forecast import DAYS


@dataclass(frozen=True)
class Protocol:
    identifier: str
    horizon: int
    days: tuple
    validation_windows: int
    same_phase: bool
    visible_lags: tuple = ()
    validation_stride: int = 0
    validation_lag_padding: int = 0

    def load(self, dataset, context):
        if dataset in SPEC:
            train, blocks, _, start, dates = load_data(dataset, context, True)
            return train, blocks, start, dates
        if dataset == "taxi-pilot":
            archive = ROOT/"recent/path_geometry_data/taxi_chronos.npz"
            with np.load(archive) as data:
                train, test = data["train"], data["test"]
                start = pd.Period(str(data["train_start"]),freq="30min")
                test_start = pd.Period(str(data["test_start"]),freq="30min")
            first = test.shape[-1]-56*self.horizon
            offsets = range(first,test.shape[-1],self.horizon)
            blocks = []
            for i in offsets:
                begin = max(0,i-context)
                window = test[:,begin:i+self.horizon]
                if i<context:
                    missing = context-i
                    pad = np.broadcast_to(train.mean(-1,keepdims=True),(len(train),missing))
                    window = np.concatenate((pad,window),axis=-1)
                blocks.append(window)
            return train,np.stack(blocks),start,[test_start+i for i in offsets]
        root = ROOT/"recent/gluonts"
        if dataset == "taxi":
            archive = ROOT/"recent/path_geometry_data"/"taxi_30min.tgz"
            if not archive.is_file() or not archive.stat().st_size:
                raise FileNotFoundError(archive)
            cache = archive.with_name(f"taxi_official_context{context}.npz")
            if cache.is_file():
                fingerprint = sha256(archive.read_bytes()).hexdigest()
                with np.load(cache,allow_pickle=False) as verified:
                    if verified["archive_sha256"].item()==fingerprint:
                        start = pd.Period(verified["start"].item(),freq="30min")
                        dates = [pd.Period(date,freq="30min") for date in verified["dates"]]
                        return verified["train"],verified["blocks"],start,dates
            info = datasets_info[self.identifier]
            datasets_info[self.identifier] = info._replace(url=archive.as_uri())
            try:
                entry = get_dataset(self.identifier,path=root,regenerate=False)
            finally:
                datasets_info[self.identifier] = info
        else:
            entry = get_dataset(self.identifier,path=root,regenerate=False)
        channels = len(entry.train)
        count = len(entry.test)//channels
        if len(entry.test) != channels*count or entry.metadata.prediction_length != self.horizon:
            raise ValueError("Official archive has a different prediction horizon or channel layout")
        train = next(iter(MultivariateGrouper(max_target_dim=channels)(entry.train)))
        windows = list(MultivariateGrouper(max_target_dim=channels,num_test_dates=count)(entry.test))
        dates = [row["start"]+row["target"].shape[-1]-self.horizon for row in windows]
        if any(date<train["start"]+train["target"].shape[-1] for date in dates):
            raise ValueError("Official test overlaps training")
        width = context+self.horizon
        blocks = []
        train_center = train["target"].mean(-1,keepdims=True)
        for row in windows:
            block = row["target"][:,-width:]
            missing = width-block.shape[1]
            if missing:
                padding = np.broadcast_to(train_center,(block.shape[0],missing))
                block = np.concatenate((padding,block),axis=-1)
            blocks.append(block)
        blocks = np.stack(blocks)

        return train["target"],blocks,train["start"],dates


EXTENDED = {
    "wiki": Protocol("wiki-rolling_nips",30,tuple(range(8)),10,False),
    "taxi-pilot": Protocol("taxi_chronos",24,tuple(range(8)),10,False),
    "taxi": Protocol("taxi_30min",24,tuple(range(8)),10,False),
}


TIMEPRE_LAGS = {
    "traffic": (1,24,168), "electricity": (1,24,168), "solar": (1,24,168),
    "exchange": (1,2), "wiki": (1,7,14), "taxi": (1,4,12,24,48),
    "taxi-pilot": (1,4,12,24,48),
}


def timepre_protocol(dataset):
    ext = EXTENDED.get(dataset)
    if ext is None:
        identifier,h,_ = SPEC[dataset]
        days = DAYS if h==24 else tuple(range(13))
        ext = Protocol(identifier,h,days,10,True)
    return Protocol(ext.identifier,ext.horizon,ext.days,10,ext.same_phase,TIMEPRE_LAGS[dataset])

def dvflow_protocol(dataset):
    if dataset!="exchange":
        raise ValueError("The verified DV-Flow profile applies to Exchange")
    return Protocol("exchange_rate_nips",30,tuple(range(13)),100,True,(0,),5,35)
