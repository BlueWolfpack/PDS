import zipfile
import pandas as pd

with zipfile.ZipFile("arcos_all.zip") as z:
    with z.open("arcos_all.tsv") as f:
        sample = pd.read_csv(f, sep="\t", nrows=1000, dtype=str)

sample["TRANSACTION_DATE"].head()
sample["TRANSACTION_CODE"].value_counts()
sample["BUYER_BUS_ACT"].value_counts()
