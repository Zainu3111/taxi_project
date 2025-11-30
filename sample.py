import pandas as pd

#raw_df = pd.read_csv('./data/train.csv')

sample = []
sample_size = 0.05
chunksize = 1_000_000
for chunk in pd.read_csv('./data/train.csv', chunksize=chunksize):
  sample_chunk = chunk.sample(frac=sample_size, random_state=31)
  sample.append(sample_chunk)

sample_df = pd.concat(sample)
sample_df.to_parquet('sample_df.parquet')