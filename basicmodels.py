import matplotlib
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from sklearn.linear_model import LinearRegression


train_inputs = pd.read_parquet('train_inputs.parquet')
test_inputs = pd.read_parquet('test_inputs.parquet')
val_inputes = pd.read_parquet('val_inputs.parquet')
train_targets = pd.read_parquet('train_targets.parquet')
val_targets = pd.read_parquet('val_targets.parquet')

#class MeanRegressor:
#  def fit(self, inputs, targets):
#    self.mean = targets.mean()
#  def predict(self, inputs):
#    return np.full(inputs.shape[0], self.mean)
#  
#mean_model = MeanRegressor()
linear_model = LinearRegression()
linear_model.fit(train_inputs, train_targets)


train_preds = linear_model.predict(train_inputs)
val_preds = linear_model.predict(val_inputes)



def rmse(pred, targets):
  return root_mean_squared_error(pred, targets)

def predict_and_submit(model, test_inputs, fname):
  test_preds = model.predict(test_inputs)
  sub_df = pd.read_csv('./data/sample_submission.csv')
  sub_df['fare_amount'] = test_preds
  sub_df.to_csv(fname, index=None)
  return sub_df
  


print(rmse(train_preds, train_targets))
print(rmse(val_preds, val_targets))